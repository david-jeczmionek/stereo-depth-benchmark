"""The evaluation loop on stub data with hand-computed scores, timing, and the weight- and
parameter-file checks."""

import csv
import json

import numpy as np
import pytest
import torch

from stereobench import evaluate as ev
from stereobench.datasets import StereoPair
from stereobench.methods import ALL_KEYS, CLASSICAL_KEYS, Method, build_methods
from stereobench.sgbm import SGBMParams
from stereobench.sgm import SGMParams

GT_START = 8  # no ground truth left of this column


def _pair(name: str, h: int, w: int, d: float, noc_start: int) -> StereoPair:
    """Constant disparity ``d``; columns [GT_START, noc_start) are occluded."""
    x = np.arange(w)[None, :].repeat(h, 0)
    mask_all = x >= GT_START
    gt = np.where(mask_all, d, np.nan).astype(np.float32)
    img = np.zeros((h, w), np.float32)
    return StereoPair(name, "middeval3", name, img, img, gt, mask_all, x >= noc_start, 64)


PAIRS = [
    ("A", 64, 128, 20.0, 30, 4),
    ("B", 70, 200, 40.0, 50, 2),
]  # name, h, w, disparity, first noc column, period
SECONDS = {64: 0.5, 70: 2.0}  # stub runtime by image height


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def _stub(clock: Clock) -> Method:
    """Errors by column: 10 px where occluded, 2.5 px on every ``period``-th column, 0.7 px on the next one."""
    period = {20.0: 4, 40.0: 2}

    def fn(p: StereoPair) -> np.ndarray:
        d = float(np.nanmax(p.gt))
        x = np.arange(p.shape[1])[None, :].repeat(p.shape[0], 0)
        err = np.zeros(p.shape, np.float32)
        err[x % period[d] == 0] = 2.5
        err[x % period[d] == 1] = 0.7
        err[p.mask_all & ~p.mask_noc] = 10.0
        clock.t += SECONDS.get(p.shape[0], 0.0)
        return np.nan_to_num(p.gt) + err

    return Method("stub", "stub", fn)


def _expected(w: int, d: float, noc_start: int, period: int) -> dict:
    """Hand count per image row (all rows are equal)."""
    cols = np.arange(w)
    out = {}
    for region, sel in (
        ("noc", cols >= noc_start),
        ("all", cols >= GT_START),
        ("inview", (cols >= GT_START) & (cols >= d)),
    ):
        e = np.zeros(w)
        e[cols % period == 0] = 2.5
        e[cols % period == 1] = 0.7
        e[(cols >= GT_START) & (cols < noc_start)] = 10.0
        e = e[sel]
        out[region] = {
            "n": int(sel.sum()),
            "epe": e.mean(),
            "bad2": 100 * (e > 2).mean(),
            "bad1": 100 * (e > 1).mean(),
            "bad05": 100 * (e > 0.5).mean(),
            "d1": 100 * (e > 3).mean(),  # 10 px is also above 5 % of 20 and 40 px
            "d1_count": int((e > 3).sum()),
        }
    return out


@pytest.fixture
def run(tmp_path, monkeypatch):
    clock = Clock()
    pairs = [_pair(n, h, w, d, s) for n, h, w, d, s, _ in PAIRS]
    monkeypatch.setattr(ev, "load_split", lambda data, split: pairs)
    monkeypatch.setattr(ev, "build_methods", lambda *a, **k: [_stub(clock)])
    monkeypatch.setattr(ev.time, "perf_counter", clock)
    summary = ev.evaluate(tmp_path, "test", tmp_path / "res", tmp_path / "w", None, None)
    with open(tmp_path / "res" / "test_per_image.csv") as f:
        rows = list(csv.DictReader(f))
    return summary, rows, tmp_path / "res"


def test_regions_and_metrics_match_hand_counts(run):
    summary, rows, _ = run
    exp = {n: _expected(w, d, s, per) for n, h, w, d, s, per in PAIRS}
    for r in rows:
        e = exp[r["pair"]][r["region"]]
        h = {n: hh for n, hh, *_ in PAIRS}[r["pair"]]
        assert int(r["n_pixels"]) == e["n"] * h
        for k in ("epe", "bad2", "bad1", "bad05", "d1"):
            assert float(r[k]) == pytest.approx(e[k], rel=1e-5), (r["pair"], r["region"], k)
    # the three regions are really different sets, and bad-2.0 is not D1
    a = exp["A"]
    assert a["noc"]["bad2"] != a["all"]["bad2"] != a["inview"]["bad2"]
    assert a["noc"]["d1"] == 0 and a["noc"]["bad2"] > 0 and a["noc"]["bad05"] > a["noc"]["bad1"]
    res = summary["results"]["middeval3"]["stub"]
    for region in ("noc", "all", "inview"):
        assert res[region]["bad2"] == pytest.approx(
            np.mean([exp[n][region]["bad2"] for n in exp]), rel=1e-5
        )
        assert res[region]["n_images"] == 2


def test_pooled_d1_is_pixel_weighted(run):
    summary, _, _ = run
    exp = {n: (_expected(w, d, s, per), h) for n, h, w, d, s, per in PAIRS}
    res = summary["results"]["middeval3"]["stub"]["all"]
    pooled = (
        100
        * sum(e["all"]["d1_count"] * h for e, h in exp.values())
        / sum(e["all"]["n"] * h for e, h in exp.values())
    )
    assert res["pooled_d1"] == pytest.approx(pooled, rel=1e-6)
    assert abs(res["pooled_d1"] - res["d1"]) > 0.3  # differs from the image mean on purpose
    assert abs(res["pooled_d1"] - res["pooled_bad2"]) > 5  # and is not the bad-2.0 count


def test_runtime_is_milliseconds_per_megapixel(run):
    summary, rows, _ = run
    noc = summary["results"]["middeval3"]["stub"]["noc"]
    per_mp = [1000 * 0.5 / (64 * 128 / 1e6), 1000 * 2.0 / (70 * 200 / 1e6)]
    assert noc["runtime_ms_per_mpix_median"] == pytest.approx(np.median(per_mp), rel=1e-6)
    assert noc["runtime_s_per_image_median"] == pytest.approx(1.25)
    assert sorted({round(float(r["seconds"]), 6) for r in rows}) == [0.5, 2.0]


def test_error_by_disparity_uses_non_occluded_pixels(run):
    _, rows, res = run
    with open(res / "test_error_vs_disparity.csv") as f:
        bins = list(csv.DictReader(f))
    n_noc = sum(int(r["n_pixels"]) for r in rows if r["region"] == "noc")
    assert sum(int(b["n_pixels"]) for b in bins) == n_noc
    by_lo = {float(b["bin_lo"]): float(b["bad2_rate"]) for b in bins}
    exp = {d: _expected(w, d, s, per)["noc"]["bad2"] for n, h, w, d, s, per in PAIRS}
    assert by_lo[20.0] == pytest.approx(exp[20.0], abs=1e-3) and by_lo[40.0] == pytest.approx(
        exp[40.0], abs=1e-3
    )


def test_bins_must_cover_the_ground_truth(tmp_path, monkeypatch):
    far = _pair("far", 64, 128, 230.0, 30)  # beyond the 200 px Middlebury bins
    monkeypatch.setattr(ev, "load_split", lambda data, split: [far])
    monkeypatch.setattr(
        ev, "build_methods", lambda *a, **k: [Method("stub", "stub", lambda p: np.nan_to_num(p.gt))]
    )
    with pytest.raises(ValueError, match="do not cover"):
        ev.evaluate(tmp_path, "test", tmp_path / "res", tmp_path / "w", None, None)
    assert ev.BIN_EDGES["kitti2015"][-1] >= 256  # KITTI's 16-bit encoding ends just below 256 px


def test_gpu_methods_are_timed_on_their_second_call(monkeypatch):
    """A method that is slow on its first call per image shape (as the GPU backend is) reports the repeat time."""
    clock = Clock()
    seen: set = set()
    calls = []

    def fn(p):
        clock.t += 1.0 if p.shape in seen else 5.0
        seen.add(p.shape)
        calls.append(p.name)
        return np.zeros(p.shape, np.float32)

    monkeypatch.setattr(ev.time, "perf_counter", clock)
    pair = _pair("A", 64, 128, 20.0, 30)
    _, sec = ev.time_call(Method("gpu", "gpu", fn, device=torch.device("cpu")), pair)
    assert sec == pytest.approx(1.0) and len(calls) == 2
    calls.clear()
    other = _pair("B", 70, 200, 40.0, 50)
    _, sec = ev.time_call(Method("cpu", "cpu", fn), other)  # no device: a single, timed call
    assert sec == pytest.approx(5.0) and len(calls) == 1


def test_missing_weights_stop_before_anything_is_written(tmp_path):
    res = tmp_path / "res"
    res.mkdir()
    keep = res / "test_per_image.csv"
    keep.write_text("committed results\n")
    with pytest.raises(SystemExit, match="weight file"):
        ev.evaluate(tmp_path / "no_data", "test", res, tmp_path / "no_weights", None, None)
    with pytest.raises(SystemExit, match="weight file"):
        ev.evaluate(
            tmp_path / "no_data", "test", res, tmp_path / "no_weights", None, ["sgbm", "tinynet"]
        )
    assert keep.read_text() == "committed results\n"


def write_params(results, mccnn=None):
    """Search-result files with the default parameters, as ``stereobench.search`` writes them."""
    (results / "params").mkdir(parents=True, exist_ok=True)
    files = {
        "sgbm": SGBMParams().to_dict(),
        "sgm": SGMParams().to_dict(),
        "sgm4": SGMParams(P1=6.0, paths=4).to_dict(),
        "mccnn": mccnn or SGMParams().to_dict(),
    }
    for name, params in files.items():
        (results / "params" / f"{name}.json").write_text(json.dumps({"params": params}))


def test_missing_search_results_stop_the_run(tmp_path):
    none = tmp_path / "no_weights"
    with pytest.raises(SystemExit, match=r"sgbm\.json"):
        build_methods(tmp_path, none, ["sgbm"])
    # only the files the wanted methods need are read
    assert [m.key for m in build_methods(tmp_path, none, ["sgbm_default"])] == ["sgbm_default"]
    write_params(tmp_path)
    (tmp_path / "params" / "sgm.json").unlink()
    assert [m.key for m in build_methods(tmp_path, none, ["sgbm"])] == ["sgbm"]
    with pytest.raises(SystemExit, match=r"sgm\.json"):
        build_methods(tmp_path, none, ["sgbm", "census_wta"])
    with pytest.raises(SystemExit, match=r"sgm\.json"):
        build_methods(tmp_path, none, allow_missing=True)  # skips weights, never parameters
    write_params(tmp_path)
    got = {m.key: m for m in build_methods(tmp_path, none, ["sgbm", "census_sgm4", "census_sgm"])}
    assert got["sgbm"].info == SGBMParams().to_dict()
    assert got["census_sgm"].info == SGMParams().to_dict()
    assert got["census_sgm4"].info == SGMParams(P1=6.0, paths=4).to_dict()  # its own search
    (tmp_path / "params" / "sgm4.json").unlink()
    with pytest.raises(SystemExit, match=r"sgm4\.json"):
        build_methods(tmp_path, none, ["census_sgm4"])


def test_build_methods_weight_and_key_checks(tmp_path, capsys):
    none = tmp_path / "no_weights"
    write_params(tmp_path)
    with pytest.raises(SystemExit, match="mccnn.pt"):
        build_methods(tmp_path, none)
    with pytest.raises(SystemExit, match="unknown method"):
        build_methods(tmp_path, none, ["sgbm", "nope"])
    assert [m.key for m in build_methods(tmp_path, none, ["census_sgm", "sgbm"])] == [
        "sgbm",
        "census_sgm",
    ]
    got = build_methods(tmp_path, none, allow_missing=True)
    assert [m.key for m in got] == CLASSICAL_KEYS
    assert "WARNING" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="no method"):
        build_methods(tmp_path, none, ["tinynet"], allow_missing=True)
    assert len(ALL_KEYS) == 8


def test_learned_methods_run_the_saved_networks(tmp_path):
    """With weight files present all eight methods are built and the learned ones use the stored weights."""
    from stereobench.mccnn import MCCNNFast, mccnn_cost
    from stereobench.sgm import SGMParams, sgm_from_cost
    from stereobench.tinynet import TinyStereoNet, predict

    from .test_sgm import shifted_pair

    torch.manual_seed(0)
    mc, tiny = MCCNNFast(), TinyStereoNet()
    torch.save(
        {"arch": {"n_layers": 5, "features": 64}, "state_dict": mc.state_dict()},
        tmp_path / "mccnn.pt",
    )
    torch.save(
        {"arch": {"c": 32, "cv": 16}, "state_dict": tiny.state_dict()}, tmp_path / "tinynet.pt"
    )
    write_params(tmp_path, mccnn={"P1": 0.3, "P2": 4.0})
    methods = {m.key: m for m in build_methods(tmp_path, tmp_path)}
    assert list(methods) == ALL_KEYS
    left, right = shifted_pair(h=40, w=96, d=5)
    gt = np.full(left.shape, 5.0, np.float32)
    mask = np.ones(left.shape, bool)
    pair = StereoPair("syn", "mb2014", "syn", left, right, gt, mask, mask, 16)
    dev = methods["tinynet"].device
    assert np.allclose(
        methods["tinynet"](pair), predict(tiny.to(dev).eval(), left, right, dev), atol=1e-4
    )
    swapped = predict(tiny, right, left, dev)
    assert not np.allclose(
        methods["tinynet"](pair), swapped, atol=1e-3
    )  # left and right are not interchangeable
    dev = methods["mccnn_sgm"].device
    C = mccnn_cost(mc.to(dev).eval(), left, right, 16, dev, pad=16)  # padded by ndisp
    ref = sgm_from_cost(C, left, SGMParams(P1=0.3, P2=4.0), pad=16).disp
    assert np.allclose(methods["mccnn_sgm"](pair), ref, atol=1e-3)
    assert json.dumps(methods["mccnn_sgm"].info)  # parameters are recorded for the summary


def test_tinynet_predict_depends_on_the_weights():
    from stereobench.tinynet import TinyStereoNet, predict

    from .test_sgm import shifted_pair

    left, right = shifted_pair(h=40, w=96, d=5)
    cpu = torch.device("cpu")
    torch.manual_seed(0)
    a = predict(TinyStereoNet().eval(), left, right, cpu)
    torch.manual_seed(1)
    b = predict(TinyStereoNet().eval(), left, right, cpu)
    assert np.abs(a - b).mean() > 1e-3


def test_census_methods_pad_the_left_border_like_opencv(tmp_path):
    """The census SGM rows of the evaluation use the pipeline padded by ndisp, not the unpadded one."""
    from stereobench.sgm import census_sgm

    from .test_sgm import shifted_pair

    write_params(tmp_path)
    methods = {m.key: m for m in build_methods(tmp_path, tmp_path, list(CLASSICAL_KEYS))}
    left, right = shifted_pair(h=40, w=96, d=12)
    mask = np.ones(left.shape, bool)
    pair = StereoPair(
        "syn", "mb2014", "syn", left, right, np.full(left.shape, 12.0), mask, mask, 24
    )
    for key, p in [
        ("census_sgm", SGMParams()),
        ("census_sgm4", SGMParams(P1=6.0, paths=4)),
        ("census_wta", SGMParams(paths=0)),
    ]:
        got = methods[key](pair)
        assert np.array_equal(got, census_sgm(left, right, 24, p, pad=24).disp), key
        assert not np.array_equal(got, census_sgm(left, right, 24, p, pad=0).disp), key
