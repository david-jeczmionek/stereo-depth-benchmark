"""Parameter search: the selection logic and which split each search may read."""

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from stereobench import search as se
from stereobench.datasets import StereoPair
from stereobench.sgbm import SGBMParams
from stereobench.sgm import SGMParams

from .test_sgm import shifted_pair

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Toy:
    a: int = 0
    b: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _toy_pair() -> StereoPair:
    gt = np.full((4, 20), 5.0, np.float32)
    mask = np.ones(gt.shape, bool)
    return StereoPair("toy", "mb2014", "toy", gt, gt, gt, mask, mask, 16)


def _toy_run(p: StereoPair, cfg: Toy) -> np.ndarray:
    """bad-2.0 = 5 % per unit of distance from the optimum (a, b) = (3, 2)."""
    pred = p.gt.copy()
    pred[:, : abs(cfg.a - 3) + abs(cfg.b - 2)] += 5.0
    return pred


def test_best_is_the_lowest_score_and_descent_never_gets_worse():
    s = se.Search([_toy_pair()], _toy_run, Toy)
    s.stage([Toy(0, 0), Toy(5, 5), Toy(1, 0)], "grid")
    best, score = s.best()
    assert (best.a, best.b) == (1, 0) and score == pytest.approx(20.0)
    accepted = []
    orig = s.score

    def spy(cfg, stage):
        v = orig(cfg, stage)
        accepted.append(v)
        return v

    s.score = spy
    s.coordinate_descent({"a": [0, 1, 2, 3, 4, 5], "b": [0, 1, 2, 3]}, lambda c: True)
    best, score = s.best()
    assert (best.a, best.b) == (3, 2) and score == pytest.approx(0.0)
    # a worse candidate (a = 4, 5 after a = 3) is scored but not taken as the new starting point:
    # the b sweep then starts from a = 3, so (3, 0) is evaluated and (5, 0) + b steps are not
    keys = {(r["a"], r["b"]) for r in s.rows}
    assert (3, 1) in keys and (5, 1) not in keys and (4, 1) not in keys
    assert all(r["mean_bad2_noc"] >= score for r in s.rows)


def test_refine_ranges_extend_past_the_first_search_optima():
    """The optima of the first search sat on range edges; the ranges now go beyond them."""
    sgm = se.sgm_refine_space()
    assert max(sgm["P1"]) > 24 and max(sgm["P2"]) > 256 and min(sgm["tau"]) < 5
    sp = se.SGBM_REFINE_SPACE
    assert min(sp["block_size"]) < 3 and max(sp["uniqueness"]) > 15
    assert max(sp["speckle_window"]) > 200 and max(sp["pre_filter_cap"]) > 63
    assert se.MAX_ROUNDS > 3


# Range ends that cannot be widened: the smallest valid values (block size 1,
# uniqueness, speckle window and speckle range 0) and OpenCV's 8-bit clip table
# (pre-filter cap 127). A left-right threshold of -1 switches the check off, so
# it ranks above every positive threshold.
HARD_ENDS = {
    ("block_size", 1),
    ("uniqueness", 0),
    ("speckle_window", 0),
    ("speckle_range", 0),
    ("pre_filter_cap", 127),
}


def _rank(key, v):
    return np.inf if key == "disp12_max_diff" and v == -1 else v


@pytest.mark.parametrize("name", ["sgbm", "sgm", "sgm4", "mccnn"])
def test_committed_optima_are_inside_the_refine_ranges(name):
    """No searched parameter of a committed optimum sits on an end of its range."""
    params = json.loads((ROOT / "results" / "params" / f"{name}.json").read_text())["params"]
    if name == "sgbm":
        space = se.SGBM_REFINE_SPACE
    else:
        space = se.sgm_refine_space(1 / 25 if name == "mccnn" else 1.0)
    for key, values in space.items():
        if key == "mode":
            continue
        ranks = [_rank(key, x) for x in values]
        v = _rank(key, params[key])
        assert min(ranks) <= v <= max(ranks), (name, key, v)
        at_end = np.isclose(v, min(ranks)) or np.isclose(v, max(ranks))
        assert not at_end or (key, params[key]) in HARD_ENDS, (name, key, params[key])


def _same(a: str, b) -> bool:
    return a == b if isinstance(b, str) else np.isclose(float(a), float(b))


@pytest.mark.parametrize("name", ["sgbm", "sgm", "sgm4", "mccnn_sgm"])
def test_committed_searches_stopped_after_a_round_without_gain(name):
    """Every valid one-parameter change of the committed optimum was scored and none was better.

    That is what a final coordinate-descent round without gain leaves behind. Such a round can
    add no rows (all its candidates were already scored), so the CSV need not show it.
    """
    with open(ROOT / "results" / f"search_{name}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    rounds = [int(r["stage"][len("refine") :]) for r in rows if r["stage"].startswith("refine")]
    assert max(rounds) <= se.MAX_ROUNDS
    params = json.loads((ROOT / "results" / "params" / f"{name.split('_')[0]}.json").read_text())
    best = min(rows, key=lambda r: float(r["mean_bad2_noc"]))
    assert float(best["mean_bad2_noc"]) == pytest.approx(params["objective_mean_bad2_noc"])
    assert len(rows) == params["n_configs"]
    opt = params["params"]
    assert all(_same(best[k], v) for k, v in opt.items())
    if name == "sgbm":
        space, valid = se.SGBM_REFINE_SPACE, lambda c: c["p1_mult"] < c["p2_mult"]
    else:
        space = se.sgm_refine_space(1 / 25 if name == "mccnn_sgm" else 1.0)
        valid = lambda c: c["P1"] < c["P2"]  # noqa: E731
    checked = 0
    for key, values in space.items():
        for v in values:
            cand = {**opt, key: v}
            if not valid(cand):
                continue
            match = [r for r in rows if all(_same(r[k], x) for k, x in cand.items())]
            assert len(match) == 1, (name, key, v)
            assert float(match[0]["mean_bad2_noc"]) >= params["objective_mean_bad2_noc"] - 1e-9
            checked += 1
    assert checked > 30


def test_descent_skips_invalid_candidates_and_stops_without_gain():
    s = se.Search([_toy_pair()], _toy_run, Toy)
    s.stage([Toy(0, 0)], "grid")
    s.coordinate_descent({"a": [1, 2, 3]}, lambda c: c.a != 3, max_rounds=3)
    best, _ = s.best()
    assert best.a == 2  # 3 is the optimum but not allowed
    assert {r["stage"] for r in s.rows} <= {
        "grid",
        "refine1",
        "refine2",
    }  # round 2 finds nothing and ends the search


def _tiny_pair() -> StereoPair:
    left, right = shifted_pair(h=40, w=96, d=5)
    gt = np.full(left.shape, 5.0, np.float32)
    mask = np.ones(left.shape, bool)
    return StereoPair("syn", "mb2014", "syn", left, right, gt, mask, mask, 16)


@pytest.mark.parametrize(
    "which,split",
    [("sgbm", "trainval"), ("sgm", "trainval"), ("sgm4", "trainval"), ("mccnn", "val")],
)
def test_searches_never_read_the_test_split(which, split, tmp_path, monkeypatch):
    asked = []

    def fake_load(data, name, extra=False):
        asked.append(name)
        return [_tiny_pair()]

    monkeypatch.setattr(se, "load_split", fake_load)
    monkeypatch.setattr(se, "sgbm_configs", lambda n: [SGBMParams()])
    grids = []

    def fake_grid(scale=1.0, paths=8):
        grids.append(paths)
        return [SGMParams(P1=8 * scale, P2=64 * scale, paths=paths)]

    monkeypatch.setattr(se, "sgm_grid", fake_grid)
    monkeypatch.setattr(se, "sgm_refine_space", lambda scale=1.0: {})
    monkeypatch.setattr(se, "SGBM_REFINE_SPACE", {})
    weights = tmp_path / "mccnn.pt"
    if which == "mccnn":
        from stereobench.mccnn import MCCNNFast

        torch.manual_seed(0)
        torch.save(
            {"arch": {"n_layers": 5, "features": 64}, "state_dict": MCCNNFast().state_dict()},
            weights,
        )
    se.main(
        [
            which,
            "--data",
            str(tmp_path),
            "--results",
            str(tmp_path / "res"),
            "--weights",
            str(weights),
        ]
    )
    assert asked == [split]
    assert (tmp_path / "res" / "params" / f"{which}.json").exists()
    if which in ("sgm", "sgm4"):
        assert grids == [8 if which == "sgm" else 4]  # the 4-path SGM has its own search


def test_training_reads_train_and_val_only(tmp_path, monkeypatch):
    """Both training scripts fit on ``train`` and pick checkpoints on ``val``."""
    from stereobench import mccnn, tinynet

    for mod in (mccnn, tinynet):
        asked = []

        class Stop(Exception):
            pass

        def fake_load(data, name, extra=False, _asked=asked, _stop=Stop):
            _asked.append(name)
            if len(_asked) == 2:
                raise _stop  # both splits are loaded before any training starts
            return [_tiny_pair()]

        monkeypatch.setattr(mod, "load_split", fake_load)
        with pytest.raises(Stop):
            mod.train(tmp_path, tmp_path / "w.pt", tmp_path / "log.csv")
        assert asked == ["train", "val"]
