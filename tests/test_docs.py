"""The tables and the numbers in the prose of the README and docs/RESULTS.md are the committed
results, rounded as printed."""

import csv
import json
import re
from pathlib import Path

import pytest

from stereobench.vshift import LABELS, markdown_table, read_summary

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = json.loads((ROOT / "results" / "test_summary.json").read_text())
LABEL_TO_KEY = {v["label"]: k for k, v in SUMMARY["methods"].items()}
RESULTS = SUMMARY["results"]
# TinyStereoNet's training length: steps run (results) and steps planned (the make train line)
TINY_RUN = json.loads((ROOT / "results" / "tinynet_train.json").read_text())["iters_run"]
TINY_PLANNED = int(
    re.search(r"stereobench\.tinynet .*--iters (\d+)", (ROOT / "Makefile").read_text()).group(1)
)
HEADLINE_LABELS = {
    "OpenCV SGBM (tuned)": "sgbm",
    f"TinyStereoNet (end-to-end, undertrained: {TINY_RUN:,} of {TINY_PLANNED:,} steps)": "tinynet",
}


def _table(text: str, header: str) -> list[list[str]]:
    """Body cells of the first markdown table at or after ``header``."""
    block = text[text.index(header) :].split("\n\n")[0].splitlines()
    return [[c.strip() for c in row.strip().strip("|").split("|")] for row in block[2:]]


def _num(ds: str, key: str, region: str, metric: str) -> str:
    return f"{RESULTS[ds][key][region][metric]:.2f}"


def test_readme_headline_table():
    rows = _table((ROOT / "README.md").read_text(), "| method (test split) |")
    assert len(rows) == 4
    for label, *cells in rows:
        k = HEADLINE_LABELS.get(label, LABEL_TO_KEY.get(label))
        assert k is not None, label
        expected = [
            _num("middeval3", k, "noc", "bad2"),
            _num("middeval3", k, "all", "d1"),
            _num("eth3d", k, "noc", "bad2"),
            _num("eth3d", k, "all", "d1"),
            f"{_num('middeval3', k, 'all', 'epe')} / {_num('eth3d', k, 'all', 'epe')}",
        ]
        assert [c.strip("*") for c in cells] == expected, label
    # bold marks the lowest value of its column
    for j in range(1, 5):
        bold = [r for r in rows if r[j].startswith("**")]
        for r in bold:
            assert float(r[j].strip("*")) == min(float(x[j].strip("*")) for x in rows)


@pytest.mark.parametrize(
    "ds, header", [("middeval3", "Middlebury MiddEval3-Q"), ("eth3d", "ETH3D two-view")]
)
def test_results_md_tables(ds, header):
    text = (ROOT / "docs" / "RESULTS.md").read_text()
    rows = _table(text[text.index(header) :], "| method |")
    assert [r[0] for r in rows] == [m["label"] for m in SUMMARY["methods"].values()]
    columns = [
        ("noc", "bad2"),
        ("all", "bad2"),
        ("noc", "d1"),
        ("all", "d1"),
        ("noc", "bad1"),
        ("noc", "epe"),
        ("all", "epe"),
    ]
    for label, *cells in rows:
        k = LABEL_TO_KEY[label]
        expected = [_num(ds, k, region, m) for region, m in columns]
        expected.append(f"{RESULTS[ds][k]['noc']['runtime_ms_per_mpix_median']:.0f}")
        assert cells == expected, label


# --- numbers in the prose -------------------------------------------------------------------

RES = ROOT / "results"
README = " ".join((ROOT / "README.md").read_text().split())
RESULTS_MD = " ".join((ROOT / "docs" / "RESULTS.md").read_text().split())
TRAIN = json.loads((RES / "train_summary.json").read_text())["results"]
with open(RES / "test_paired.csv", newline="") as f:
    PAIRED = list(csv.DictReader(f))
with open(RES / "test_per_image.csv", newline="") as f:
    PER_IMAGE = list(csv.DictReader(f))
with open(RES / "test_error_vs_disparity.csv", newline="") as f:
    BINS = list(csv.DictReader(f))
VSHIFT = {(r["condition"], r["method"]): r for r in read_summary(RES / "vshift_summary.csv")}
MB, ETH = "middeval3", "eth3d"
SGM_BASED = ["sgbm", "census_sgm4", "census_sgm", "mccnn_sgm"]


def _search(name: str) -> list[dict]:
    with open(RES / f"search_{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def _params(name: str) -> dict:
    return json.loads((RES / "params" / f"{name}.json").read_text())


def _m(ds, key, region="noc", metric="bad2"):
    return RESULTS[ds][key][region][metric]


def _f1(x: float) -> str:
    return f"{x:.1f}"


def _contrast(ds, a, b, metric="bad2", region="noc", scene=False):
    """Interval of mean(a) - mean(b), pairs where a is lower, number of pairs."""
    for r in PAIRED:
        if (r["dataset"], r["metric"], r["region"]) != (ds, metric, region):
            continue
        lo, hi = (r["ci95_scene_lo"], r["ci95_scene_hi"]) if scene else (r["ci95_lo"], r["ci95_hi"])
        lo, hi = float(lo), float(hi)
        if (r["method_a"], r["method_b"]) == (a, b):
            return lo, hi, int(r["a_lower"]), int(r["n_pairs"])
        if (r["method_a"], r["method_b"]) == (b, a):
            return -hi, -lo, int(r["b_lower"]), int(r["n_pairs"])
    raise KeyError((ds, a, b, metric, region))


def _iv(c, digits=1) -> str:
    return f"{c[0]:+.{digits}f} to {c[1]:+.{digits}f}"


def _includes_zero(c) -> bool:
    return c[0] <= 0 <= c[1]


def _img(ds, pair, key, metric="bad2", region="noc"):
    for r in PER_IMAGE:
        if (r["dataset"], r["pair"], r["method"], r["region"]) == (ds, pair, key, region):
            return float(r[metric])
    raise KeyError((ds, pair, key))


def _mean_without(ds, key, drop, metric="bad2", region="noc"):
    v = [
        float(r[metric])
        for r in PER_IMAGE
        if (r["dataset"], r["method"], r["region"]) == (ds, key, region) and r["pair"] != drop
    ]
    return sum(v) / len(v)


def _bins(ds, key, lo, hi=float("inf")):
    return [
        r
        for r in BINS
        if (r["dataset"], r["method"]) == (ds, key) and lo <= float(r["bin_lo"]) < hi
    ]


def _range(values, fmt="{:.1f}") -> str:
    return f"{fmt.format(min(values))}-{fmt.format(max(values))}"


def _sgm_halfwidths(ds) -> str:
    w = [
        (float(r["ci95_hi"]) - float(r["ci95_lo"])) / 2
        for r in PAIRED
        if (r["dataset"], r["metric"], r["region"]) == (ds, "bad2", "noc")
        and r["method_a"] in SGM_BASED
        and r["method_b"] in SGM_BASED
    ]
    return _range(w)


def _check(text: str, phrase: str) -> None:
    assert phrase in text, phrase


def test_bold_marks_the_resolved_columns():
    """A headline column is bold iff its lowest row beats every other row with an interval
    that excludes zero."""
    rows = _table((ROOT / "README.md").read_text(), "| method (test split) |")
    keys = [HEADLINE_LABELS.get(r[0], LABEL_TO_KEY.get(r[0])) for r in rows]
    for j, (ds, region, metric) in enumerate(
        [(MB, "noc", "bad2"), (MB, "all", "d1"), (ETH, "noc", "bad2"), (ETH, "all", "d1")], 1
    ):
        best = min(keys, key=lambda k: _m(ds, k, region, metric))
        resolved = all(_contrast(ds, best, k, metric, region)[1] < 0 for k in keys if k != best)
        bold = [k for k, r in zip(keys, rows, strict=True) if r[j].startswith("**")]
        assert bold == ([best] if resolved else []), (ds, region, metric)
        assert resolved == (j != 4)  # "The ETH3D D1 all and the EPE columns have none."
    for ds in (MB, ETH):  # the EPE column has no bold value either
        best = min(keys, key=lambda k: _m(ds, k, "all", "epe"))
        assert not all(_contrast(ds, best, k, "epe", "all")[1] < 0 for k in keys if k != best)
    _check(README, "The ETH3D D1 all and the EPE columns have none.")


def test_readme_prose_numbers():
    t = README
    _check(t, f"lower than census SGM on {_contrast(MB, 'mccnn_sgm', 'census_sgm')[2]} of 15 pairs")
    assert min(SGM_BASED + ["tinynet"], key=lambda k: _m(ETH, k)) == "census_sgm"
    for ds in (MB, ETH):
        c = _contrast(ds, "census_sgm", "census_wta")
        assert c[2] == c[3]
    _check(
        t,
        f"wrong on {_f1(_m(MB, 'census_wta'))} % (Middlebury) and {_f1(_m(ETH, 'census_wta'))} % "
        f"(ETH3D) of non-occluded pixels, the same cost after 8-path SGM on "
        f"{_f1(_m(MB, 'census_sgm'))} % and {_f1(_m(ETH, 'census_sgm'))} %, lower on all 27 pairs",
    )
    c = _contrast(MB, "mccnn_sgm", "census_sgm")
    cs = _contrast(MB, "mccnn_sgm", "census_sgm", scene=True)
    o = _contrast(MB, "mccnn_sgm", "sgbm")
    _check(
        t,
        f"MC-CNN + SGM has {_f1(_m(MB, 'mccnn_sgm'))} % against {_f1(_m(MB, 'census_sgm'))} % for "
        f"census SGM, lower on {c[2]} of {c[3]} pairs (interval {_iv(c)} points; {_iv(cs)} "
        f"resampling whole scenes), and is lower than tuned OpenCV ({_f1(_m(MB, 'sgbm'))} %) on "
        f"{o[2]} of {o[3]}.",
    )
    e = _contrast(ETH, "mccnn_sgm", "census_sgm")
    assert e[0] > 0  # census SGM ahead of MC-CNN + SGM on ETH3D
    _check(
        t,
        f"worse than census SGM on {e[3] - e[2]} of {e[3]} pairs ({_f1(_m(ETH, 'mccnn_sgm'))} % "
        f"against {_f1(_m(ETH, 'census_sgm'))} %, interval {_iv(e)})",
    )
    s = _contrast(ETH, "sgbm", "census_sgm")
    assert s[0] > 0
    _check(
        t,
        f"Census SGM has {_f1(_m(ETH, 'census_sgm'))} % against {_f1(_m(ETH, 'sgbm'))} % and is "
        f"lower on {s[3] - s[2]} of {s[3]} pairs, and the interval of the gap excludes zero "
        f"({_iv(s)}), although OpenCV is far better on `electro_3l` "
        f"({_f1(_img(ETH, 'electro_3l', 'sgbm'))} % against "
        f"{_f1(_img(ETH, 'electro_3l', 'census_sgm'))} %)",
    )
    half = {k: VSHIFT[("dy_0.5", k)]["change_vs_none"] for k in ("sgbm", "census_sgm", "mccnn_sgm")}
    assert max(VSHIFT[("dy_0.5", k)]["change_vs_none"] for k in LABELS) == half["census_sgm"]
    _check(
        t,
        f"raises its bad-2.0 by {half['census_sgm']:.1f} points, against {half['mccnn_sgm']:.1f} "
        f"for MC-CNN + SGM and {half['sgbm']:.1f} for OpenCV",
    )
    _check(
        t,
        f"It has {_f1(_m(MB, 'tinynet'))} % bad-2.0 on Middlebury against "
        f"{_range([_m(MB, k) for k in SGM_BASED + ['sgbm_default']])} % for the SGM-based methods, "
        f"and {_f1(TRAIN['mb2014']['tinynet']['noc']['bad2'])} % on its own 10 Middlebury training "
        f"pairs (census SGM {_f1(TRAIN['mb2014']['census_sgm']['noc']['bad2'])} %, MC-CNN + SGM "
        f"{_f1(TRAIN['mb2014']['mccnn_sgm']['noc']['bad2'])} %",
    )
    te, tm = _contrast(ETH, "sgbm", "sgbm_default"), _contrast(MB, "sgbm", "sgbm_default")
    assert _includes_zero(te) and _includes_zero(tm)
    _check(
        t,
        f"better than its default on ETH3D ({_f1(_m(ETH, 'sgbm_default'))} to "
        f"{_f1(_m(ETH, 'sgbm'))} %, lower on {te[2]} of {te[3]} pairs) and slightly worse on "
        f"Middlebury ({_m(MB, 'sgbm_default'):.2f} to {_m(MB, 'sgbm'):.2f} %); neither interval "
        "excludes zero",
    )
    _check(t, f"({len(_search('sgbm'))} settings, `results/search_sgbm.csv`)")
    n = [len(_search(k)) for k in ("sgbm", "sgm", "sgm4", "mccnn_sgm")]
    _check(t, f"{n[0]}, {n[1]}, {n[2]} and {n[3]} settings (`results/search_*.csv`)")
    _check(
        t,
        f"half-widths of about {_sgm_halfwidths(MB)} points on Middlebury and "
        f"{_sgm_halfwidths(ETH)} on ETH3D",
    )
    _check(
        t,
        f"census SGM has {_img(MB, 'Playtable', 'census_sgm'):.2f} against "
        f"{_img(MB, 'PlaytableP', 'census_sgm'):.2f} % bad-2.0 noc",
    )


def test_results_md_vshift_table():
    table = markdown_table(read_summary(RES / "vshift_summary.csv"))
    assert table in (ROOT / "docs" / "RESULTS.md").read_text()


def test_results_md_prose_numbers():
    t = RESULTS_MD
    _check(
        t,
        f"is wrong on {_f1(_m(MB, 'census_wta'))} % (Middlebury) and {_f1(_m(ETH, 'census_wta'))} "
        f"% (ETH3D) of non-occluded pixels; the same cost after 8-path SGM on "
        f"{_f1(_m(MB, 'census_sgm'))} % and {_f1(_m(ETH, 'census_sgm'))} %, lower on all 27 pairs",
    )
    p4, p8 = _params("sgm4"), _params("sgm")

    def pen(p):
        q = p["params"]
        return f"P1 = {q['P1']:g}, P2 = {q['P2']:g}, tau = {q['tau']:g}, q = {q['q']}"

    _check(t, f"(4 paths: {pen(p4)}; 8 paths: {pen(p8)})")
    e, m = _contrast(ETH, "census_sgm", "census_sgm4"), _contrast(MB, "census_sgm", "census_sgm4")
    assert e[1] < 0 and m[1] < 0  # "helps on both datasets"
    _check(
        t,
        f"ETH3D {_f1(_m(ETH, 'census_sgm4'))} to {_f1(_m(ETH, 'census_sgm'))} % (lower on {e[2]} "
        f"of {e[3]} pairs, interval {_iv(e)} points), Middlebury {_f1(_m(MB, 'census_sgm4'))} to "
        f"{_f1(_m(MB, 'census_sgm'))} % (lower on {m[2]} of {m[3]}, interval {_iv(m)})",
    )
    o4, o8 = p4["objective_mean_bad2_noc"], p8["objective_mean_bad2_noc"]
    assert o8 < o4
    _check(t, f"the 8-path optimum is lower too ({o8:.2f} against {o4:.2f} %")
    for ds in (MB, ETH):
        ratio = (
            RESULTS[ds]["census_sgm4"]["noc"]["runtime_ms_per_mpix_median"]
            / (RESULTS[ds]["census_sgm"]["noc"]["runtime_ms_per_mpix_median"])
        )
        assert 0.4 < ratio < 0.6  # "about half the run time"
    w = _contrast(MB, "mccnn_wta", "census_wta")
    assert w[2] == w[3]
    _check(
        t,
        f"its error is {_f1(_m(MB, 'mccnn_wta'))} % against {_f1(_m(MB, 'census_wta'))} % for "
        "census (lower on all 15 pairs",
    )
    c = _contrast(MB, "mccnn_sgm", "census_sgm")
    cs = _contrast(MB, "mccnn_sgm", "census_sgm", scene=True)
    o = _contrast(MB, "mccnn_sgm", "sgbm")
    _check(
        t,
        f"After the same SGM it is {_f1(_m(MB, 'mccnn_sgm'))} % against "
        f"{_f1(_m(MB, 'census_sgm'))} %: lower on {c[2]} of the {c[3]} pairs, interval {_iv(c)} "
        f"points ({_iv(cs)} when",
    )
    _check(t, f"also lower than tuned OpenCV ({_f1(_m(MB, 'sgbm'))} %) on {o[2]} of {o[3]} pairs")
    pooled = [RESULTS[MB][k]["noc"]["pooled_d1"] for k in ("mccnn_sgm", "census_sgm", "sgbm")]
    assert pooled == sorted(pooled)
    _check(t, " / ".join(f"{x:.2f}" for x in pooled) + " % for MC-CNN, census SGM, OpenCV")
    s, ss = _contrast(MB, "sgbm", "census_sgm"), _contrast(MB, "sgbm", "census_sgm", scene=True)
    assert _includes_zero(s) and _includes_zero(ss)
    _check(
        t,
        f"Census SGM is lower than OpenCV on {s[3] - s[2]} of {s[3]} pairs, but that gap is not "
        f"resolved (OpenCV minus census SGM: {_iv(s)} points; {_iv(ss)} by scene)",
    )

    def three(pair):
        return [_f1(_img(MB, pair, k)) for k in ("mccnn_sgm", "census_sgm", "sgbm")]

    me, pl, pi, mo = three("MotorcycleE"), three("PianoL"), three("Piano"), three("Motorcycle")
    _check(
        t,
        f"(MotorcycleE {me[0]} %, census SGM {me[1]} %, OpenCV {me[2]} %; PianoL {pl[0]} %, "
        f"{pl[1]} %, {pl[2]} %)",
    )
    d = {
        k: _img(MB, "PianoL", k) - _img(MB, "Piano", k) for k in ("mccnn_sgm", "census_sgm", "sgbm")
    }
    assert _img(MB, "PianoL", "mccnn_sgm") > 2 * _img(MB, "Piano", "mccnn_sgm")
    assert abs(d["census_sgm"] - d["mccnn_sgm"]) < 1 and d["sgbm"] > 2 * d["mccnn_sgm"]
    _check(
        t,
        f"its error more than doubles ({pi[0]} to {pl[0]} %), while census SGM's rises by a "
        f"similar amount ({pi[1]} to {pl[1]} %) and OpenCV's far more ({pi[2]} to {pl[2]} %)",
    )
    assert all(float(a) <= float(b) for a, b in zip(me[:2], mo[:2], strict=True))
    _check(t, f"only OpenCV's cost degrades ({mo[2]} to {me[2]} %)")
    e = _contrast(ETH, "mccnn_sgm", "census_sgm")
    mo = _contrast(ETH, "mccnn_sgm", "sgbm")
    assert e[0] > 0 and _includes_zero(mo)
    _check(
        t,
        f"against tuned OpenCV it is lower on {mo[2]} of {mo[3]} pairs, within the noise "
        f"({_iv(mo)})",
    )
    _check(
        t,
        f"MC-CNN + SGM has {_f1(_m(ETH, 'mccnn_sgm'))} % bad-2.0 against "
        f"{_f1(_m(ETH, 'census_sgm'))} % for census SGM and is worse on {e[3] - e[2]} of the "
        f"{e[3]} pairs (interval {_iv(e)} points)",
    )
    s = _contrast(ETH, "sgbm", "census_sgm")
    assert s[0] > 0
    _check(
        t,
        f"Tuned OpenCV ({_f1(_m(ETH, 'sgbm'))} %) is behind census SGM on {s[3] - s[2]} of {s[3]} "
        f"pairs, and the interval excludes zero (OpenCV minus census SGM: {_iv(s)} points)",
    )
    for pair, phrase in (
        ("electro_3l", "OpenCV is at {} % while census SGM and MC-CNN reach {} % and {} %"),
        ("electro_3s", "On `electro_3s` OpenCV has {} % against {} % and {} %"),
    ):
        _check(
            t,
            phrase.format(*(_f1(_img(ETH, pair, k)) for k in ("sgbm", "census_sgm", "mccnn_sgm"))),
        )
    wo = [_f1(_mean_without(ETH, k, "electro_3l")) for k in ("census_sgm", "sgbm", "mccnn_sgm")]
    _check(
        t,
        f"Without that pair the means are census SGM {wo[0]} %, OpenCV {wo[1]} %, MC-CNN {wo[2]} %",
    )
    d1 = _contrast(ETH, "sgbm", "census_sgm", "d1", "all")
    ep = _contrast(ETH, "sgbm", "census_sgm", "epe", "all")
    assert _includes_zero(d1) and _includes_zero(ep)
    for metric in ("d1", "epe"):
        assert _m(ETH, "census_sgm", "all", metric) < _m(ETH, "sgbm", "all", metric)
    assert min(RESULTS[ETH], key=lambda k: _m(ETH, k, "all", "epe")) == "mccnn_sgm"
    me = _contrast(ETH, "mccnn_sgm", "census_sgm", "epe", "all")
    assert _includes_zero(me)
    _check(
        t,
        f"MC-CNN + SGM has the lowest mean EPE on all pixels "
        f"({_m(ETH, 'mccnn_sgm', 'all', 'epe'):.2f} px), within the noise of census SGM "
        f"({_iv(me, 2)} px)",
    )
    _check(
        t,
        f"On all pixels census SGM also has the lower D1 ({_f1(_m(ETH, 'census_sgm', 'all', 'd1'))} "
        f"vs {_f1(_m(ETH, 'sgbm', 'all', 'd1'))} % for OpenCV, though OpenCV is lower on {d1[2]} of "
        f"{d1[3]} pairs; OpenCV minus census SGM {_iv(d1)}) and mean EPE "
        f"({_m(ETH, 'census_sgm', 'all', 'epe'):.2f} vs {_m(ETH, 'sgbm', 'all', 'epe'):.2f} px, "
        f"interval {_iv(ep, 2)}), both within the noise",
    )
    big = {
        k: [float(r["bad2_rate"]) for r in _bins(MB, k, 80, 140)]
        for k in ("sgbm", "census_sgm", "mccnn_sgm")
    }
    share = sum(int(r["n_pixels"]) for r in _bins(MB, "sgbm", 80, 140)) / sum(
        int(r["n_pixels"]) for r in _bins(MB, "sgbm", 0)
    )
    _check(
        t,
        f"OpenCV's bad-2.0 is {_range(big['sgbm'], '{:.0f}')} % per 10 px bin, own SGM "
        f"{_range(big['census_sgm'], '{:.0f}')} % and MC-CNN {_range(big['mccnn_sgm'], '{:.0f}')} %. "
        f"These bins hold {100 * share:.0f} % of the non-occluded pixels",
    )
    ball = [_f1(_m(MB, k, "all")) for k in ("sgbm", "census_sgm", "mccnn_sgm")]
    _check(
        t,
        f"all pixels (occluded included) is {ball[0]} % (OpenCV), {ball[1]} % (census SGM) and "
        f"{ball[2]} % (MC-CNN) on Middlebury",
    )
    assert min(RESULTS[MB], key=lambda k: _m(MB, k, "all", "epe")) == "mccnn_sgm"
    mc = _contrast(MB, "mccnn_sgm", "census_sgm", "epe", "all")
    mo = _contrast(MB, "mccnn_sgm", "sgbm", "epe", "all")
    oc = _contrast(MB, "sgbm", "census_sgm", "epe", "all")
    assert mc[1] < 0 and _includes_zero(mo) and _includes_zero(oc)
    _check(
        t,
        f"EPE on all pixels ({_m(MB, 'mccnn_sgm', 'all', 'epe'):.2f} px against "
        f"{_m(MB, 'sgbm', 'all', 'epe'):.2f} for OpenCV and {_m(MB, 'census_sgm', 'all', 'epe'):.2f} "
        f"for census SGM), below census SGM (interval {_iv(mc, 2)} px) but not resolved against "
        f"OpenCV ({_iv(mo, 2)} px, lower on {mo[2]} of {mo[3]} pairs); OpenCV and census SGM are "
        f"within the noise of each other ({_iv(oc, 2)} px)",
    )
    rows = _search("sgbm")
    rnd = min((r for r in rows if r["stage"] == "random"), key=lambda r: float(r["mean_bad2_noc"]))
    assert (rnd["block_size"], rnd["p1_mult"], rnd["p2_mult"], rnd["uniqueness"]) == (
        "5",
        "8",
        "32",
        "10",
    )
    assert (rnd["speckle_window"], rnd["mode"]) == ("100", "hh")
    b = _params("sgbm")
    q = b["params"]
    _check(t, f"best of 64 random settings ({float(rnd['mean_bad2_noc']):.2f} % on train+val)")
    _check(
        t,
        f"found block {q['block_size']}, P1 = {q['p1_mult']} bs² (P2 stays at {q['p2_mult']} bs²), "
        f"uniqueness {q['uniqueness']}, speckle window {q['speckle_window']}, speckle range "
        f"{q['speckle_range']} and a left-right threshold of {q['disp12_max_diff']} px "
        f"({b['objective_mean_bad2_noc']:.2f} %)",
    )
    te, tm = _contrast(ETH, "sgbm", "sgbm_default"), _contrast(MB, "sgbm", "sgbm_default")
    assert _includes_zero(te) and _includes_zero(tm)
    _check(
        t,
        f"helps ETH3D ({_f1(_m(ETH, 'sgbm_default'))} to {_f1(_m(ETH, 'sgbm'))} %, lower on "
        f"{te[2]} of {te[3]} pairs, interval {_iv(te)} points) and makes Middlebury slightly worse "
        f"({_m(MB, 'sgbm_default'):.2f} to {_m(MB, 'sgbm'):.2f} %, interval {_iv(tm)})",
    )
    tiny_big = [float(r["bad2_rate"]) for r in _bins(MB, "tinynet", 80)]
    _check(
        t,
        f"it has {_f1(_m(MB, 'tinynet'))} % bad-2.0 on Middlebury "
        f"({_range([_m(MB, k) for k in SGM_BASED + ['sgbm_default']])} % for the SGM-based methods) "
        f"and is wrong on {_range(tiny_big, '{:.0f}')} % of the pixels in every 10 px bin above 80 px",
    )
    tr = {
        (ds, k): _f1(TRAIN[ds][k]["noc"]["bad2"])
        for ds in ("mb2014", ETH)
        for k in ("tinynet", "census_sgm", "mccnn_sgm")
    }
    _check(
        t,
        f"{tr[('mb2014', 'tinynet')]} % bad-2.0 on the 10 Middlebury training pairs (EPE "
        f"{TRAIN['mb2014']['tinynet']['noc']['epe']:.1f} px), against {tr[('mb2014', 'census_sgm')]} % "
        f"for census SGM and {tr[('mb2014', 'mccnn_sgm')]} % for MC-CNN + SGM, and "
        f"{tr[(ETH, 'tinynet')]} % on the 12 ETH3D training pairs ({tr[(ETH, 'census_sgm')]} % and "
        f"{tr[(ETH, 'mccnn_sgm')]} %",
    )
    assert _includes_zero(_contrast(ETH, "tinynet", "sgbm", "epe", "all"))
    te = {k: _contrast(ETH, "tinynet", k, "epe", "all") for k in ("census_sgm", "mccnn_sgm")}
    td = {k: _contrast(ETH, "tinynet", k, "d1", "all") for k in ("sgbm", "census_sgm", "mccnn_sgm")}
    assert all(c[0] > 0 for c in [*te.values(), *td.values()])
    _check(
        t,
        f"its EPE all ({_m(ETH, 'tinynet', 'all', 'epe'):.2f} px) is within the noise of OpenCV, "
        f"though above census SGM's {_m(ETH, 'census_sgm', 'all', 'epe'):.2f} px and MC-CNN + SGM's "
        f"{_m(ETH, 'mccnn_sgm', 'all', 'epe'):.2f} px (intervals {_iv(te['census_sgm'], 2)} and "
        f"{_iv(te['mccnn_sgm'], 2)} px), and its D1 all ({_f1(_m(ETH, 'tinynet', 'all', 'd1'))} %) "
        f"is above OpenCV's {_f1(_m(ETH, 'sgbm', 'all', 'd1'))} %, census SGM's "
        f"{_f1(_m(ETH, 'census_sgm', 'all', 'd1'))} % and MC-CNN + SGM's "
        f"{_f1(_m(ETH, 'mccnn_sgm', 'all', 'd1'))} % (intervals {_iv(td['sgbm'])}, "
        f"{_iv(td['census_sgm'])} and {_iv(td['mccnn_sgm'])} points)",
    )
    b1 = [_m(ETH, k, "noc", "bad1") for k in ("sgbm", "census_sgm", "mccnn_sgm")]
    for k in ("sgbm", "census_sgm", "mccnn_sgm"):
        c = _contrast(ETH, k, "tinynet", "bad1")
        assert c[2] == c[3] == 12
    _check(
        t,
        f"with {_f1(_m(ETH, 'tinynet', 'noc', 'bad1'))} % of non-occluded pixels off by more than 1 "
        f"px against {_range(b1)} % for OpenCV, census SGM and MC-CNN + SGM (each lower on all 12 "
        "pairs)",
    )
    pt = {
        k: (_img(MB, "Playtable", k), _img(MB, "PlaytableP", k))
        for k in ("census_sgm", "mccnn_sgm", "sgbm", "tinynet")
    }
    assert [k for k, (a, b) in pt.items() if a > 2 * b] == ["census_sgm"]
    _check(
        t,
        "Playtable against PlaytableP is "
        + ", ".join(
            f"{pt[k][0]:.2f} vs {pt[k][1]:.2f} % for {name}"
            for k, name in (
                ("census_sgm", "census SGM"),
                ("mccnn_sgm", "MC-CNN + SGM"),
                ("sgbm", "OpenCV"),
            )
        )
        + f" and {pt['tinynet'][0]:.2f} vs {pt['tinynet'][1]:.2f} % for TinyStereoNet",
    )
    ch = {
        (c, k): VSHIFT[(c, k)]["change_vs_none"]
        for c in ("blur_only", "dy_0.5", "dy_1.0", "dy_-1.0")
        for k in LABELS
    }
    _check(
        t,
        f"A half-row shift costs census SGM {ch[('dy_0.5', 'census_sgm')]:.1f} points, MC-CNN + SGM "
        f"{ch[('dy_0.5', 'mccnn_sgm')]:.1f} and OpenCV {ch[('dy_0.5', 'sgbm')]:.1f}",
    )
    _check(t, f"costs census SGM only {ch[('blur_only', 'census_sgm')]:.1f}")
    row = [ch[(c, k)] for c in ("dy_1.0", "dy_-1.0") for k in ("sgbm", "census_sgm", "mccnn_sgm")]
    tiny = [ch[(c, "tinynet")] for c in ("dy_1.0", "dy_-1.0")]
    _check(
        t,
        f"A whole row costs each SGM-based method {_range(row, '{:.0f}')} points and TinyStereoNet, "
        f"which starts far behind, {_range(tiny, '{:.0f}')}",
    )
    best = min(_search("sgm"), key=lambda r: float(r["mean_bad2_noc"]))
    _check(
        t,
        f"the train+val error is {float(best['mean_bad2_eth3d_noc']):.2f} % on the 15 ETH3D pairs "
        f"and {float(best['mean_bad2_mb2014_noc']):.2f} % on the 13 Middlebury 2014 pairs",
    )
    pairs = _params("sgm")["pairs"]
    assert len(pairs) == 28 and sum(p[0].islower() for p in pairs) == 15
    mc = _params("mccnn")["params"]
    _check(
        t,
        f"The MC-CNN + SGM optimum moved to P1 = {mc['P1']:g}, P2 = {mc['P2']:g}, "
        f"tau = {mc['tau']:g}, q = {mc['q']}",
    )


def test_readme_tinynet_training_length():
    assert TINY_RUN < TINY_PLANNED
    assert f"--max-steps {TINY_RUN}" in (ROOT / "Makefile").read_text()
    _check(
        README,
        f"TinyStereoNet's training stopped at {TINY_RUN:,} of the {TINY_PLANNED:,} steps of its "
        "schedule",
    )
    _check(README, f"It ran {TINY_RUN:,} steps of a {TINY_PLANNED:,}-step cosine schedule")


def test_licence_section_names_every_weights_file_and_the_dataset_terms():
    text = (ROOT / "README.md").read_text()
    section = " ".join(text[text.index("## Licence") :].split())
    weights = sorted(p.name for p in (ROOT / "weights").glob("*.pt"))
    assert weights
    for name in weights:
        assert f"`weights/{name}`" in section, name
    for phrase in ("MIT licence", "CC BY-NC-SA 4.0", "derived from that data", "not assessed here"):
        assert phrase in section, phrase
