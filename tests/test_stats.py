import numpy as np
import pytest

from stereobench.stats import bootstrap_ci, compare, paired_table, sign_test_p


def test_sign_test_exact_values():
    assert sign_test_p(5, 0) == pytest.approx(2 / 32)  # all five pairs won
    assert sign_test_p(3, 2) == pytest.approx(1.0)
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(13, 2) == pytest.approx(2 * (1 + 15 + 105) / 2**15)


def test_bootstrap_contains_known_shift_and_excludes_zero():
    rng = np.random.default_rng(1)
    diff = -1.0 + 0.3 * rng.standard_normal(15)
    lo, hi = bootstrap_ci(diff)
    assert lo < diff.mean() < hi
    assert hi < 0
    clusters = np.repeat(np.arange(5), 3)
    lo_c, hi_c = bootstrap_ci(diff, clusters)
    assert lo_c < diff.mean() < hi_c


def test_identical_methods_give_zero_difference():
    a = np.array([3.0, 1.0, 7.0, 2.0])
    r = compare(a, a.copy(), ["p1", "p2", "p3", "p4"], None)
    assert r["mean_diff"] == 0 and r["ci95_lo"] == 0 and r["ci95_hi"] == 0
    assert r["ties"] == 4 and r["a_lower"] == r["b_lower"] == 0 and r["sign_test_p"] == 1.0


def test_most_influential_pair_and_means_without_it():
    a = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    b = np.array([2.0, 2.0, 2.0, 2.0, -20.0])  # one pair flips the sign of the mean difference
    r = compare(a, b, list("vwxyz"), None)
    assert r["mean_diff"] > 0 and r["a_lower"] == 4 and r["b_lower"] == 1
    assert r["most_influential_pair"] == "z"
    assert r["mean_a_without_it"] == pytest.approx(1.0) and r["mean_b_without_it"] == pytest.approx(2.0)


def test_paired_table_reads_per_image_rows():
    rows = []
    for i, pair in enumerate(["Adirondack", "Motorcycle", "MotorcycleE"]):
        for method, base in (("sgbm", 10.0), ("census_sgm", 8.0)):
            for region in ("noc", "all"):
                rows.append({"dataset": "middeval3", "pair": pair, "method": method, "region": region, "bad2": base + i, "bad1": 0, "d1": 0, "epe": 0})
    t = [r for r in paired_table(rows) if r["metric"] == "bad2" and r["region"] == "noc"]
    assert len(t) == 1
    r = t[0]
    assert (r["method_a"], r["method_b"]) == ("sgbm", "census_sgm")
    assert r["mean_diff"] == pytest.approx(2.0) and r["b_lower"] == 3
    assert r["n_scenes"] == 2  # MotorcycleE belongs to the Motorcycle scene
