import numpy as np
import pytest

from stereobench.stats import (
    MIN_CLUSTERS,
    bootstrap_ci,
    compare,
    paired_table,
    rectification_split,
    sign_flip_p,
    sign_test_p,
)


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
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([2.0, 3.0, 4.0, 5.0, -20.0])  # one pair flips the sign of the mean difference
    r = compare(a, b, list("vwxyz"), None)
    assert r["mean_diff"] == pytest.approx(4.2) and r["a_lower"] == 4 and r["b_lower"] == 1
    assert r["most_influential_pair"] == "z"
    assert r["mean_a_without_it"] == pytest.approx(2.5) and r["mean_b_without_it"] == pytest.approx(
        3.5
    )
    # leave-one-out means of the difference (-1, -1, -1, -1, 25): without z it is -1, without another pair 5.5
    assert r["loo_min_diff"] == pytest.approx(-1.0) and r["loo_max_diff"] == pytest.approx(5.5)


def test_bootstrap_interval_is_the_95_percent_one():
    """For 100 evenly spread values the interval of the mean is close to +-1.96 standard errors."""
    x = np.arange(100.0)
    lo, hi = bootstrap_ci(x, n_boot=20000)
    expected = 2 * 1.96 * x.std() / np.sqrt(len(x))
    assert (hi - lo) == pytest.approx(expected, rel=0.05)
    assert (lo + hi) / 2 == pytest.approx(x.mean(), abs=0.3)


def test_sign_flip_permutation_exact_values():
    assert sign_flip_p(np.array([1.0, 2.0, 3.0])) == pytest.approx(
        2 / 8
    )  # only +++ and --- reach |sum| = 6
    assert sign_flip_p(np.array([1.0, -1.0])) == 1.0
    d = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 2.0])
    assert sign_flip_p(d) == pytest.approx(2 / 64)
    # three clusters flip as blocks: 8 patterns, so the p-value cannot go below 2 / 8
    assert sign_flip_p(d, np.array(["a", "a", "b", "b", "c", "c"])) == pytest.approx(2 / 8)


def test_scene_interval_needs_enough_scenes():
    rng = np.random.default_rng(0)
    for n_scenes, finite in ((3, False), (MIN_CLUSTERS - 1, False), (MIN_CLUSTERS, True)):
        a = rng.uniform(5, 10, 2 * n_scenes)
        b = a + rng.uniform(0.5, 1.5, a.size)
        clusters = np.repeat([f"s{i}" for i in range(n_scenes)], 2)
        r = compare(a, b, [f"p{i}" for i in range(a.size)], clusters)
        assert np.isfinite(r["ci95_scene_lo"]) == finite
        assert bool(r["cluster_mean_diffs"]) != finite  # few scenes: listed one by one instead
        assert np.isfinite(r["perm_p_scene"])
    r = compare(
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([2.0, 2.5, 3.0, 3.0]),
        list("abcd"),
        np.array(["x", "x", "y", "y"]),
    )
    assert r["cluster_mean_diffs"] == "x -0.75; y +0.50"


def test_missing_method_gives_a_warning_not_a_silent_gap():
    rows = [
        {
            "dataset": "eth3d",
            "pair": f"electro_{i}l",
            "method": "sgbm",
            "region": "noc",
            "bad2": 1.0 + i,
        }
        for i in range(3)
    ]
    with pytest.warns(UserWarning, match="census_sgm"):
        assert paired_table(rows) == []


def test_rectification_split_means():
    rows = []
    vals = {
        "sgbm": [10, 12, 20],
        "census_sgm": [9, 10, 26],
        "mccnn_sgm": [8, 9, 20],
        "tinynet": [40, 40, 40],
    }
    for m, v in vals.items():
        for pair, x in zip(["ArtL", "Teddy", "Pipes"], v, strict=False):
            rows.append(
                {"dataset": "middeval3", "pair": pair, "method": m, "region": "noc", "bad2": x}
            )
            rows.append(
                {"dataset": "middeval3", "pair": pair, "method": m, "region": "all", "bad2": 99}
            )
    t = {
        (r["method_a"], r["method_b"], r["rectification"]): r
        for r in rectification_split(rows, {"ArtL", "Teddy"})
    }
    r = t[("census_sgm", "mccnn_sgm", "perfect")]
    assert r["n_pairs"] == 2 and r["mean_diff"] == pytest.approx(1.0) and r["b_lower"] == 2
    r = t[("census_sgm", "mccnn_sgm", "imperfect")]
    assert (
        r["n_pairs"] == 1
        and r["mean_diff"] == pytest.approx(6.0)
        and r["pair_diffs"] == "Pipes +6.00"
    )


def test_paired_table_reads_per_image_rows():
    rows = []
    for i, pair in enumerate(["Adirondack", "Motorcycle", "MotorcycleE"]):
        for method, base in (("sgbm", 10.0), ("census_sgm", 8.0)):
            for region in ("noc", "all"):
                rows.append(
                    {
                        "dataset": "middeval3",
                        "pair": pair,
                        "method": method,
                        "region": region,
                        "bad2": base + i,
                        "bad1": 0,
                        "d1": 0,
                        "epe": 0,
                    }
                )
    with pytest.warns(UserWarning, match="no rows for"):  # only two of the methods are present
        table = paired_table(rows)
    t = [r for r in table if r["metric"] == "bad2" and r["region"] == "noc"]
    assert len(t) == 1
    r = t[0]
    assert (r["method_a"], r["method_b"]) == ("sgbm", "census_sgm")
    assert r["mean_diff"] == pytest.approx(2.0) and r["b_lower"] == 3
    assert r["n_scenes"] == 2  # MotorcycleE belongs to the Motorcycle scene
