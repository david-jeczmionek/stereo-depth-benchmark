import numpy as np
import pytest

from stereobench.metrics import disparity_errors, disparity_to_depth, error_by_disparity, outlier_counts


def _case():
    gt = np.array([[10.0, 20.0, 100.0], [40.0, np.nan, 2.0]], np.float32)
    pred = np.array([[10.5, 23.5, 104.0], [41.5, 0.0, 6.0]], np.float32)
    # abs errors on valid pixels: 0.5, 3.5, 4.0, 1.5, (nan gt skipped), 4.0
    mask = np.ones_like(gt, bool)
    return gt, pred, mask


def test_metrics_against_hand_computed_values():
    gt, pred, mask = _case()
    m = disparity_errors(pred, gt, mask)
    assert m["n"] == 5
    assert m["epe"] == pytest.approx((0.5 + 3.5 + 4.0 + 1.5 + 4.0) / 5)
    # D1: err > 3 AND err > 5 % of gt
    #   3.5 @ 20  -> 3.5 > 1.0  yes
    #   4.0 @ 100 -> 4.0 > 5.0  no (large disparity, relative error small)
    #   4.0 @ 2   -> 4.0 > 0.1  yes
    assert m["d1"] == pytest.approx(100 * 2 / 5)
    assert m["bad2"] == pytest.approx(100 * 3 / 5)  # 3.5, 4.0, 4.0
    assert m["bad1"] == pytest.approx(100 * 4 / 5)  # all but 0.5


def test_mask_restricts_pixels():
    gt, pred, mask = _case()
    mask[0, 1] = False  # drop the 3.5 px error
    m = disparity_errors(pred, gt, mask)
    assert m["n"] == 4
    assert m["bad2"] == pytest.approx(100 * 2 / 4)
    assert m["d1"] == pytest.approx(100 * 1 / 4)


def test_exact_threshold_is_not_an_outlier():
    gt = np.array([[10.0, 10.0]], np.float32)
    pred = np.array([[12.0, 13.0]], np.float32)  # errors exactly 2 and 3
    m = disparity_errors(pred, gt, np.ones_like(gt, bool))
    assert m["bad2"] == pytest.approx(50.0)  # "> 2", not ">= 2": only the 3 px error counts
    assert m["d1"] == pytest.approx(0.0)  # "> 3": neither counts


def test_non_finite_prediction_raises():
    gt, pred, mask = _case()
    pred[0, 0] = np.nan
    with pytest.raises(ValueError):
        disparity_errors(pred, gt, mask)


def test_pooled_counts_match_rates():
    gt, pred, mask = _case()
    c = outlier_counts(pred, gt, mask)
    assert c["n"] == 5 and c["d1"] == 2 and c["bad2"] == 3 and c["bad1"] == 4
    assert c["abs_err_sum"] == pytest.approx(13.5)


def test_error_by_disparity_bins():
    gt, pred, mask = _case()
    n, bad, abs_sum = error_by_disparity(pred, gt, mask, np.array([0.0, 15.0, 50.0, 200.0]))
    assert n.tolist() == [2, 2, 1]  # {10, 2}, {20, 40}, {100}
    assert bad.tolist() == [1, 1, 1]
    assert abs_sum.tolist() == pytest.approx([4.5, 5.0, 4.0])


def test_disparity_to_depth():
    # Middlebury-style: Z = f * B / (d + doffs)
    z = disparity_to_depth(np.array([10.0, 0.0, -10.0]), focal_px=1000.0, baseline=100.0, doffs=10.0)
    assert z[0] == pytest.approx(1000 * 100 / 20)
    assert z[1] == pytest.approx(1000 * 100 / 10)
    assert np.isinf(z[2])  # d + doffs = 0: point at infinity
    # KITTI-style (doffs = 0): 721 px focal, 0.54 m baseline, 30 px -> ~12.98 m
    assert disparity_to_depth(np.array([30.0]), 721.0, 0.54)[0] == pytest.approx(12.978, abs=1e-3)
    assert np.isinf(disparity_to_depth(np.array([0.0]), 721.0, 0.54)[0])
