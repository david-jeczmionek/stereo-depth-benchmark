import cv2
import numpy as np
import pytest

from stereobench.sgm import (
    PATHS_8,
    SGMParams,
    _p2,
    aggregate,
    census_cost,
    census_sgm,
    census_transform,
    fill_background,
    lr_check,
    pad_left,
    sgm_from_cost,
    wta_subpixel,
)


def textured(h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.uniform(0, 255, (h, w)).astype(np.float32)
    return cv2.GaussianBlur(img, (3, 3), 0)


def shifted_pair(h=60, w=120, d=6, seed=0):
    """Right image = left shifted so that left (y, x) matches right (y, x - d)."""
    base = textured(h, w + d, seed)
    left = base[:, :w].copy()
    right = base[:, d : d + w].copy()
    return left, right


def test_census_bits_known_pattern():
    img = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], np.float32)
    code = census_transform(img, 3, 3)[1, 1]
    # neighbours in raster order (centre skipped): 1 2 3 4 6 7 8 9; bit = neighbour < 5
    expected = int("11110000", 2)
    assert int(code) == expected


def test_census_ties_are_not_darker():
    """A bit is set only for strictly darker neighbours, so a flat patch has an all-zero code."""
    assert int(census_transform(np.full((3, 3), 5.0, np.float32), 3, 3)[1, 1]) == 0


def test_census_cost_zero_for_identical_images():
    img = textured(20, 30)
    C = census_cost(img, img, 4)
    assert C.shape == (20, 30, 4)
    assert np.all(C[:, :, 0] == 0)
    assert np.all(C[:, 0, 1:] == 62)  # x - d < 0 gets the invalid (max) cost for 7x9


@pytest.mark.parametrize("paths", [4, 8])
def test_sgm_recovers_constant_disparity(paths):
    d = 6
    left, right = shifted_pair(d=d)
    out = census_sgm(left, right, 24, SGMParams(paths=paths))
    err = np.abs(out.disp - d)[:, d + 4 :]  # leftmost columns have no match
    assert (err < 0.5).mean() > 0.99
    assert out.valid[:, d + 4 :].mean() > 0.98


@pytest.mark.parametrize("vertex", [2.3, 4.7])
def test_wta_subpixel_parabola_vertex(vertex):
    """A quadratic cost is located exactly, which pins the sign of the sub-pixel offset.

    For 2.3 the integer minimum is 2 (offset +0.3), for 4.7 it is 5 (offset -0.3).
    """
    S = ((np.arange(8) - vertex) ** 2)[None, None, :].astype(np.float32)
    assert wta_subpixel(S)[0, 0] == pytest.approx(vertex, abs=1e-5)


def test_edge_aware_p2():
    """P2 is divided by q across a guide-image step >= tau and never drops below P1."""
    I = np.array([[0, 100, 103]], np.float32)
    f = np.float32
    assert _p2(I, 0, 1, 0, 0, f(8), f(96), f(15), f(4)) == pytest.approx(24.0)  # step 100 >= tau
    assert _p2(I, 0, 2, 0, 1, f(8), f(96), f(15), f(4)) == pytest.approx(96.0)  # step 3 < tau
    assert _p2(I, 0, 1, 0, 0, f(8), f(96), f(15), f(100)) == pytest.approx(8.0)  # clamped to P1


def _aggregate_reference(C, I, P1, P2, tau, q, dirs):
    """Direct implementation of the SGM recursion, one pixel at a time."""
    H, W, D = C.shape
    S = np.zeros((H, W, D), np.float64)
    for dy, dx in dirs:
        L = np.zeros((H, W, D), np.float64)
        ys = range(H) if dy >= 0 else range(H - 1, -1, -1)
        xs = list(range(W) if dx >= 0 else range(W - 1, -1, -1))
        for y in ys:
            for x in xs:
                yp, xp = y - dy, x - dx
                if not (0 <= yp < H and 0 <= xp < W):
                    L[y, x] = C[y, x]
                    continue
                p2 = P2 / q if abs(I[y, x] - I[yp, xp]) >= tau else P2
                p2 = max(p2, P1)
                Lp = L[yp, xp]
                m = Lp.min()
                for d in range(D):
                    cands = [Lp[d], m + p2]
                    if d > 0:
                        cands.append(Lp[d - 1] + P1)
                    if d < D - 1:
                        cands.append(Lp[d + 1] + P1)
                    L[y, x, d] = C[y, x, d] + min(cands) - m
        S += L
    return S


def test_aggregation_with_edge_aware_p2_matches_direct_recursion():
    """All 8 paths with q > 1 (as in the searched parameters) against the plain recursion."""
    C = np.random.default_rng(0).uniform(0, 60, (9, 11, 6)).astype(np.float32)
    I = np.zeros((9, 11), np.float32)
    I[:, 6:] = 100
    I[5:, :] += 50
    ref = _aggregate_reference(C.astype(np.float64), I, 8.0, 96.0, 15.0, 4.0, PATHS_8)
    np.testing.assert_allclose(
        aggregate(C, I, 8, 96, paths=8, tau=15, q=4), ref, rtol=1e-5, atol=1e-3
    )


def test_wta_alone_recovers_constant_disparity():
    d = 9
    left, right = shifted_pair(d=d, seed=3)
    out = census_sgm(left, right, 24, SGMParams(paths=0))
    assert (np.abs(out.disp - d)[:, d + 4 :] < 0.5).mean() > 0.97


def test_sgm_two_planes_with_occlusion():
    """Foreground square at d=12 over background d=4: SGM gets both, LR check flags occlusion."""
    h, w = 80, 140
    bg = textured(h, w + 40, 1)
    fg = textured(h, w + 40, 2)
    gt = np.full((h, w), 4.0, np.float32)
    gt[20:60, 50:90] = 12.0
    left = np.empty((h, w), np.float32)
    right = np.empty((h, w), np.float32)
    # right image: background shifted by 4, foreground square shifted by 12
    for y in range(h):
        for x in range(w):
            right[y, x] = bg[y, x + 4 + 20]
    for y in range(20, 60):
        for x in range(50 - 12, 90 - 12):
            right[y, x] = fg[y, x + 12]
    for y in range(h):
        for x in range(w):
            left[y, x] = fg[y, x] if gt[y, x] == 12 else bg[y, x + 20]
    out = census_sgm(left, right, 24)
    inner = np.zeros_like(gt, bool)
    inner[:, 30:] = True
    good = np.abs(out.disp - gt) < 1.0
    assert good[inner].mean() > 0.95
    # background just left of the square (x in [42, 50)) is hidden behind it in the right view
    occl = np.zeros_like(gt, bool)
    occl[25:55, 43:49] = True
    assert out.valid[occl].mean() < 0.5


def test_lr_check_and_fill():
    dL = np.full((1, 7), 2.0, np.float32)
    dR = np.array([[2, 2, 2, 2, 7, 2, 2]], np.float32)
    ok = lr_check(dL, dR, np.float32(1.0))
    # x=0,1: x-d < 0 (no match); x=2..5 -> xr=0..3 agree; x=6 -> xr=4 disagrees
    assert ok.tolist() == [[False, False, True, True, True, True, False]]
    disp = np.array([[5, 9, 9, 2, 7, 3]], np.float32)
    valid = np.array([[True, False, False, True, False, True]])
    filled = fill_background(disp, valid)
    assert filled.tolist() == [[5, 2, 2, 2, 2, 3]]  # min of neighbours = background


def test_lr_check_rounds_to_nearest_column():
    """x - dL = 5 - 2.4 = 2.6 is compared with the right disparity at column 3, not 2."""
    dL = np.full((1, 7), 2.4, np.float32)
    dR = np.full((1, 7), 9.0, np.float32)
    dR[0, 3] = 2.4
    ok = lr_check(dL, dR, np.float32(1.0))
    assert ok[0, 5] and not ok[0, 4]


def test_fill_background_borders_and_empty_rows():
    disp = np.array([[1, 4, 6], [9, 9, 9]], np.float32)
    valid = np.array([[False, True, False], [False, False, False]])
    filled = fill_background(disp, valid)
    assert filled.tolist() == [[4, 4, 4], [0, 0, 0]]


def test_external_cost_volume_plugs_in():
    """A cost that is minimal at the true disparity is recovered regardless of scale."""
    H, W, D, d = 30, 50, 10, 3
    rng = np.random.default_rng(0)
    C = rng.uniform(0.5, 1.5, (H, W, D)).astype(np.float32)
    C[:, :, d] = 0.1
    out = sgm_from_cost(C, np.zeros((H, W), np.float32), SGMParams(P1=0.05, P2=0.5))
    assert (np.abs(out.raw - d) < 0.5).mean() > 0.99


def test_lr_check_threshold_is_inclusive():
    """A left-right difference of exactly the threshold passes; anything above is rejected."""
    dL = np.full((1, 8), 2.0, np.float32)
    dR = np.full((1, 8), 2.0, np.float32)
    dR[0, 2] = 3.0  # read by x = 4: difference exactly 1.0
    dR[0, 3] = 3.25  # read by x = 5: difference 1.25
    ok = lr_check(dL, dR, np.float32(1.0))
    assert ok[0, 4] and not ok[0, 5]
    assert not ok[0, :2].any()  # x - d < 0


def _spike_cost(h=9, w=12, nd=8):
    """Cost volume whose minimum is disparity 2 everywhere except one pixel at disparity 6."""
    C = np.full((h, w, nd), 10.0, np.float32)
    C[:, :, 2] = 0.0
    C[4, 6, 2], C[4, 6, 6] = 10.0, 0.0
    return C


def test_median_filter_removes_a_single_pixel_outlier():
    C = _spike_cost()
    guide = np.zeros(C.shape[:2], np.float32)
    kept = sgm_from_cost(C, guide, SGMParams(paths=0, median=0, lr_thresh=0)).disp
    gone = sgm_from_cost(C, guide, SGMParams(paths=0, median=3, lr_thresh=0)).disp
    assert kept[4, 6] == pytest.approx(6.0) and gone[4, 6] == pytest.approx(2.0)


def test_left_padding_is_the_pipeline_on_padded_images_cropped_before_filling():
    """pad=k runs census, aggregation, WTA, median and LR check on the padded pair, crops, then fills."""
    left, right = shifted_pair(h=40, w=90, d=9, seed=4)
    p, k = SGMParams(), 24
    padded = census_sgm(pad_left(left, k), pad_left(right, k), 24, p, pad=0)
    out = census_sgm(left, right, 24, p)  # pad defaults to ndisp
    assert out.disp.shape == left.shape
    assert np.array_equal(out.raw, padded.raw[:, k:])
    assert np.array_equal(out.valid, padded.valid[:, k:])
    assert np.array_equal(out.disp, fill_background(out.raw, out.valid))
    assert pad_left(left, 3)[:, :4].tolist() == np.repeat(left[:, :1], 4, axis=1).tolist()


def test_left_padding_fixes_most_of_the_out_of_view_border():
    """Pixels whose match lies left of the right image (x < d): without padding they can only
    take disparities up to x, and many of those pass the LR check."""
    d = 12
    left, right = shifted_pair(h=60, w=160, d=d)
    ok = {}
    for pad in (0, 24):
        out = census_sgm(left, right, 24, SGMParams(), pad=pad)
        err = np.abs(out.disp - d)
        assert (err[:, d + 4 :] < 0.5).mean() > 0.99  # the rest of the image is unaffected
        ok[pad] = (err[:, :d] < 1.0).mean()
    assert ok[0] < 0.3 and ok[24] > 0.5


def test_sgm_from_cost_rejects_a_cost_volume_of_the_wrong_width():
    C = census_cost(textured(20, 30), textured(20, 30, 1), 4)
    with pytest.raises(ValueError, match="padded image"):
        sgm_from_cost(C, textured(20, 30), SGMParams(), pad=4)
