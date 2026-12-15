"""Checks on the real datasets. Skipped when the data is not present (e.g. in CI)."""

import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest

from stereobench.datasets import ETH3D_NDISP, disparity_search_range, load_split, split_of

DATA = Path(os.environ.get("STEREO_DATA", Path.home() / "data" / "stereo-depth-benchmark"))
pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(
        not (DATA / "mb2014Q").exists(), reason="datasets not downloaded (make data)"
    ),
]


@pytest.fixture(scope="module")
def splits():
    return {s: load_split(DATA, s) for s in ("train", "val", "test")}


def test_split_sizes_and_no_scene_overlap(splits):
    assert [len(splits[s]) for s in ("train", "val", "test")] == [22, 6, 27]
    groups = {
        s: {(p.dataset.replace("middeval3", "mb"), p.group) for p in ps} for s, ps in splits.items()
    }
    # MiddEval3 and Middlebury 2014 scene names are compared as one namespace
    norm = {s: {(d.replace("mb2014", "mb"), g) for d, g in gs} for s, gs in groups.items()}
    assert not norm["train"] & norm["test"]
    assert not norm["val"] & norm["test"]
    assert not norm["train"] & norm["val"]
    for s, ps in splits.items():
        assert all(split_of(p) == s for p in ps)


def _warp_error(p) -> float:
    """Median |I_L(x) - I_R(x - d_gt)| on non-occluded pixels (grey levels)."""
    H, W = p.gt.shape
    ys, xs = np.nonzero(p.mask_noc)
    xr = xs - p.gt[ys, xs]
    ok = (xr >= 0) & (xr <= W - 2)
    ys, xs, xr = ys[ok], xs[ok], xr[ok]
    x0 = np.floor(xr).astype(int)
    a = xr - x0
    r = (1 - a) * p.right[ys, x0] + a * p.right[ys, x0 + 1]
    return float(np.median(np.abs(p.left[ys, xs] - r)))


def test_ground_truth_warps_right_onto_left(splits):
    """Our downsampled Middlebury 2014 GT must be as consistent as the official MiddEval3-Q GT."""
    mine = [_warp_error(p) for p in splits["train"] + splits["val"] if p.dataset == "mb2014"]
    official = [
        _warp_error(p)
        for p in splits["test"]
        if p.dataset == "middeval3" and not p.name.endswith(("E", "L"))
    ]
    assert np.median(mine) < 6.0
    assert np.median(mine) < 2.0 * np.median(official)  # loose: 2014 im1 exposures differ per scene


def test_downsampled_ground_truth_has_no_subpixel_offset(splits):
    """Shifting our quarter-resolution GT by +-1 px must not fit the images better."""
    best_at_zero = 0
    scenes = [p for p in splits["train"] if p.dataset == "mb2014"]
    for p in scenes:
        e0 = _warp_error(p)
        e_shift = [_warp_error(dataclasses.replace(p, gt=p.gt + s)) for s in (-1.0, 1.0)]
        best_at_zero += e0 <= min(e_shift)
    assert best_at_zero >= 0.8 * len(scenes)


def test_masks_are_nested(splits):
    for ps in splits.values():
        for p in ps:
            assert not (p.mask_noc & ~p.mask_all).any()
            assert np.isfinite(p.gt[p.mask_all]).all()
            assert np.nanmax(p.gt) < p.ndisp + 1


def test_eth3d_range_comes_from_train_and_val_and_covers_test(splits):
    """ETH3D_NDISP is derived from train + val ground truth only; the test pairs must still fit in it."""
    fit = [p for s in ("train", "val") for p in splits[s] if p.dataset == "eth3d"]
    assert disparity_search_range(max(float(np.nanmax(p.gt)) for p in fit)) == ETH3D_NDISP
    test = [p for p in splits["test"] if p.dataset == "eth3d"]
    assert max(float(np.nanmax(p.gt)) for p in test) <= ETH3D_NDISP - 1
