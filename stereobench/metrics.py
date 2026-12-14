"""Standard stereo error metrics.

All errors are absolute disparity errors in pixels *at the evaluated
resolution* (quarter resolution for Middlebury, native for ETH3D/KITTI).

* EPE      mean absolute disparity error
* D1       KITTI 2015 outlier rate: error > 3 px AND > 5 % of the true disparity
* bad-2.0  share of pixels with error > 2 px (Middlebury style)
* bad-1.0  share of pixels with error > 1 px (ETH3D's default threshold)
* bad-0.5  share of pixels with error > 0.5 px (at quarter resolution this is
           MiddEval3's default of 2 px at full resolution)

Percentages are returned in [0, 100].
"""

from __future__ import annotations

import numpy as np

METRICS = ("epe", "d1", "bad2", "bad1", "bad05")


def disparity_errors(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Metrics over ``mask``. The prediction must be finite on the mask (methods return dense maps)."""
    mask = mask & np.isfinite(gt)
    n = int(mask.sum())
    if n == 0:
        return {**{k: float("nan") for k in METRICS}, "n": 0}
    p = pred[mask].astype(np.float64)
    g = gt[mask].astype(np.float64)
    if not np.all(np.isfinite(p)):
        raise ValueError("prediction has non-finite values inside the evaluation mask")
    err = np.abs(p - g)
    return {
        "epe": float(err.mean()),
        "d1": float(100.0 * np.mean((err > 3.0) & (err > 0.05 * g))),
        "bad2": float(100.0 * np.mean(err > 2.0)),
        "bad1": float(100.0 * np.mean(err > 1.0)),
        "bad05": float(100.0 * np.mean(err > 0.5)),
        "n": n,
    }


def outlier_counts(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict[str, int]:
    """Raw counts so that pixel-pooled rates (KITTI devkit style) can be summed over images."""
    mask = mask & np.isfinite(gt)
    err = np.abs(pred[mask].astype(np.float64) - gt[mask])
    g = gt[mask]
    return {
        "n": int(mask.sum()),
        "d1": int(np.sum((err > 3.0) & (err > 0.05 * g))),
        "bad2": int(np.sum(err > 2.0)),
        "bad1": int(np.sum(err > 1.0)),
        "bad05": int(np.sum(err > 0.5)),
        "abs_err_sum": float(err.sum()),
    }


def error_by_disparity(
    pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per GT-disparity bin: pixel count, bad-2.0 count and summed absolute error.

    Pixels whose ground truth lies outside ``edges`` are not counted; the
    caller checks that the bins cover the data.
    """
    mask = mask & np.isfinite(gt)
    g = gt[mask]
    err = np.abs(pred[mask] - g)
    idx = np.digitize(g, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    nb = len(edges) - 1
    n = np.bincount(idx[ok], minlength=nb)
    bad = np.bincount(idx[ok], weights=(err[ok] > 2.0).astype(np.float64), minlength=nb)
    abs_sum = np.bincount(idx[ok], weights=err[ok], minlength=nb)
    return n, bad, abs_sum

