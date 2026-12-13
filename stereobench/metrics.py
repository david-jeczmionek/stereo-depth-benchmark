"""Standard stereo error metrics and the disparity-to-depth conversion.

All errors are absolute disparity errors in pixels *at the evaluated
resolution* (quarter resolution for Middlebury, native for ETH3D/KITTI).

* EPE      mean absolute disparity error
* D1       KITTI 2015 outlier rate: error > 3 px AND > 5 % of the true disparity
* bad-2.0  share of pixels with error > 2 px (Middlebury style)
* bad-1.0  share of pixels with error > 1 px

Percentages are returned in [0, 100].
"""

from __future__ import annotations

import numpy as np

METRICS = ("epe", "d1", "bad2", "bad1")


def disparity_errors(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Metrics over ``mask``. The prediction must be finite on the mask (methods return dense maps)."""
    mask = mask & np.isfinite(gt)
    n = int(mask.sum())
    if n == 0:
        return {"epe": float("nan"), "d1": float("nan"), "bad2": float("nan"), "bad1": float("nan"), "n": 0}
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
        "abs_err_sum": float(err.sum()),
    }


def error_by_disparity(
    pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per GT-disparity bin: pixel count, bad-2.0 count and summed absolute error."""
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


def disparity_to_depth(disp: np.ndarray, focal_px: float, baseline: float, doffs: float = 0.0) -> np.ndarray:
    """Depth Z = f * B / (d + doffs), in the unit of ``baseline``.

    ``doffs`` is the x-difference of the two principal points (Middlebury
    calib files give it; for KITTI and ETH3D it is 0). Non-positive
    ``d + doffs`` has no finite depth and maps to ``inf``.
    A disparity error dd turns into a depth error of about Z^2 / (f B) * dd,
    so the same pixel error costs far more depth accuracy at long range.
    """
    denom = np.asarray(disp, dtype=np.float64) + doffs
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(denom > 0, focal_px * baseline / denom, np.inf)
    return z
