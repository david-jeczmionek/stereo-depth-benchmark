"""Thread limits and GPU synchronisation for timing.

Every library gets the same thread cap (default 3, override with
``STEREO_THREADS``): numba, OpenCV and torch. A cap is not the same as use:
OpenCV's StereoSGBM in MODE_HH and MODE_SGBM has no multi-threaded code path
(only MODE_SGBM_3WAY and MODE_HH4 are parallel), so the tuned OpenCV method
runs on one core while the numba SGM uses all three.
"""

from __future__ import annotations

import os


def n_threads() -> int:
    """Thread budget from ``STEREO_THREADS`` (default 3)."""
    return int(os.environ.get("STEREO_THREADS", "3"))


def set_threads(n: int | None = None) -> int:
    """Apply the thread budget to OpenMP, Numba, OpenCV and PyTorch; returns the number used."""
    n = n or n_threads()
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    import cv2
    import numba

    numba.set_num_threads(min(n, numba.config.NUMBA_NUM_THREADS))
    cv2.setNumThreads(n)
    try:
        import torch

        torch.set_num_threads(n)
    except ImportError:
        pass
    return n


def sync_device(device) -> None:
    """Wait for queued GPU work so wall-clock timings include it."""
    import torch

    if device is not None and device.type == "mps":
        torch.mps.synchronize()
    elif device is not None and device.type == "cuda":
        torch.cuda.synchronize()
