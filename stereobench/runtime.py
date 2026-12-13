"""Thread limits and timing helpers.

Runtimes are only comparable if every method gets the same CPU budget, so
numba, OpenCV and torch are all pinned to the same thread count (default 3,
override with ``STEREO_THREADS``).
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager


def n_threads() -> int:
    return int(os.environ.get("STEREO_THREADS", "3"))


def set_threads(n: int | None = None) -> int:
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


@contextmanager
def timer(out: dict, key: str, device=None):
    sync_device(device)
    t0 = time.perf_counter()
    yield
    sync_device(device)
    out[key] = time.perf_counter() - t0
