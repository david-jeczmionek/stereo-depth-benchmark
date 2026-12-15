"""Download the open stereo datasets used by the benchmark.

Only the official public servers are used:

* Middlebury MiddEval3 (quarter resolution, training ground truth) and the
  13 Middlebury 2014 scenes with ground truth that are *not* part of the
  MiddEval3 training set (full resolution, downsampled later by ``prepare``).
* ETH3D low-res two-view training images and ground truth.

KITTI 2015 is not downloaded: it sits behind a registration form, so the user
has to place ``data_scene_flow.zip`` in ``<data>/kitti2015/`` themselves.

Downloads are resumable in the simple sense that a file whose size already
matches the server's ``Content-Length`` is skipped.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import sys
import urllib.request
from pathlib import Path

MB_ROOT = "https://vision.middlebury.edu/stereo"
ETH3D_ROOT = "https://www.eth3d.net/data"

# Middlebury 2014 scenes with public ground truth that are not in MiddEval3
# training. They are used only for training/validation, which keeps every
# MiddEval3 training pair available as an untouched test scene.
MB2014_EXTRA_SCENES = [
    "Backpack",
    "Bicycle1",
    "Cable",
    "Classroom1",
    "Couch",
    "Flowers",
    "Mask",
    "Shopvac",
    "Sticks",
    "Storage",
    "Sword1",
    "Sword2",
    "Umbrella",
]


def file_list() -> list[tuple[str, str]]:
    """Return (url, relative destination path) for every archive."""
    files = [
        (f"{MB_ROOT}/submit3/zip/MiddEval3-data-Q.zip", "middeval3/MiddEval3-data-Q.zip"),
        (f"{MB_ROOT}/submit3/zip/MiddEval3-GT0-Q.zip", "middeval3/MiddEval3-GT0-Q.zip"),
        (f"{ETH3D_ROOT}/two_view_training.7z", "eth3d/two_view_training.7z"),
        (f"{ETH3D_ROOT}/two_view_training_gt.7z", "eth3d/two_view_training_gt.7z"),
    ]
    for s in MB2014_EXTRA_SCENES:
        files.append(
            (f"{MB_ROOT}/data/scenes2014/zip/{s}-perfect.zip", f"mb2014/zip/{s}-perfect.zip")
        )
    return files


# The Middlebury server rejects urllib's default User-Agent with 403.
_HEADERS = {"User-Agent": "stereobench-download/0.1"}


def _remote_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD", headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        n = r.headers.get("Content-Length")
    return int(n) if n is not None else None


def fetch(url: str, dest: Path, retries: int = 3) -> tuple[str, int]:
    """Download with a few retries (the Middlebury server sometimes stalls)."""
    for attempt in range(1, retries + 1):
        try:
            return _fetch_once(url, dest)
        except (OSError, RuntimeError) as e:
            if attempt == retries:
                raise
            print(f"retry {attempt} {dest.name}: {e}", flush=True)
    raise AssertionError("unreachable")


def _fetch_once(url: str, dest: Path) -> tuple[str, int]:
    """Download ``url`` to ``dest`` unless a complete copy already exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = _remote_size(url)
    if dest.exists() and size is not None and dest.stat().st_size == size:
        return f"skip {dest.name}", size
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    got = tmp.stat().st_size
    if size is not None and got != size:
        raise RuntimeError(f"{url}: expected {size} bytes, got {got}")
    tmp.rename(dest)
    return f"done {dest.name}", got


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, required=True, help="data root (outside the repo)")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args(argv)

    jobs = file_list()
    total = 0
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch, u, args.data / rel): u for u, rel in jobs}
        for fut in cf.as_completed(futs):
            msg, n = fut.result()
            total += n
            print(f"{msg:40s} {n / 1e6:8.1f} MB  {futs[fut]}", flush=True)
    print(f"total {total / 1e6:.1f} MB in {args.data}")


if __name__ == "__main__":
    sys.exit(main())
