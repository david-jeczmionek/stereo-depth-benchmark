"""Download the open stereo datasets used by the benchmark.

Only the official public servers are used:

* Middlebury MiddEval3 (quarter resolution, training ground truth) and the
  13 Middlebury 2014 scenes with ground truth that are *not* part of the
  MiddEval3 training set (full resolution, downsampled later by ``prepare``).
* ETH3D low-res two-view training images and ground truth.

KITTI 2015 is not downloaded: it sits behind a registration form, so the user
has to place ``data_scene_flow.zip`` in ``<data>/kitti2015/`` themselves.

Downloads are resumable in the simple sense that a file whose size already
matches the server's ``Content-Length`` and whose SHA-256 is the expected one
is skipped. Every archive is checked against the SHA-256 in ``SHA256``, taken
from the copies behind the committed results; a mismatch stops with an error
instead of silently using different data.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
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


# SHA-256 of every archive, by file name, from the copies the committed results were computed
# from.
SHA256 = {
    "MiddEval3-data-Q.zip": "a1411f283b523541e0d2e8b3a1dd6618974a0e539aea0122490791a041fffc09",
    "MiddEval3-GT0-Q.zip": "489b6a4015951a3c865aa54c0f37dcb648b5d0efad8019264e22499cef35ca45",
    "two_view_training.7z": "cb7683a01ba037759f30b5a4f561d302453e20f1f7095cbdc51c8564b218224b",
    "two_view_training_gt.7z": "e440f7ec4444dfd2af33a44495f325a3aed06762432e2419277596ba7dcb9b40",
    "Backpack-perfect.zip": "c1af6865490ad6a18040e6c9875fa88594b6833d3cf38f284d9c1c53c77171b2",
    "Bicycle1-perfect.zip": "9bff3d11d042e46617b16615519ab9743f7f1d615fbea1182935d1eba76998e0",
    "Cable-perfect.zip": "6805d8e330bdc4a44410bfa0e0326f0c40072228a892239872c062b56cb83a41",
    "Classroom1-perfect.zip": "138314871346c927346558e7b829f4e859e3413f787546b40472615d850812d9",
    "Couch-perfect.zip": "f1d26f8775dbae7c2ce02a6373d95ac56e05c19c88ee8ac9850bcbd3bdf8e0ab",
    "Flowers-perfect.zip": "2bbd4ed034e0dfa82d47fa54bda4121731d3abc63117130e2ed32d599d0f1db1",
    "Mask-perfect.zip": "100fcecd3f184044ae7094e0701757845ef031c7a5b9b3f38a3a030790583942",
    "Shopvac-perfect.zip": "6393753d132b5c3171e085d65b45bee63c03df248d46a15a87260854ac7779d7",
    "Sticks-perfect.zip": "411a6781a49dd0d9884f6b19bd6c9ceebf48d49584a307825688f37c712a4e2b",
    "Storage-perfect.zip": "f54f369edcd094b82e4ae8bdd05072d11bf5095098036bab5a74b2c03acadd7e",
    "Sword1-perfect.zip": "b9e12e3ccf515014851ccfd0851a861c819ea2c7948c10894cf35ce22cec84ce",
    "Sword2-perfect.zip": "5aa3acab7fb10d49c1a1351ffcb9191f591fc2176f97fec67611a1564c61fc6f",
    "Umbrella-perfect.zip": "b10767d94f596b30e0ab4b8a607c6ea2dadc2b3276e9e2df301ef126e8d30f3a",
}


class ChecksumError(RuntimeError):
    """A downloaded archive does not have the expected SHA-256 (not retried)."""


def sha256_of(path: Path) -> str:
    """Hex SHA-256 of a file, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# The Middlebury server rejects urllib's default User-Agent with 403.
_HEADERS = {"User-Agent": "stereobench-download/0.1"}


def _remote_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD", headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        n = r.headers.get("Content-Length")
    return int(n) if n is not None else None


def fetch(url: str, dest: Path, sha256: str | None = None, retries: int = 3) -> tuple[str, int]:
    """Download with a few retries (the Middlebury server sometimes stalls)."""
    for attempt in range(1, retries + 1):
        try:
            return _fetch_once(url, dest, sha256)
        except ChecksumError:
            raise
        except (OSError, RuntimeError) as e:
            if attempt == retries:
                raise
            print(f"retry {attempt} {dest.name}: {e}", flush=True)
    raise AssertionError("unreachable")


def _fetch_once(url: str, dest: Path, sha256: str | None = None) -> tuple[str, int]:
    """Download ``url`` to ``dest`` unless a complete copy (size and hash) already exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = _remote_size(url)
    if dest.exists() and size is not None and dest.stat().st_size == size:
        if sha256 is None or sha256_of(dest) == sha256:
            return f"skip {dest.name}", size
        print(f"{dest.name}: SHA-256 differs from the expected one, downloading again", flush=True)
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
    if sha256 is not None and (digest := sha256_of(tmp)) != sha256:
        tmp.unlink()
        raise ChecksumError(
            f"{url}: SHA-256 {digest}, expected {sha256}. The file differs from the one the "
            "committed results were computed from (changed on the server, or a damaged download)."
        )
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
        futs = {ex.submit(fetch, u, args.data / rel, SHA256[Path(rel).name]): u for u, rel in jobs}
        for fut in cf.as_completed(futs):
            msg, n = fut.result()
            total += n
            print(f"{msg:40s} {n / 1e6:8.1f} MB  {futs[fut]}", flush=True)
    print(f"total {total / 1e6:.1f} MB in {args.data}")


if __name__ == "__main__":
    sys.exit(main())
