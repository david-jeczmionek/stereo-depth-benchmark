"""File formats: PFM (Middlebury/ETH3D), KITTI 16-bit PNG disparities, calib.txt."""

from __future__ import annotations

import io
import re
from pathlib import Path

import cv2
import numpy as np


def read_pfm(src: str | Path | bytes) -> np.ndarray:
    """Read a single-channel PFM file into a top-to-bottom float32 array.

    PFM stores rows bottom-to-top and encodes endianness in the sign of the
    scale factor, so both must be undone. Unknown disparities stay ``inf``.
    """
    if isinstance(src, (str, Path)):
        data = Path(src).read_bytes()
    else:
        data = src
    f = io.BytesIO(data)
    header = f.readline().decode("ascii").strip()
    if header not in ("Pf", "PF"):
        raise ValueError(f"not a PFM file (header {header!r})")
    channels = 1 if header == "Pf" else 3
    dims = f.readline().decode("ascii")
    while dims.startswith("#"):
        dims = f.readline().decode("ascii")
    w, h = (int(v) for v in dims.split())
    scale = float(f.readline().decode("ascii").strip())
    dtype = "<f4" if scale < 0 else ">f4"
    arr = np.frombuffer(f.read(w * h * channels * 4), dtype=dtype)
    shape = (h, w) if channels == 1 else (h, w, 3)
    return np.flipud(arr.reshape(shape)).astype(np.float32)


def write_pfm(path: str | Path, arr: np.ndarray) -> None:
    """Write a single-channel float32 PFM (little endian)."""
    arr = np.asarray(arr, dtype="<f4")
    if arr.ndim != 2:
        raise ValueError("only single-channel PFM is supported")
    h, w = arr.shape
    with open(path, "wb") as f:
        f.write(b"Pf\n")
        f.write(f"{w} {h}\n".encode("ascii"))
        f.write(b"-1.0\n")
        f.write(np.flipud(arr).tobytes())


def read_kitti_disparity(src: str | Path | bytes) -> tuple[np.ndarray, np.ndarray]:
    """Decode a KITTI 2015 disparity PNG.

    KITTI stores disparity as ``uint16 = round(d * 256)`` and uses 0 for
    pixels without ground truth. Returns (disparity float32, valid mask).
    """
    if isinstance(src, (str, Path)):
        raw = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    else:
        raw = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"could not read {src!r}")
    if raw.dtype != np.uint16 or raw.ndim != 2:
        raise ValueError(f"expected a single-channel uint16 PNG, got {raw.dtype} {raw.shape}")
    valid = raw > 0
    disp = raw.astype(np.float32) / 256.0
    return disp, valid


def write_kitti_disparity(path: str | Path, disp: np.ndarray, valid: np.ndarray | None = None) -> None:
    """Encode a disparity map in KITTI's 16-bit PNG format (the tests use it to build KITTI fixtures)."""
    disp = np.asarray(disp, dtype=np.float64)
    if valid is None:
        valid = np.isfinite(disp) & (disp > 0)
    enc = np.zeros(disp.shape, dtype=np.uint16)
    vals = np.clip(np.round(disp[valid] * 256.0), 1, 65535)
    enc[valid] = vals.astype(np.uint16)
    if not cv2.imwrite(str(path), enc):
        raise OSError(f"could not write {path}")


_MAT = re.compile(r"\[([^\]]*)\]")


def parse_calib(text: str) -> dict[str, float | np.ndarray]:
    """Parse a Middlebury / ETH3D ``calib.txt``.

    Camera matrices are returned as 3x3 arrays; everything else as floats.
    """
    out: dict[str, float | np.ndarray] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, val = (s.strip() for s in line.split("=", 1))
        m = _MAT.search(val)
        if m:
            nums = [float(v) for v in re.split(r"[\s;]+", m.group(1).strip()) if v]
            out[key] = np.array(nums, dtype=np.float64).reshape(3, 3)
        else:
            try:
                out[key] = float(val)
            except ValueError:
                pass
    return out


def format_calib(calib: dict[str, float | np.ndarray]) -> str:
    """Inverse of :func:`parse_calib` (used when writing downsampled scenes)."""
    lines = []
    for key, val in calib.items():
        if isinstance(val, np.ndarray):
            rows = "; ".join(" ".join(f"{v:g}" for v in row) for row in val)
            lines.append(f"{key}=[{rows}]")
        elif float(val).is_integer():
            lines.append(f"{key}={int(val)}")
        else:
            lines.append(f"{key}={val:g}")
    return "\n".join(lines) + "\n"


def read_gray(src: str | Path | bytes) -> np.ndarray:
    """Read an image as float32 grayscale in [0, 255].

    All methods work on grayscale so that colour (Middlebury) and grayscale
    (ETH3D, KITTI in this setup) scenes are treated identically.
    """
    if isinstance(src, (str, Path)):
        img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"could not read {src!r}")
    return img.astype(np.float32)
