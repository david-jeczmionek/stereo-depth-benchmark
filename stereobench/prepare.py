"""Unpack the downloaded archives into the layout the loaders expect.

The 13 extra Middlebury 2014 scenes only exist at full resolution
(~2900 x 2000 px). They are downsampled here to quarter resolution so that
they match MiddEval3-Q, which is the resolution used for training and testing:

* images: 4x4 area averaging (``cv2.INTER_AREA``);
* disparity: median of the finite values in each 4x4 block, divided by 4,
  kept only where at least half of the block has ground truth;
* non-occluded mask: a left/right consistency check of the two full-resolution
  ground-truth maps (|d0(x) - d1(x - d0)| <= 1 px), then majority vote per
  block. The mask uses the MiddEval3 coding (255 visible, 128 occluded, 0 no GT).

Every step can be rerun after an interruption: archives are checked member
by member (name and size) and a downsampled scene is written to a temporary
folder that is renamed into place only when complete.
"""

from __future__ import annotations

import argparse
import math
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .download import MB2014_EXTRA_SCENES
from .io import format_calib, parse_calib, read_pfm, write_pfm

FACTOR = 4


def _block_view(a: np.ndarray, f: int) -> np.ndarray:
    h, w = a.shape[0] // f * f, a.shape[1] // f * f
    a = a[:h, :w]
    return a.reshape(h // f, f, w // f, f).swapaxes(1, 2).reshape(h // f, w // f, f * f)


def downsample_disparity(disp: np.ndarray, f: int = FACTOR, min_frac: float = 0.5) -> np.ndarray:
    """Block-median downsampling of a disparity map with ``inf`` holes."""
    blocks = _block_view(np.where(np.isfinite(disp), disp, np.nan), f)
    frac = np.isfinite(blocks).mean(axis=2)
    out = np.full(blocks.shape[:2], np.inf, np.float32)
    ok = frac >= min_frac
    out[ok] = np.nanmedian(blocks[ok], axis=1) / f
    return out


def nonocc_full(d0: np.ndarray, d1: np.ndarray, thresh: float = 1.0) -> np.ndarray:
    """Visible-in-both-views mask from left and right ground-truth disparities."""
    H, W = d0.shape
    fin = np.isfinite(d0)
    xs = np.arange(W)[None, :].repeat(H, 0)
    xr = np.round(xs - np.where(fin, d0, 0)).astype(np.int64)
    inside = fin & (xr >= 0) & (xr < W)
    xr_c = np.clip(xr, 0, W - 1)
    d1s = np.take_along_axis(d1, xr_c, axis=1)
    with np.errstate(invalid="ignore"):
        close = np.abs(d0 - d1s) <= thresh
    return inside & np.isfinite(d1s) & close


def downsample_scene(files: dict[str, bytes], f: int = FACTOR) -> dict[str, object]:
    """Downsample one Middlebury 2014 scene held in memory (name -> bytes)."""
    calib = parse_calib(files["calib.txt"].decode())
    d0 = read_pfm(files["disp0.pfm"])
    d1 = read_pfm(files["disp1.pfm"])
    H, W = d0.shape
    h, w = H // f, W // f
    out: dict[str, object] = {}
    for name in ("im0.png", "im1.png", "im1E.png", "im1L.png"):
        if name not in files:
            continue
        img = cv2.imdecode(np.frombuffer(files[name], np.uint8), cv2.IMREAD_COLOR)
        img = img[: h * f, : w * f]
        out[name] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    dq = downsample_disparity(d0, f)
    vis = _block_view(nonocc_full(d0, d1).astype(np.float32), f).mean(axis=2) >= 0.5
    mask = np.zeros((h, w), np.uint8)
    mask[np.isfinite(dq)] = 128
    mask[np.isfinite(dq) & vis] = 255
    out["disp0GT.pfm"] = dq
    out["mask0nocc.png"] = mask

    cq = dict(calib)
    for key in ("cam0", "cam1"):
        K = np.array(calib[key], dtype=np.float64)
        K[:2] /= f
        cq[key] = K
    cq["doffs"] = float(calib["doffs"]) / f
    cq["width"] = w
    cq["height"] = h
    cq["ndisp"] = math.ceil(float(calib["ndisp"]) / f)
    for key in ("vmin", "vmax"):
        if key in cq:
            cq[key] = float(calib[key]) / f
    out["calib.txt"] = format_calib(cq)
    return out


MB2014Q_FILES = ("calib.txt", "disp0GT.pfm", "mask0nocc.png", "im0.png", "im1.png")


def _is_complete(root: Path, members: list[tuple[str, int]]) -> bool:
    """True if every archive member (name, size in bytes; -1 for folders) exists under ``root``."""
    for name, size in members:
        path = root / name
        if not path.exists() or (size >= 0 and path.stat().st_size != size):
            return False
    return True


def prepare_mb2014(data: Path) -> None:
    """Build the quarter-resolution Middlebury 2014 scenes from the downloaded archives."""
    dst_root = data / "mb2014Q"
    tmp_root = (
        data / "mb2014Q.partial"
    )  # outside mb2014Q, so the loader never sees a half-written scene
    for scene in MB2014_EXTRA_SCENES:
        dst = dst_root / scene
        if all((dst / n).exists() for n in MB2014Q_FILES):
            continue
        zpath = data / "mb2014" / "zip" / f"{scene}-perfect.zip"
        want = {"calib.txt", "disp0.pfm", "disp1.pfm", "im0.png", "im1.png", "im1E.png", "im1L.png"}
        with zipfile.ZipFile(zpath) as z:
            files = {Path(n).name: z.read(n) for n in z.namelist() if Path(n).name in want}
        out = downsample_scene(files)
        tmp = tmp_root / scene
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for name, val in out.items():
            if name.endswith(".png"):
                cv2.imwrite(str(tmp / name), val)
            elif name.endswith(".pfm"):
                write_pfm(tmp / name, val)
            else:
                (tmp / name).write_text(val)
        shutil.rmtree(dst, ignore_errors=True)
        dst_root.mkdir(parents=True, exist_ok=True)
        tmp.rename(dst)
        print(f"mb2014Q/{scene}: {out['disp0GT.pfm'].shape}", flush=True)
    shutil.rmtree(tmp_root, ignore_errors=True)


def extract_middeval3(data: Path) -> None:
    """Extract (again) every trainingQ member that is missing or has the wrong size."""
    root = data / "middeval3"
    n_done = 0
    for zname in ("MiddEval3-data-Q.zip", "MiddEval3-GT0-Q.zip"):
        with zipfile.ZipFile(root / zname) as z:
            for info in z.infolist():
                if not info.filename.startswith("MiddEval3/trainingQ/"):
                    continue
                size = -1 if info.is_dir() else info.file_size
                if not _is_complete(root, [(info.filename, size)]):
                    z.extract(info, root)
                    n_done += 1
    if n_done:
        print(f"middeval3: extracted {n_done} trainingQ files")


def extract_eth3d(data: Path) -> None:
    """Extract each archive into a temporary folder and rename it into place unless complete."""
    import py7zr

    root = data / "eth3d"
    for name in ("two_view_training", "two_view_training_gt"):
        dst, tmp = root / name, root / f"{name}.partial"
        with py7zr.SevenZipFile(root / f"{name}.7z") as z:
            members = [(i.filename, -1 if i.is_directory else i.uncompressed) for i in z.list()]
        if _is_complete(dst, members):
            continue
        shutil.rmtree(tmp, ignore_errors=True)
        with py7zr.SevenZipFile(root / f"{name}.7z") as z:
            z.extractall(tmp)
        shutil.rmtree(dst, ignore_errors=True)
        tmp.rename(dst)
        print(f"eth3d: extracted {name}")


def extract_kitti(data: Path) -> bool:
    """Extract the KITTI 2015 training split if the user supplied the archive.

    Like the other extractors this repairs an interrupted run: every wanted
    member that is missing or has the wrong size is extracted again.
    """
    root = data / "kitti2015"
    zpath = root / "data_scene_flow.zip"
    if not zpath.exists():
        return False
    keep = (
        "training/image_2/",
        "training/image_3/",
        "training/disp_noc_0/",
        "training/disp_occ_0/",
    )
    n_done = 0
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            if not (info.filename.startswith(keep) and info.filename.endswith("_10.png")):
                continue
            if not _is_complete(root, [(info.filename, info.file_size)]):
                z.extract(info, root)
                n_done += 1
    if n_done:
        print(f"kitti2015: extracted {n_done} training files")
    return True


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description="unpack and downsample the stereo datasets")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--kitti", action="store_true", help="only extract KITTI 2015")
    args = p.parse_args(argv)
    if args.kitti:
        if not extract_kitti(args.data):
            raise SystemExit(f"put data_scene_flow.zip into {args.data / 'kitti2015'} first")
        return
    extract_middeval3(args.data)
    extract_eth3d(args.data)
    prepare_mb2014(args.data)


if __name__ == "__main__":
    main()
