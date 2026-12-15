"""Dataset loaders and the scene-level train / val / test split.

All loaders return :class:`StereoPair` objects with grayscale float images,
a ground-truth disparity map (``nan`` where unknown), the "all" mask (every
pixel with ground truth) and the "non-occluded" mask.

Split (no scene appears in two parts; image variants of one scene such as
MotorcycleE or the ETH3D ``_1l``/``_1s`` pairs always stay together):

* train: 10 Middlebury 2014 scenes not in MiddEval3 + ETH3D delivery_area, playground
* val:   3 Middlebury 2014 scenes + ETH3D facade, forest
* test:  all 15 MiddEval3 training pairs + ETH3D electro, terrace, terrains
* KITTI 2015 (if present): all 200 training pairs, test only (cross-dataset).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .io import parse_calib, read_gray, read_kitti_disparity, read_pfm

MB2014_VAL = ["Bicycle1", "Couch", "Storage"]
ETH3D_GROUPS = {
    "train": ["delivery_area", "playground"],
    "val": ["facade", "forest"],
    "test": ["electro", "terrace", "terrains"],
}
# Disparity search range for ETH3D. Its calib files set ndisp to the image
# width (707-942 px), far wider than the scenes need, so the range is derived
# from the ground truth of the train and val pairs only (test pairs play no
# part): their largest disparity is 61.3 px (val, forest_1s), and
# disparity_search_range(61.3) = 64. The test pairs reach at most 46.0 px, so
# no test pixel lies outside the range. `python -m stereobench.datasets --data <dir>`
# (run by `make data`) writes these numbers to results/eth3d_disparity_range.json, and
# tests/test_data.py recomputes the value from the data.
ETH3D_NDISP = 64
KITTI_NDISP = 192
SEARCH_STEP = 16  # OpenCV StereoSGBM needs numDisparities divisible by 16


def disparity_search_range(max_disparity: float, step: int = SEARCH_STEP) -> int:
    """Number of integer disparities (0 .. n-1) to search so that ``max_disparity`` is inside.

    Rounded up to a multiple of ``step`` so that OpenCV, which would round up
    anyway, and the census SGM search exactly the same range.
    """
    return int(step * math.ceil((math.floor(max_disparity) + 1) / step))


@dataclass
class StereoPair:
    """One rectified stereo pair with ground truth.

    ``gt`` is the left-view disparity in pixels (``inf``/``nan`` where unknown);
    ``mask_noc`` marks non-occluded valid pixels and ``mask_all`` all valid pixels.
    ``ndisp`` is the disparity search range in pixels.
    """

    name: str
    dataset: str
    group: str  # scene identity used for the split
    left: np.ndarray
    right: np.ndarray
    gt: np.ndarray
    mask_all: np.ndarray
    mask_noc: np.ndarray
    ndisp: int
    calib: dict = field(default_factory=dict)
    extra_right: dict = field(default_factory=dict)  # e.g. {"E": exposure-changed right image}

    @property
    def shape(self) -> tuple[int, int]:
        """(height, width) of the left image in pixels."""
        return self.left.shape  # type: ignore[return-value]


def _gt_and_masks(
    disp: np.ndarray, mask_png: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fin = np.isfinite(disp)
    mask_all = fin & (mask_png > 0)
    mask_noc = fin & (mask_png == 255)
    gt = np.where(mask_all, disp, np.nan).astype(np.float32)
    return gt, mask_all, mask_noc


def load_middlebury_dir(
    scene_dir: Path, dataset: str, group: str, extra: bool = False
) -> StereoPair:
    """Load one Middlebury-format scene folder (im0/im1, disp0GT.pfm, mask0nocc.png, calib.txt)."""
    calib = parse_calib((scene_dir / "calib.txt").read_text())
    disp = read_pfm(scene_dir / "disp0GT.pfm")
    mask_png = cv2.imread(str(scene_dir / "mask0nocc.png"), cv2.IMREAD_GRAYSCALE)
    gt, mask_all, mask_noc = _gt_and_masks(disp, mask_png)
    extras = {}
    if extra:
        for tag in ("E", "L"):
            p = scene_dir / f"im1{tag}.png"
            if p.exists():
                extras[tag] = read_gray(p)
    return StereoPair(
        name=scene_dir.name,
        dataset=dataset,
        group=group,
        left=read_gray(scene_dir / "im0.png"),
        right=read_gray(scene_dir / "im1.png"),
        gt=gt,
        mask_all=mask_all,
        mask_noc=mask_noc,
        ndisp=int(calib["ndisp"]),
        calib=calib,
        extra_right=extras,
    )


def _middeval3_group(name: str) -> str:
    # MotorcycleE / PianoL / PlaytableP are the same scene as their base name.
    return re.sub(r"(?<=[a-z])[ELP]$", "", name)


def load_middeval3(data: Path) -> list[StereoPair]:
    """Load the MiddEval3 quarter-resolution training pairs (the test set of this benchmark)."""
    root = data / "middeval3" / "MiddEval3" / "trainingQ"
    return [
        load_middlebury_dir(d, "middeval3", _middeval3_group(d.name))
        for d in sorted(root.iterdir())
        if d.is_dir()
    ]


def load_mb2014q(data: Path, extra: bool = False) -> list[StereoPair]:
    """Load the prepared Middlebury 2014 quarter-resolution scenes (train and validation)."""
    root = data / "mb2014Q"
    return [
        load_middlebury_dir(d, "mb2014", d.name, extra)
        for d in sorted(root.iterdir())
        if d.is_dir()
    ]


def eth3d_group(name: str) -> str:
    """``delivery_area_1l`` -> ``delivery_area``: all views of one location."""
    return re.sub(r"_\d+[ls]$", "", name)


def load_eth3d(data: Path) -> list[StereoPair]:
    """Load the ETH3D low-resolution two-view training pairs with ground truth."""
    root = data / "eth3d"
    pairs = []
    for d in sorted((root / "two_view_training").iterdir()):
        if not d.is_dir():
            continue
        g = root / "two_view_training_gt" / d.name
        calib = parse_calib((d / "calib.txt").read_text())
        disp = read_pfm(g / "disp0GT.pfm")
        mask_png = cv2.imread(str(g / "mask0nocc.png"), cv2.IMREAD_GRAYSCALE)
        gt, mask_all, mask_noc = _gt_and_masks(disp, mask_png)
        pairs.append(
            StereoPair(
                name=d.name,
                dataset="eth3d",
                group=eth3d_group(d.name),
                left=read_gray(d / "im0.png"),
                right=read_gray(d / "im1.png"),
                gt=gt,
                mask_all=mask_all,
                mask_noc=mask_noc,
                ndisp=ETH3D_NDISP,
                calib=calib,
            )
        )
    return pairs


def load_kitti2015(data: Path) -> list[StereoPair]:
    """KITTI 2015 training pairs (frame _10). ``disp_occ_0`` is "all", ``disp_noc_0`` "noc"."""
    root = data / "kitti2015" / "training"
    pairs = []
    for p in sorted((root / "image_2").glob("*_10.png")):
        d_all, v_all = read_kitti_disparity(root / "disp_occ_0" / p.name)
        d_noc, v_noc = read_kitti_disparity(root / "disp_noc_0" / p.name)
        pairs.append(
            StereoPair(
                name=p.stem,
                dataset="kitti2015",
                group=p.stem,
                left=read_gray(p),
                right=read_gray(root / "image_3" / p.name),
                gt=np.where(v_all, d_all, np.nan).astype(np.float32),
                mask_all=v_all,
                mask_noc=v_noc & v_all,
                ndisp=KITTI_NDISP,
            )
        )
    return pairs


def split_of(pair: StereoPair) -> str:
    """Name of the split (``train``, ``val`` or ``test``) a pair belongs to."""
    if pair.dataset == "middeval3" or pair.dataset == "kitti2015":
        return "test"
    if pair.dataset == "mb2014":
        return "val" if pair.group in MB2014_VAL else "train"
    for split, groups in ETH3D_GROUPS.items():
        if pair.group in groups:
            return split
    raise KeyError(pair.name)


def load_split(data: Path, split: str, extra: bool = False) -> list[StereoPair]:
    """Load the pairs of one split ("train", "val", "test", "trainval" or "kitti")."""
    if split == "kitti":
        return load_kitti2015(data)
    want = {"trainval": {"train", "val"}}.get(split, {split})
    pairs: list[StereoPair] = []
    if want & {"train", "val"}:
        pairs += load_mb2014q(data, extra)
    if "test" in want:
        pairs += load_middeval3(data)
    pairs += load_eth3d(data)
    return [p for p in pairs if split_of(p) in want]


def eth3d_disparity_report(data: Path) -> dict:
    """Largest ground-truth disparity per ETH3D pair, the range derived from train + val,
    and test coverage."""
    rows = []
    for p in load_eth3d(data):
        d_all, d_noc = p.gt[p.mask_all], p.gt[p.mask_noc]
        rows.append(
            {
                "pair": p.name,
                "split": split_of(p),
                "max_gt_disparity": float(np.max(d_all)),
                "n_pixels_all": int(d_all.size),
                "n_pixels_noc": int(d_noc.size),
                # disparities above the largest searched one (ETH3D_NDISP - 1) cannot be found
                "n_above_range_all": int((d_all > ETH3D_NDISP - 1).sum()),
                "n_above_range_noc": int((d_noc > ETH3D_NDISP - 1).sum()),
            }
        )
    fit = [r for r in rows if r["split"] in ("train", "val")]
    test = [r for r in rows if r["split"] == "test"]
    top = max(fit, key=lambda r: r["max_gt_disparity"])
    top_test = max(test, key=lambda r: r["max_gt_disparity"])
    n_all = sum(r["n_pixels_all"] for r in test)
    n_noc = sum(r["n_pixels_noc"] for r in test)
    above_all = sum(r["n_above_range_all"] for r in test)
    above_noc = sum(r["n_above_range_noc"] for r in test)
    return {
        "rule": (
            "range = smallest multiple of 16 above the largest train+val ground-truth disparity"
        ),
        "train_val_max_disparity": top["max_gt_disparity"],
        "train_val_max_pair": top["pair"],
        "derived_ndisp": disparity_search_range(top["max_gt_disparity"]),
        "used_ndisp": ETH3D_NDISP,
        "largest_searched_disparity": ETH3D_NDISP - 1,
        "test_max_disparity": top_test["max_gt_disparity"],
        "test_max_pair": top_test["pair"],
        "test_pixels_all": n_all,
        "test_pixels_noc": n_noc,
        "test_pixels_above_range_all": above_all,
        "test_pixels_above_range_noc": above_noc,
        "test_fraction_above_range_all": above_all / n_all,
        "test_fraction_above_range_noc": above_noc / n_noc,
        "pairs": rows,
    }


def middeval3_rectification_report(data: Path) -> dict:
    """Residual vertical disparity of every MiddEval3 pair, as listed in its calib file.

    ``dyavg`` and ``dymax`` are the average and the largest absolute vertical
    disparity in pixels at the evaluated (quarter) resolution; a calib file
    without them belongs to a perfectly rectified pair.
    """
    rows = []
    for p in load_middeval3(data):
        dyavg, dymax = float(p.calib.get("dyavg", 0.0)), float(p.calib.get("dymax", 0.0))
        rows.append(
            {
                "pair": p.name,
                "dyavg_px": dyavg,
                "dymax_px": dymax,
                "perfect": dyavg == 0.0 and dymax == 0.0,
            }
        )
    imperfect = [r for r in rows if not r["perfect"]]
    return {
        "source": (
            "dyavg / dymax in MiddEval3/trainingQ/<pair>/calib.txt (quarter-resolution pixels)"
        ),
        "n_pairs": len(rows),
        "perfect_pairs": [r["pair"] for r in rows if r["perfect"]],
        "imperfect_dyavg_min_px": min(r["dyavg_px"] for r in imperfect),
        "imperfect_dyavg_max_px": max(r["dyavg_px"] for r in imperfect),
        "dymax_max_px": max(r["dymax_px"] for r in imperfect),
        "dymax_max_pair": max(imperfect, key=lambda r: r["dymax_px"])["pair"],
        "pairs": rows,
    }


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(
        description=(
            "write the ETH3D disparity search range and the MiddEval3 rectification residuals"
        )
    )
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args(argv)
    rep = eth3d_disparity_report(args.data)
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "eth3d_disparity_range.json").write_text(json.dumps(rep, indent=2) + "\n")
    print({k: v for k, v in rep.items() if k != "pairs"})
    rect = middeval3_rectification_report(args.data)
    (args.results / "middeval3_rectification.json").write_text(json.dumps(rect, indent=2) + "\n")
    print({k: v for k, v in rect.items() if k != "pairs"})
    if rep["derived_ndisp"] != rep["used_ndisp"]:
        raise SystemExit(
            f"ETH3D_NDISP is {ETH3D_NDISP}, but train + val give {rep['derived_ndisp']}"
        )


if __name__ == "__main__":
    main()
