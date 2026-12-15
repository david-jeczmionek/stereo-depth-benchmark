"""Loaders and split on tiny synthetic scenes (no downloaded data needed)."""

import cv2
import numpy as np
import pytest

from stereobench.datasets import (
    ETH3D_NDISP,
    StereoPair,
    _gt_and_masks,
    eth3d_group,
    load_eth3d,
    load_middlebury_dir,
    split_of,
)
from stereobench.io import write_pfm

# MiddEval3 coding of mask0nocc.png: 255 non-occluded, 128 occluded, 0 no ground truth
MASK = np.array([[255, 255, 128, 0], [255, 128, 0, 255], [0, 255, 255, 128]], np.uint8)
DISP = np.array(
    [[5.0, 6.0, 7.0, 8.0], [5.5, 6.5, np.inf, np.inf], [np.inf, 4.0, 3.0, 2.0]], np.float32
)


def _check_masks(gt, mask_all, mask_noc):
    fin = np.isfinite(DISP)
    assert (mask_all == (fin & (MASK > 0))).all()
    assert (mask_noc == (fin & (MASK == 255))).all()
    assert mask_noc.sum() < mask_all.sum()  # occluded pixels are in "all" only
    assert np.isnan(gt[~mask_all]).all()
    assert np.array_equal(gt[mask_all], DISP[mask_all])


def test_gt_and_masks_decoding():
    _check_masks(*_gt_and_masks(DISP, MASK))


def _write_scene(img_dir, gt_dir, calib: str):
    img_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    (img_dir / "calib.txt").write_text(calib)
    img = np.arange(12, dtype=np.uint8).reshape(3, 4) * 20
    cv2.imwrite(str(img_dir / "im0.png"), img)
    cv2.imwrite(str(img_dir / "im1.png"), img)
    write_pfm(gt_dir / "disp0GT.pfm", DISP)
    cv2.imwrite(str(gt_dir / "mask0nocc.png"), MASK)


def test_middlebury_loader_mask_coding(tmp_path):
    scene = tmp_path / "Couch"
    _write_scene(
        scene,
        scene,
        "cam0=[100 0 2; 0 100 1.5; 0 0 1]\ndoffs=0\nbaseline=100\nwidth=4\nheight=3\nndisp=16\n",
    )
    p = load_middlebury_dir(scene, "mb2014", "Couch")
    assert p.ndisp == 16 and p.left.shape == (3, 4)
    _check_masks(p.gt, p.mask_all, p.mask_noc)


def test_eth3d_loader_mask_coding(tmp_path):
    root = tmp_path / "eth3d"
    name = "forest_1s"
    _write_scene(
        root / "two_view_training" / name,
        root / "two_view_training_gt" / name,
        "cam0=[100 0 2; 0 100 1.5; 0 0 1]\ndoffs=0\nbaseline=0.06\nwidth=4\nheight=3\nndisp=4\n",
    )
    (p,) = load_eth3d(tmp_path)
    assert p.name == name and p.group == "forest" and p.ndisp == ETH3D_NDISP
    _check_masks(p.gt, p.mask_all, p.mask_noc)


def _stub(name: str, dataset: str, group: str) -> StereoPair:
    z = np.zeros((2, 2), np.float32)
    return StereoPair(name, dataset, group, z, z, z, z > 0, z > 0, 16)


@pytest.mark.parametrize(
    "name,dataset,group,split",
    [
        ("Couch", "mb2014", "Couch", "val"),
        ("Backpack", "mb2014", "Backpack", "train"),
        ("PianoL", "middeval3", "Piano", "test"),
        ("forest_1s", "eth3d", eth3d_group("forest_1s"), "val"),
        ("playground_1l", "eth3d", eth3d_group("playground_1l"), "train"),
        ("electro_1l", "eth3d", eth3d_group("electro_1l"), "test"),
        ("000000_10", "kitti2015", "000000_10", "test"),
    ],
)
def test_split_of_every_dataset(name, dataset, group, split):
    assert split_of(_stub(name, dataset, group)) == split


def test_split_of_unknown_eth3d_location_raises():
    with pytest.raises(KeyError):
        split_of(_stub("courtyard_1l", "eth3d", "courtyard"))


def test_rectification_report_reads_the_calib_residuals(tmp_path):
    from stereobench.datasets import middeval3_rectification_report

    root = tmp_path / "middeval3" / "MiddEval3" / "trainingQ"
    base = "cam0=[100 0 2; 0 100 1.5; 0 0 1]\ndoffs=0\nbaseline=100\nwidth=4\nheight=3\nndisp=16\n"
    _write_scene(root / "Teddy", root / "Teddy", base)  # no dyavg / dymax: perfectly rectified
    _write_scene(root / "Pipes", root / "Pipes", base + "dyavg=0.324\ndymax=1.298\n")
    _write_scene(root / "Piano", root / "Piano", base + "dyavg=0.1\ndymax=0.5\n")
    rep = middeval3_rectification_report(tmp_path)
    assert rep["perfect_pairs"] == ["Teddy"] and rep["n_pairs"] == 3
    assert rep["imperfect_dyavg_min_px"] == pytest.approx(0.1) and rep[
        "imperfect_dyavg_max_px"
    ] == pytest.approx(0.324)
    assert rep["dymax_max_px"] == pytest.approx(1.298) and rep["dymax_max_pair"] == "Pipes"
