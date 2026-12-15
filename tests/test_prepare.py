import cv2
import numpy as np
import pytest

from stereobench.datasets import ETH3D_GROUPS, MB2014_VAL, disparity_search_range, eth3d_group
from stereobench.datasets import _middeval3_group as mb_group
from stereobench.download import MB2014_EXTRA_SCENES
from stereobench.io import parse_calib, write_pfm
from stereobench.prepare import downsample_disparity, downsample_scene, nonocc_full

# The 15 MiddEval3 training pairs (all used as test pairs here). Ten of their
# twelve scenes are also Middlebury 2014 scenes.
MIDDEVAL3_TRAINING = [
    "Adirondack",
    "ArtL",
    "Jadeplant",
    "Motorcycle",
    "MotorcycleE",
    "Piano",
    "PianoL",
    "Pipes",
    "Playroom",
    "Playtable",
    "PlaytableP",
    "Recycle",
    "Shelves",
    "Teddy",
    "Vintage",
]


def test_downsample_disparity_median_and_holes():
    d = np.full((4, 8), 40.0, np.float32)
    d[:, 4:] = np.inf
    d[0, 4:6] = 80.0  # 2 of 16 valid -> block stays a hole
    d[0, 0] = 1000.0  # one outlier in the first block -> median ignores it
    q = downsample_disparity(d, 4)
    assert q.shape == (1, 2)
    assert q[0, 0] == pytest.approx(10.0)  # 40 / 4
    assert np.isinf(q[0, 1])


def test_nonocc_full_flags_occluded_background():
    # left: background d=2, foreground d=5 at x in [6, 10); right GT consistent
    W = 16
    d0 = np.full((1, W), 2.0, np.float32)
    d0[0, 6:10] = 5.0
    d1 = np.full((1, W), 2.0, np.float32)
    d1[0, 1:5] = 5.0  # foreground seen at x - 5 in the right view
    vis = nonocc_full(d0, d1)
    # background left pixels with x - 2 in [1, 5) are covered by foreground in the right view
    assert not vis[0, 3:6].any()
    assert vis[0, 6:10].all()
    assert not vis[0, :2].any()  # x - d < 0
    assert vis[0, 10:].all()


def test_downsample_scene_scales_calibration_and_masks(tmp_path):
    """A full-resolution 8 x 32 scene: background at 8 px, a foreground strip (x in [16, 24)) at 16 px."""
    d0 = np.full((8, 32), 8.0, np.float32)
    d0[:, 16:24] = 16.0
    d1 = np.full((8, 32), 8.0, np.float32)  # right view: the strip is seen at x - 16, i.e. [0, 8)
    d1[:, 0:8] = 16.0
    write_pfm(tmp_path / "d0.pfm", d0)
    write_pfm(tmp_path / "d1.pfm", d1)
    img = cv2.imencode(".png", np.full((8, 32, 3), 100, np.uint8))[1].tobytes()
    calib = (
        "cam0=[1000 0 16; 0 1000 4; 0 0 1]\ncam1=[1000 0 36; 0 1000 4; 0 0 1]\n"
        "doffs=20\nbaseline=100\nwidth=32\nheight=8\nndisp=100\nvmin=8\nvmax=16\n"
    )
    files = {
        "calib.txt": calib.encode(),
        "disp0.pfm": (tmp_path / "d0.pfm").read_bytes(),
        "disp1.pfm": (tmp_path / "d1.pfm").read_bytes(),
        "im0.png": img,
        "im1.png": img,
    }
    out = downsample_scene(files, 4)
    c = parse_calib(out["calib.txt"])
    assert c["ndisp"] == 25 and c["doffs"] == pytest.approx(5.0)
    assert (
        c["width"] == 8
        and c["height"] == 2
        and c["vmin"] == pytest.approx(2.0)
        and c["vmax"] == pytest.approx(4.0)
    )
    assert c["cam0"][0, 0] == pytest.approx(250.0) and c["cam0"][0, 2] == pytest.approx(4.0)
    assert c["cam1"][0, 2] == pytest.approx(9.0) and c["cam0"][2, 2] == 1
    assert out["im0.png"].shape == (2, 8, 3)
    assert out["disp0GT.pfm"].tolist() == [[2, 2, 2, 2, 4, 4, 2, 2]] * 2
    # x < 8: match outside the right image; x in [8, 16): hidden behind the strip in the right view
    assert out["mask0nocc.png"].tolist() == [[128, 128, 128, 128, 255, 255, 255, 255]] * 2


def test_scene_groups_keep_variants_together():
    assert mb_group("MotorcycleE") == "Motorcycle"
    assert mb_group("PianoL") == "Piano"
    assert mb_group("PlaytableP") == "Playtable"
    assert mb_group("Jadeplant") == "Jadeplant"
    assert eth3d_group("delivery_area_1l") == eth3d_group("delivery_area_3s") == "delivery_area"
    groups = [g for gs in ETH3D_GROUPS.values() for g in gs]
    assert len(groups) == len(set(groups))  # no ETH3D location in two splits


def test_no_middeval3_scene_in_training_or_validation():
    """No 2014 scene used for training/validation is a MiddEval3 scene under any variant name."""
    test_scenes = {mb_group(n) for n in MIDDEVAL3_TRAINING}
    assert len(test_scenes) == 12
    assert not test_scenes & {mb_group(s) for s in MB2014_EXTRA_SCENES}
    assert set(MB2014_VAL) < set(MB2014_EXTRA_SCENES)


def test_disparity_search_range_covers_the_maximum_in_steps_of_16():
    assert disparity_search_range(61.3) == 64  # searched disparities 0..63
    assert disparity_search_range(63.0) == 64
    assert disparity_search_range(63.9) == 64
    assert disparity_search_range(64.0) == 80  # 64 itself would be outside 0..63
    assert disparity_search_range(0.5) == 16


def test_downsample_keeps_blocks_that_are_exactly_half_valid():
    d = np.full((4, 8), 40.0, np.float32)
    d[:2, 4:] = np.inf  # second block: 8 of 16 valid
    d[:3, :4] = np.inf  # first block: 4 of 16 valid
    q = downsample_disparity(d, 4)
    assert np.isinf(q[0, 0]) and q[0, 1] == pytest.approx(10.0)


def test_nonocc_threshold_is_inclusive():
    """A left-right ground-truth difference of exactly 1 px still counts as visible in both views."""
    d0 = np.full((1, 12), 2.0, np.float32)
    d1 = np.full((1, 12), 2.0, np.float32)
    d1[0, 4] = 3.0  # seen from x = 6: difference exactly 1.0
    d1[0, 5] = 3.5  # seen from x = 7: difference 1.5
    vis = nonocc_full(d0, d1)
    assert vis[0, 6] and not vis[0, 7]
