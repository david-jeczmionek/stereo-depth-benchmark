import zipfile

import cv2
import numpy as np
import pytest

from stereobench.datasets import KITTI_NDISP, load_kitti2015, split_of
from stereobench.io import (
    format_calib,
    parse_calib,
    read_kitti_disparity,
    read_pfm,
    write_kitti_disparity,
    write_pfm,
)
from stereobench.prepare import extract_kitti


def test_kitti_png_decode_known_values(tmp_path):
    """KITTI stores uint16(d * 256) with 0 = no ground truth."""
    raw = np.array([[0, 256, 3200], [65535, 1, 0]], np.uint16)
    path = tmp_path / "000000_10.png"
    assert cv2.imwrite(str(path), raw)
    disp, valid = read_kitti_disparity(path)
    assert valid.tolist() == [[False, True, True], [True, True, False]]
    assert disp[0, 1] == pytest.approx(1.0)
    assert disp[0, 2] == pytest.approx(12.5)
    assert disp[1, 0] == pytest.approx(65535 / 256)
    assert disp[1, 1] == pytest.approx(1 / 256)


def test_kitti_png_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    d = rng.uniform(0.5, 200, (5, 7)).astype(np.float32)
    valid = rng.uniform(size=d.shape) > 0.3
    write_kitti_disparity(tmp_path / "x.png", d, valid)
    back, v = read_kitti_disparity(tmp_path / "x.png")
    assert (v == valid).all()
    assert np.abs(back[valid] - d[valid]).max() <= 0.5 / 256 + 1e-6


def test_kitti_png_rejects_8bit(tmp_path):
    cv2.imwrite(str(tmp_path / "bad.png"), np.zeros((3, 3), np.uint8))
    with pytest.raises(ValueError):
        read_kitti_disparity(tmp_path / "bad.png")


def _write_kitti_fixture(zpath, n=3, h=24, w=40):
    """Minimal data_scene_flow.zip: same folder names and 16-bit PNG encoding as KITTI 2015."""
    rng = np.random.default_rng(1)
    with zipfile.ZipFile(zpath, "w") as z:
        for i in range(n):
            name = f"{i:06d}_10.png"
            img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
            z.writestr(f"training/image_2/{name}", cv2.imencode(".png", img)[1].tobytes())
            z.writestr(f"training/image_3/{name}", cv2.imencode(".png", img)[1].tobytes())
            occ = np.zeros((h, w), np.uint16)
            occ[:, 5:] = np.uint16(round(7.25 * 256))
            noc = occ.copy()
            noc[:, 5:9] = 0  # occluded strip has GT only in disp_occ
            z.writestr(f"training/disp_occ_0/{name}", cv2.imencode(".png", occ)[1].tobytes())
            z.writestr(f"training/disp_noc_0/{name}", cv2.imencode(".png", noc)[1].tobytes())
            # files the loader must ignore
            z.writestr(f"training/image_2/{i:06d}_11.png", cv2.imencode(".png", img)[1].tobytes())
        z.writestr("testing/image_2/000000_10.png", b"")


def test_kitti_extract_and_load(tmp_path):
    root = tmp_path / "kitti2015"
    root.mkdir()
    _write_kitti_fixture(root / "data_scene_flow.zip")
    assert extract_kitti(tmp_path)
    assert not (root / "testing").exists()
    pairs = load_kitti2015(tmp_path)
    assert [p.name for p in pairs] == ["000000_10", "000001_10", "000002_10"]
    p = pairs[0]
    assert p.left.shape == (24, 40) and p.left.dtype == np.float32
    assert p.ndisp == KITTI_NDISP
    assert p.mask_all[:, 5:].all() and not p.mask_all[:, :5].any()
    assert not p.mask_noc[:, 5:9].any() and p.mask_noc[:, 9:].all()
    assert np.nanmax(p.gt) == pytest.approx(7.25)
    assert np.isnan(p.gt[:, :5]).all()
    assert split_of(p) == "test"


def test_kitti_interrupted_extraction_is_repaired(tmp_path):
    """Missing and truncated files are extracted again on the next run."""
    root = tmp_path / "kitti2015"
    root.mkdir()
    _write_kitti_fixture(root / "data_scene_flow.zip")
    assert extract_kitti(tmp_path)
    (root / "training" / "image_3" / "000001_10.png").unlink()
    (root / "training" / "disp_noc_0" / "000002_10.png").write_bytes(b"cut")
    import shutil

    shutil.rmtree(root / "training" / "image_2")
    assert extract_kitti(tmp_path)
    assert len(load_kitti2015(tmp_path)) == 3
    assert sum(1 for _ in (root / "training").rglob("*.png")) == 12


def test_kitti_extract_missing_archive(tmp_path):
    assert extract_kitti(tmp_path) is False


def test_pfm_roundtrip_with_inf(tmp_path):
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    a[1, 2] = np.inf
    write_pfm(tmp_path / "a.pfm", a)
    b = read_pfm(tmp_path / "a.pfm")
    assert b.shape == (3, 4)
    assert np.array_equal(a, b)  # orientation preserved (PFM is stored bottom-up)


def test_pfm_big_endian(tmp_path):
    a = np.array([[1.5, 2.5], [3.5, 4.5]], np.float32)
    data = b"Pf\n2 2\n1.0\n" + np.flipud(a).astype(">f4").tobytes()
    (tmp_path / "be.pfm").write_bytes(data)
    assert np.array_equal(read_pfm(tmp_path / "be.pfm"), a)


def test_calib_parse_and_format():
    text = "cam0=[1038.018 0 322.037; 0 1038.018 243.393; 0 0 1]\ndoffs=53.271\nbaseline=176.252\nwidth=718\nndisp=73\n"
    c = parse_calib(text)
    assert c["cam0"].shape == (3, 3) and c["cam0"][0, 0] == pytest.approx(1038.018)
    assert c["doffs"] == pytest.approx(53.271) and c["ndisp"] == 73
    c2 = parse_calib(format_calib(c))
    assert np.allclose(c2["cam0"], c["cam0"]) and c2["ndisp"] == 73


def test_kitti_split_runs_through_evaluate(tmp_path):
    """`make kitti` path (evaluate, stats, figures) on a synthetic KITTI-format fixture with a
    known 7 px shift."""
    import json

    from stereobench.evaluate import evaluate

    from .test_evaluate import write_params
    from .test_sgm import textured

    root = tmp_path / "kitti2015"
    root.mkdir()
    d, h, w = 7, 48, 120
    with zipfile.ZipFile(root / "data_scene_flow.zip", "w") as z:
        for i in range(2):
            base = np.clip(textured(h, w + d, seed=i), 0, 255).astype(np.uint8)
            left, right = base[:, :w], base[:, d : d + w]
            name = f"{i:06d}_10.png"
            z.writestr(f"training/image_2/{name}", cv2.imencode(".png", left)[1].tobytes())
            z.writestr(f"training/image_3/{name}", cv2.imencode(".png", right)[1].tobytes())
            gt = np.full((h, w), d * 256, np.uint16)
            gt[:, :12] = 0  # no GT where the match leaves the image
            for folder in ("disp_occ_0", "disp_noc_0"):
                z.writestr(f"training/{folder}/{name}", cv2.imencode(".png", gt)[1].tobytes())
    assert extract_kitti(tmp_path)
    res = tmp_path / "results"
    write_params(res)
    evaluate(tmp_path, "kitti", res, tmp_path / "no_weights", None, ["sgbm", "census_sgm"])
    s = json.loads((res / "kitti_summary.json").read_text())
    r = s["results"]["kitti2015"]["census_sgm"]["noc"]
    assert r["n_images"] == 2 and r["d1"] < 5.0 and r["pooled_d1"] < 5.0
    assert (res / "kitti_per_image.csv").exists() and (
        res / "kitti_error_vs_disparity.csv"
    ).exists()
    # the remaining `make kitti` steps: paired statistics and the KITTI figures
    from stereobench import figures, stats

    with pytest.warns(UserWarning, match="no rows for"):  # only two methods were run
        stats.main(["--results", str(res), "--split", "kitti"])
    assert (res / "kitti_paired.csv").exists()
    figures.metric_bars(res, "kitti", tmp_path / "metrics_kitti.png")
    figures.error_vs_disparity(res, "kitti", tmp_path / "error_vs_disparity_kitti.png")
    assert (tmp_path / "metrics_kitti.png").stat().st_size > 0
