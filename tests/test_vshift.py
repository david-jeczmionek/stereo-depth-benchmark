import numpy as np
import pytest

from stereobench.datasets import StereoPair
from stereobench.vshift import (
    CONDITIONS,
    _write,
    blur_rows,
    is_perfect,
    markdown_table,
    perturb,
    read_summary,
    shift_rows,
    summarise,
)


def _img():
    return np.arange(5, dtype=np.float32)[:, None].repeat(3, 1) * 10  # rows 0, 10, 20, 30, 40


def test_shift_rows_moves_content_down_and_replicates_the_border():
    img = _img()
    assert shift_rows(img, 1)[:, 0].tolist() == [0, 0, 10, 20, 30]
    assert shift_rows(img, -1)[:, 0].tolist() == [10, 20, 30, 40, 40]
    assert shift_rows(img, 0.5)[:, 0].tolist() == [0, 5, 15, 25, 35]
    assert shift_rows(img, 0)[:, 0].tolist() == img[:, 0].tolist()


def test_blur_rows_does_not_shift():
    img = _img()
    assert (
        blur_rows(img)[1:-1, 0].tolist() == img[1:-1, 0].tolist()
    )  # a linear ramp is unchanged by a symmetric filter
    spike = np.zeros((5, 1), np.float32)
    spike[2] = 4.0
    assert blur_rows(spike)[:, 0].tolist() == [0, 1, 2, 1, 0]


def test_perturb_changes_only_the_right_image():
    img = _img()
    mask = np.ones(img.shape, bool)
    pair = StereoPair(
        "p", "middeval3", "p", img, img.copy(), img, mask, mask, 16, calib={"ndisp": 16}
    )
    assert perturb(pair, "none") is pair
    for cond in CONDITIONS[1:]:
        q = perturb(pair, cond)
        assert q.left is pair.left and q.gt is pair.gt and q.right is not pair.right
    assert perturb(pair, "dy_1.0").right[:, 0].tolist() == [0, 0, 10, 20, 30]
    assert is_perfect(pair)
    assert not is_perfect(
        StereoPair(
            "q", "middeval3", "q", img, img, img, mask, mask, 16, calib={"dyavg": 0.1, "dymax": 0.4}
        )
    )


def test_summarise_gives_means_and_change_against_the_original():
    rows = []
    for pair, base in (("a", 10.0), ("b", 20.0)):
        rows.append(
            {"pair": pair, "condition": "none", "dy_px": 0.0, "method": "m", "bad2_noc": base}
        )
        rows.append(
            {"pair": pair, "condition": "dy_1.0", "dy_px": 1.0, "method": "m", "bad2_noc": base + 6}
        )
    s = {r["condition"]: r for r in summarise(rows)}
    assert s["none"]["mean_bad2_noc"] == pytest.approx(15.0) and s["none"]["change_vs_none"] == 0
    assert s["dy_1.0"]["change_vs_none"] == pytest.approx(6.0) and s["dy_1.0"]["n_pairs"] == 2


def test_markdown_table_from_the_written_summary(tmp_path):
    rows = [
        {"pair": p, "condition": c, "dy_px": dy, "method": "census_sgm", "bad2_noc": b + extra}
        for p, b in (("a", 10.0), ("b", 20.0))
        for c, dy, extra in (("none", 0.0, 0.0), ("dy_0.5", 0.5, 2.5))
    ]
    _write(summarise(rows), tmp_path / "s.csv")
    summary = read_summary(tmp_path / "s.csv")
    assert summary[1]["change_vs_none"] == 2.5 and summary[1]["n_pairs"] == 2
    assert markdown_table(summary).splitlines() == [
        "| method | no shift | dy = +0.5 px |",
        "|---|---:|---:|",
        "| Census SGM (8 paths) | 15.00 | 17.50 (+2.50) |",
    ]
