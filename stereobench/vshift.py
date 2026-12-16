"""Sensitivity of the methods to residual vertical disparity.

12 of the 15 Middlebury test pairs are imperfectly rectified, and all
parameters and networks were fitted on perfectly rectified scenes. To see
how much each method loses from a vertical offset alone, the right image of
the three perfectly rectified test pairs (ArtL, PlaytableP, Teddy) is shifted
vertically and every method is scored again with unchanged parameters.

Conditions (the left image and the ground truth are never touched):

* ``none``        the original pair
* ``blur_only``   right image filtered vertically with (1/4, 1/2, 1/4), no shift.
                  This blurs more than the half-pixel interpolation below, so it
                  bounds how much of the ``dy_0.5`` loss can come from blur
* ``dy_0.5``      right image moved down by half a row (mean of two rows)
* ``dy_1.0``      right image moved down by one row (no interpolation)
* ``dy_-1.0``     right image moved up by one row (no interpolation)

Output: ``results/vshift_sensitivity.csv`` (one row per pair, condition and
method) and ``results/vshift_summary.csv`` (means over the three pairs).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
from pathlib import Path

import numpy as np

from .datasets import StereoPair, load_middeval3
from .methods import build_methods
from .metrics import disparity_errors
from .runtime import set_threads

METHODS = ["sgbm", "census_sgm", "mccnn_sgm", "tinynet"]
CONDITIONS = ["none", "blur_only", "dy_0.5", "dy_1.0", "dy_-1.0"]
DY = {"none": 0.0, "blur_only": 0.0, "dy_0.5": 0.5, "dy_1.0": 1.0, "dy_-1.0": -1.0}


def shift_rows(img: np.ndarray, dy: float) -> np.ndarray:
    """Move the image content down by ``dy`` rows (up if negative), replicating the border row.

    A fractional shift is the linear blend of the two neighbouring integer shifts.
    """
    lo = int(np.floor(dy))
    frac = dy - lo
    rows = np.arange(img.shape[0])
    a = img[np.clip(rows - lo, 0, img.shape[0] - 1)]
    if frac == 0:
        return a.copy()
    b = img[np.clip(rows - lo - 1, 0, img.shape[0] - 1)]
    return ((1 - frac) * a + frac * b).astype(img.dtype)


def blur_rows(img: np.ndarray) -> np.ndarray:
    """Vertical (1/4, 1/2, 1/4) filter without a shift."""
    return (0.25 * shift_rows(img, -1) + 0.5 * img + 0.25 * shift_rows(img, 1)).astype(img.dtype)


def perturb(pair: StereoPair, condition: str) -> StereoPair:
    """The pair with its right image shifted vertically (or only blurred) for ``condition``."""
    if condition == "none":
        return pair
    right = (
        blur_rows(pair.right) if condition == "blur_only" else shift_rows(pair.right, DY[condition])
    )
    return dataclasses.replace(pair, right=right)


def is_perfect(pair: StereoPair) -> bool:
    """Calib files of perfectly rectified MiddEval3 pairs list no residual vertical disparity."""
    return float(pair.calib.get("dyavg", 0.0)) == 0.0 and float(pair.calib.get("dymax", 0.0)) == 0.0


def run(data: Path, results: Path, weights: Path, only: list[str] | None = None) -> list[dict]:
    """Score the methods on the perfectly rectified MiddEval3 pairs under each vertical shift."""
    set_threads()
    methods = build_methods(results, weights, only or METHODS)
    pairs = [p for p in load_middeval3(data) if is_perfect(p)]
    rows = []
    for pair in pairs:
        for cond in CONDITIONS:
            q = perturb(pair, cond)
            for m in methods:
                e = disparity_errors(m(q), pair.gt, pair.mask_noc)
                rows.append(
                    {
                        "pair": pair.name,
                        "condition": cond,
                        "dy_px": DY[cond],
                        "method": m.key,
                        "bad2_noc": e["bad2"],
                        "bad1_noc": e["bad1"],
                        "epe_noc": e["epe"],
                    }
                )
            print(
                f"{pair.name} {cond}: "
                + "  ".join(f"{r['method']}={r['bad2_noc']:.1f}" for r in rows[-len(methods) :]),
                flush=True,
            )
    return rows


def summarise(rows: list[dict]) -> list[dict]:
    """Mean over pairs per condition and method, and the change against ``none``."""
    out = []
    methods = list(dict.fromkeys(r["method"] for r in rows))
    base = {
        m: float(
            np.mean([r["bad2_noc"] for r in rows if r["method"] == m and r["condition"] == "none"])
        )
        for m in methods
    }
    for cond in dict.fromkeys(r["condition"] for r in rows):
        for m in methods:
            sel = [r for r in rows if r["method"] == m and r["condition"] == cond]
            mean = float(np.mean([r["bad2_noc"] for r in sel]))
            out.append(
                {
                    "condition": cond,
                    "dy_px": sel[0]["dy_px"],
                    "method": m,
                    "n_pairs": len(sel),
                    "mean_bad2_noc": mean,
                    "change_vs_none": mean - base[m],
                }
            )
    return out


LABELS = {
    "sgbm": "OpenCV SGBM",
    "census_sgm": "Census SGM (8 paths)",
    "mccnn_sgm": "MC-CNN + SGM",
    "tinynet": "TinyStereoNet (end-to-end)",
}


def read_summary(path: Path) -> list[dict]:
    """``results/vshift_summary.csv`` with the numeric columns as floats."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("dy_px", "mean_bad2_noc", "change_vs_none"):
            r[k] = float(r[k])
        r["n_pairs"] = int(r["n_pairs"])
    return rows


def markdown_table(summary: list[dict]) -> str:
    """docs/RESULTS.md table: bad-2.0 noc per condition, with the change against no shift."""
    conds = list(dict.fromkeys(r["condition"] for r in summary))
    by = {(r["method"], r["condition"]): r for r in summary}
    head = {
        "none": "no shift",
        "blur_only": "vertical blur only",
        "dy_0.5": "dy = +0.5 px",
        "dy_1.0": "dy = +1 px",
        "dy_-1.0": "dy = -1 px",
    }
    lines = [
        "| method | " + " | ".join(head.get(c, c) for c in conds) + " |",
        "|---|" + "---:|" * len(conds),
    ]
    for m in dict.fromkeys(r["method"] for r in summary):
        cells = []
        for c in conds:
            r = by[(m, c)]
            cell = f"{r['mean_bad2_noc']:.2f}"
            cells.append(cell if c == "none" else f"{cell} ({r['change_vs_none']:+.2f})")
        lines.append(f"| {LABELS.get(m, m)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _write(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--weights", type=Path, default=Path("weights"))
    args = ap.parse_args(argv)
    rows = run(args.data, args.results, args.weights)
    _write(rows, args.results / "vshift_sensitivity.csv")
    summary = summarise(rows)
    _write(summary, args.results / "vshift_summary.csv")
    print(markdown_table(read_summary(args.results / "vshift_summary.csv")))


if __name__ == "__main__":
    main()
