"""Hyper-parameter search on training scenes only (never on the test split).

* ``sgbm``:  random search over OpenCV StereoSGBM settings, then coordinate
  descent from the best one (one parameter at a time), scored on train+val.
* ``sgm``:   coarse grid over P1 / P2 / edge-aware P2 for the census SGM
  (8 paths), then the same coordinate descent, train+val.
* ``sgm4``:  the same search for the 4-path census SGM.
* ``mccnn``: the same for SGM on the learned cost, val only (the network was
  fitted on the train scenes, so its cost is optimistic there).

Coordinate descent runs at most ``MAX_ROUNDS`` rounds and stops early when a
round brings nothing. Its ranges extend past the optima of the first search,
which sat on the range edges. ``preFilterCap`` stops at 127: OpenCV's SGBM
clips intensities to 0..2 * preFilterCap and stores them as 8-bit values
(``uchar``), so larger caps overflow; OpenCV does not reject them.

The objective is the mean over pairs of bad-2.0 on non-occluded pixels
(every pair weighted equally). All evaluated configurations are written to
``results/search_<name>.csv`` and the winner to ``results/params/<name>.json``.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .datasets import StereoPair, load_split
from .metrics import disparity_errors
from .runtime import set_threads
from .sgbm import SGBMParams, opencv_sgbm
from .sgm import SGMParams, census_sgm, sgm_from_cost


def sgbm_configs(n: int, seed: int = 0) -> list[SGBMParams]:
    """``n`` random OpenCV SGBM parameter sets (seeded) from the search space."""
    space = {
        "block_size": [3, 5, 7, 9],
        "pen": [(2, 16), (4, 32), (8, 32), (8, 64), (8, 96), (16, 128)],
        "uniqueness": [0, 5, 10, 15],
        "speckle_window": [0, 50, 100, 200],
        "pre_filter_cap": [15, 31, 63],
        "disp12_max_diff": [-1, 1, 2],
        "mode": ["sgbm", "hh", "3way"],
    }
    rng = random.Random(seed)
    seen = set()
    out = [SGBMParams()]  # common default (P1 = 8 bs^2, P2 = 32 bs^2, block 5, HH mode)
    seen.add(tuple(out[0].to_dict().items()))
    while len(out) < n:
        pen = rng.choice(space["pen"])
        p = SGBMParams(
            block_size=rng.choice(space["block_size"]),
            p1_mult=pen[0],
            p2_mult=pen[1],
            uniqueness=rng.choice(space["uniqueness"]),
            speckle_window=rng.choice(space["speckle_window"]),
            pre_filter_cap=rng.choice(space["pre_filter_cap"]),
            disp12_max_diff=rng.choice(space["disp12_max_diff"]),
            mode=rng.choice(space["mode"]),
        )
        key = tuple(p.to_dict().items())
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


MAX_ROUNDS = 6

# Values tried by the coordinate-descent stage (a superset of the random space).
SGBM_REFINE_SPACE = {
    "block_size": [1, 3, 5, 7, 9, 11],
    "p1_mult": [2, 4, 6, 8, 12, 16],
    "p2_mult": [16, 24, 32, 48, 64, 96, 128],
    "uniqueness": [0, 5, 10, 15, 20, 25, 30],
    "speckle_window": [0, 50, 100, 200, 300, 400, 600, 800, 1200],
    "speckle_range": [0, 1, 2, 4],
    "pre_filter_cap": [15, 31, 63, 95, 127],
    "disp12_max_diff": [-1, 1, 2, 4, 8, 16, 32],
    "mode": ["sgbm", "hh", "3way"],
}


class Search:
    """Scores configurations (cached) and keeps every evaluated row for the CSV."""

    def __init__(
        self, pairs: list[StereoPair], run: Callable[[StereoPair, object], np.ndarray], cls
    ):
        self.pairs, self.run, self.cls = pairs, run, cls
        self.cache: dict[tuple, dict] = {}
        self.rows: list[dict] = []
        self.t0 = time.time()

    def score(self, cfg, stage: str) -> float:
        key = tuple(cfg.to_dict().items())
        if key not in self.cache:
            vals: dict[str, list[float]] = defaultdict(list)
            for p in self.pairs:
                m = disparity_errors(self.run(p, cfg), p.gt, p.mask_noc)
                vals["bad2"].append(m["bad2"])
                vals["epe"].append(m["epe"])
                vals[f"bad2_{p.dataset}"].append(m["bad2"])
            row = {"stage": stage, "config": len(self.rows), **cfg.to_dict()}
            row["mean_bad2_noc"] = float(np.mean(vals["bad2"]))
            row["mean_epe_noc"] = float(np.mean(vals["epe"]))
            for k, v in sorted(vals.items()):
                if k.startswith("bad2_"):
                    row[f"mean_{k}_noc"] = float(np.mean(v))
            self.cache[key] = row
            self.rows.append(row)
        return self.cache[key]["mean_bad2_noc"]

    def best(self):
        r = min(self.rows, key=lambda r: r["mean_bad2_noc"])
        return self.cls(**{k: r[k] for k in self.cls().to_dict()}), r["mean_bad2_noc"]

    def stage(self, configs: list, name: str) -> None:
        for i, cfg in enumerate(configs):
            self.score(cfg, name)
            if (i + 1) % 8 == 0 or i + 1 == len(configs):
                print(
                    f"{name} {i + 1}/{len(configs)}: best {self.best()[1]:.3f} % "
                    f"({time.time() - self.t0:.0f}s)",
                    flush=True,
                )

    def coordinate_descent(
        self, space: dict, valid: Callable[[object], bool], max_rounds: int = MAX_ROUNDS
    ) -> None:
        """Change one parameter at a time from the current best, for at most ``max_rounds`` rounds.

        Stops early when a full round finds nothing better.
        """
        cur, cur_score = self.best()
        for rnd in range(max_rounds):
            improved = False
            for name, values in space.items():
                for v in values:
                    cand = self.cls(**{**cur.to_dict(), name: v})
                    if not valid(cand):
                        continue
                    sc = self.score(cand, f"refine{rnd + 1}")
                    if sc < cur_score - 1e-9:
                        cur, cur_score, improved = cand, sc, True
            print(
                f"refine round {rnd + 1}: {cur_score:.3f} % "
                f"({len(self.rows)} configs, {time.time() - self.t0:.0f}s)",
                flush=True,
            )
            if not improved:
                break

    def write(self, out_csv: Path) -> None:
        rows = sorted(self.rows, key=lambda r: r["mean_bad2_noc"])
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def sgm_grid(scale: float = 1.0, paths: int = 8) -> list[SGMParams]:
    """Coarse start grid; ``scale`` maps census units (Hamming bits) to another cost's range."""
    return [
        SGMParams(P1=P1 * scale, P2=P2 * scale, q=q, paths=paths)
        for P1, P2, q in itertools.product([4, 8, 16], [64, 128, 256], [1, 4])
    ]


def sgm_refine_space(scale: float = 1.0) -> dict:
    """Neighbouring values tried per parameter in the coordinate-wise SGM refinement."""
    return {
        "P1": [
            v * scale for v in (4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96)
        ],
        "P2": [v * scale for v in (48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512)],
        "q": [1, 2, 3, 4, 6, 8, 12],
        "tau": [2, 3, 5, 10, 15, 20, 30, 40],
    }


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("which", choices=["sgbm", "sgm", "sgm4", "mccnn"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--weights", type=Path, default=Path("weights/mccnn.pt"))
    ap.add_argument("--n-sgbm", type=int, default=64)
    args = ap.parse_args(argv)
    set_threads()

    if args.which == "sgbm":
        pairs = load_split(args.data, "trainval")
        search = Search(pairs, lambda p, c: opencv_sgbm(p.left, p.right, p.ndisp, c)[0], SGBMParams)
        search.stage(sgbm_configs(args.n_sgbm), "random")
        search.coordinate_descent(SGBM_REFINE_SPACE, lambda c: c.p1_mult < c.p2_mult)
    elif args.which in ("sgm", "sgm4"):
        pairs = load_split(args.data, "trainval")
        # The census cost is cheap (~5 % of SGM time), so it is recomputed per configuration.
        search = Search(pairs, lambda p, c: census_sgm(p.left, p.right, p.ndisp, c).disp, SGMParams)
        search.stage(sgm_grid(paths=8 if args.which == "sgm" else 4), "grid")
        search.coordinate_descent(sgm_refine_space(), lambda c: c.P1 < c.P2)
    else:
        from .mccnn import load_model, mccnn_cost

        model, device = load_model(args.weights)
        pairs = load_split(args.data, "val")
        # Padded on the left by ndisp, as in the evaluation (mccnn_sgm).
        costs = {
            p.name: mccnn_cost(model, p.left, p.right, p.ndisp, device, pad=p.ndisp) for p in pairs
        }
        # Learned cost is 1 - cosine similarity in [0, 2]: a correct-vs-wrong gap of
        # ~1 instead of ~25 census bits, hence the 1/25 scale on the same grid.
        scale = 1 / 25
        search = Search(
            pairs, lambda p, c: sgm_from_cost(costs[p.name], p.left, c, pad=p.ndisp).disp, SGMParams
        )
        search.stage(sgm_grid(scale), "grid")
        search.coordinate_descent(sgm_refine_space(scale), lambda c: c.P1 < c.P2)

    name = {"sgbm": "sgbm", "sgm": "sgm", "sgm4": "sgm4", "mccnn": "mccnn_sgm"}[args.which]
    search.write(args.results / f"search_{name}.csv")
    best, score = search.best()
    out = args.results / "params" / f"{args.which}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "params": best.to_dict(),
                "objective_mean_bad2_noc": score,
                "pairs": [p.name for p in pairs],
                "n_configs": len(search.rows),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"best {args.which}: {best.to_dict()} -> mean bad-2.0 (noc) {score:.2f} %")


if __name__ == "__main__":
    main()
