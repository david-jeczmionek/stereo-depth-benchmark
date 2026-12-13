"""Run every method on a split and write the raw results under ``results/``.

Outputs (``<split>`` is ``test``, ``kitti``, ``train`` or ``val``):

* ``<split>_per_image.csv``          one row per pair x method x region
* ``<split>_summary.json``           image-averaged metrics, pixel-pooled D1, runtime
* ``<split>_error_vs_disparity.csv`` bad-2.0 and mean error per ground-truth disparity bin
* predictions (float16 ``.npz``) in ``--cache`` for the figures, outside the repo

Runtime is wall-clock per pair (cost + aggregation + post-processing, image
already in memory) divided by the image size in megapixels; warm-up runs on
a small crop exclude JIT compilation.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .datasets import StereoPair, load_split
from .methods import Method, build_methods
from .metrics import METRICS, disparity_errors, error_by_disparity, outlier_counts
from .runtime import n_threads, set_threads, sync_device

BIN_EDGES = {
    "middeval3": np.arange(0, 201, 10.0),
    "mb2014": np.arange(0, 201, 10.0),
    "eth3d": np.arange(0, 65, 4.0),
    "kitti2015": np.arange(0, 201, 10.0),
}


def warm_up(methods: list[Method], pair: StereoPair) -> None:
    import dataclasses

    h, w = min(64, pair.shape[0]), min(128, pair.shape[1])
    small = dataclasses.replace(
        pair,
        left=pair.left[:h, :w].copy(),
        right=pair.right[:h, :w].copy(),
        gt=pair.gt[:h, :w],
        mask_all=pair.mask_all[:h, :w],
        mask_noc=pair.mask_noc[:h, :w],
        ndisp=min(pair.ndisp, 32),
    )
    for m in methods:
        m(small)


def evaluate(data: Path, split: str, results: Path, weights: Path, cache: Path | None, only: list[str] | None) -> dict:
    set_threads()
    pairs = load_split(data, split)
    methods = build_methods(results, weights, only)
    print(f"{split}: {len(pairs)} pairs, methods: {[m.key for m in methods]}", flush=True)
    warm_up(methods, pairs[0])

    rows = []
    pooled: dict = defaultdict(lambda: defaultdict(float))
    bins: dict = {}
    for i, pair in enumerate(pairs):
        preds = {}
        mpix = pair.shape[0] * pair.shape[1] / 1e6
        for m in methods:
            sync_device(m.device)
            t0 = time.perf_counter()
            disp = m(pair)
            sync_device(m.device)
            sec = time.perf_counter() - t0
            preds[m.key] = disp
            for region, mask in (("noc", pair.mask_noc), ("all", pair.mask_all)):
                e = disparity_errors(disp, pair.gt, mask)
                rows.append(
                    {
                        "dataset": pair.dataset,
                        "pair": pair.name,
                        "method": m.key,
                        "region": region,
                        **{k: e[k] for k in METRICS},
                        "n_pixels": e["n"],
                        "seconds": sec,
                        "mpix": mpix,
                        "ndisp": pair.ndisp,
                    }
                )
                c = outlier_counts(disp, pair.gt, mask)
                acc = pooled[(pair.dataset, m.key, region)]
                for k, v in c.items():
                    acc[k] += v
            edges = BIN_EDGES[pair.dataset]
            n, bad, abs_sum = error_by_disparity(disp, pair.gt, pair.mask_noc, edges)
            key = (pair.dataset, m.key)
            if key not in bins:
                bins[key] = [np.zeros(len(edges) - 1) for _ in range(3)]
            for acc_arr, v in zip(bins[key], (n, bad, abs_sum)):
                acc_arr += v
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache / f"{split}_{pair.name}.npz", **{k: v.astype(np.float16) for k, v in preds.items()})
        line = "  ".join(f"{k}={r['bad2']:.1f}" for k, r in ((r["method"], r) for r in rows[-2 * len(methods) :: 2]))
        print(f"[{i + 1}/{len(pairs)}] {pair.dataset}/{pair.name} bad-2 noc: {line}", flush=True)

    results.mkdir(parents=True, exist_ok=True)
    with open(results / f"{split}_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(results / f"{split}_error_vs_disparity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "bin_lo", "bin_hi", "n_pixels", "bad2_rate", "mean_abs_err"])
        for (ds, mk), (n, bad, abs_sum) in sorted(bins.items()):
            edges = BIN_EDGES[ds]
            for b in range(len(n)):
                if n[b] == 0:
                    continue
                w.writerow([ds, mk, edges[b], edges[b + 1], int(n[b]), f"{100 * bad[b] / n[b]:.4f}", f"{abs_sum[b] / n[b]:.4f}"])

    summary: dict = {"split": split, "threads": n_threads(), "methods": {m.key: {"label": m.label, "params": m.info} for m in methods}, "results": {}}
    datasets = sorted({r["dataset"] for r in rows})
    pooled_key = f"all_{split}"  # every pair of the split, all datasets together
    for ds in datasets + [pooled_key]:
        for m in methods:
            for region in ("noc", "all"):
                sel = [r for r in rows if r["method"] == m.key and r["region"] == region and (ds == pooled_key or r["dataset"] == ds)]
                if not sel:
                    continue
                ent = {k: float(np.mean([r[k] for r in sel])) for k in METRICS}
                ent["n_images"] = len(sel)
                if ds != pooled_key:
                    c = pooled[(ds, m.key, region)]
                    ent["pooled_d1"] = 100 * c["d1"] / c["n"]
                    ent["pooled_bad2"] = 100 * c["bad2"] / c["n"]
                    ent["pooled_epe"] = c["abs_err_sum"] / c["n"]
                if region == "noc":
                    ms_per_mp = [1000 * r["seconds"] / r["mpix"] for r in sel]
                    ent["runtime_ms_per_mpix_median"] = float(np.median(ms_per_mp))
                    ent["runtime_s_per_image_median"] = float(np.median([r["seconds"] for r in sel]))
                summary["results"].setdefault(ds, {}).setdefault(m.key, {})[region] = ent
    (results / f"{split}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=["test", "kitti", "val", "train"])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--weights", type=Path, default=Path("weights"))
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args(argv)
    s = evaluate(args.data, args.split, args.results, args.weights, args.cache, args.only)
    for ds, per in s["results"].items():
        print(f"\n{ds}")
        for mk, r in per.items():
            n = r["noc"]
            print(f"  {mk:14s} bad2 {n['bad2']:6.2f}  D1 {n['d1']:6.2f}  EPE {n['epe']:6.2f}  all-bad2 {r['all']['bad2']:6.2f}  {n['runtime_ms_per_mpix_median']:7.0f} ms/MP")


if __name__ == "__main__":
    main()
