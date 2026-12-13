"""Paired comparisons between methods, from ``results/<split>_per_image.csv``.

The test split has 15 Middlebury pairs (12 scenes) and 12 ETH3D pairs from
only 3 locations, so a gap between two image-averaged means can come from a
single pair. Every method is scored on the same pairs, so the comparisons
are paired: for each contrast (method A against method B, per dataset,
metric and region) this writes

* the mean of the per-pair differences A - B (negative: A has lower error);
* a 95 % percentile bootstrap interval over pairs (fixed seed). For
  Middlebury also over scenes, resampling MotorcycleE / PianoL / PlaytableP
  together with their base scene. ETH3D has only 3 locations, too few for a
  scene-level bootstrap, so its intervals treat the 12 pairs as independent
  and are optimistic;
* how many pairs each method wins, and an exact two-sided sign test;
* the pair whose removal changes the difference most, and both means
  without it.

Output: ``results/<split>_paired.csv``.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .datasets import _middeval3_group, eth3d_group

HEADLINE = ["sgbm", "census_sgm", "mccnn_sgm", "tinynet"]
ABLATIONS = [
    ("census_sgm", "census_wta"),
    ("census_sgm", "census_sgm4"),
    ("sgbm", "sgbm_default"),
    ("mccnn_sgm", "mccnn_wta"),
    ("mccnn_wta", "census_wta"),
]
CONTRASTS = [(a, b) for i, a in enumerate(HEADLINE) for b in HEADLINE[i + 1 :]] + ABLATIONS
METRICS = [("bad2", "noc"), ("bad2", "all"), ("d1", "all"), ("epe", "all"), ("bad1", "noc")]
N_BOOT = 10000
SEED = 0
MIN_CLUSTERS = 10  # below this a cluster bootstrap is not meaningful


def scene_of(dataset: str, pair: str) -> str:
    if dataset == "middeval3":
        return _middeval3_group(pair)
    if dataset == "eth3d":
        return eth3d_group(pair)
    return pair


def bootstrap_ci(diff: np.ndarray, clusters: np.ndarray | None = None, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    """95 % percentile interval of the mean of ``diff``, resampling pairs or whole clusters."""
    rng = np.random.default_rng(seed)
    if clusters is None:
        idx = rng.integers(0, len(diff), (n_boot, len(diff)))
        means = diff[idx].mean(1)
    else:
        labels = sorted(set(clusters))
        sums = np.array([diff[clusters == c].sum() for c in labels])
        counts = np.array([(clusters == c).sum() for c in labels])
        idx = rng.integers(0, len(labels), (n_boot, len(labels)))
        means = sums[idx].sum(1) / counts[idx].sum(1)  # pair-weighted mean of the resampled scenes
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def sign_test_p(wins_a: int, wins_b: int) -> float:
    """Exact two-sided binomial sign test (ties dropped)."""
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    k = min(wins_a, wins_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(a: np.ndarray, b: np.ndarray, names: list[str], clusters: np.ndarray | None) -> dict:
    """Paired statistics of A - B over the pairs in ``names`` (same order in ``a`` and ``b``)."""
    diff = a - b
    n = len(diff)
    lo, hi = bootstrap_ci(diff)
    out = {
        "n_pairs": n,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(diff.mean()),
        "ci95_lo": lo,
        "ci95_hi": hi,
        "ci95_scene_lo": float("nan"),
        "ci95_scene_hi": float("nan"),
        "n_scenes": len(set(clusters)) if clusters is not None else n,
        "a_lower": int((diff < -1e-9).sum()),
        "b_lower": int((diff > 1e-9).sum()),
    }
    out["ties"] = n - out["a_lower"] - out["b_lower"]
    out["sign_test_p"] = sign_test_p(out["a_lower"], out["b_lower"])
    if clusters is not None and len(set(clusters)) >= MIN_CLUSTERS:
        out["ci95_scene_lo"], out["ci95_scene_hi"] = bootstrap_ci(diff, clusters)
    if n > 2:
        loo = np.array([np.delete(diff, i).mean() for i in range(n)])
        k = int(np.argmax(np.abs(loo - diff.mean())))
        out.update(
            {
                "loo_min_diff": float(loo.min()),
                "loo_max_diff": float(loo.max()),
                "most_influential_pair": names[k],
                "mean_a_without_it": float(np.delete(a, k).mean()),
                "mean_b_without_it": float(np.delete(b, k).mean()),
            }
        )
    return out


def paired_table(rows: list[dict]) -> list[dict]:
    """All contrasts for every dataset in ``rows`` (rows as in ``<split>_per_image.csv``)."""
    val: dict = defaultdict(dict)  # (dataset, method, region, metric) -> {pair: value}
    for r in rows:
        for metric, region in METRICS:
            if r["region"] == region:
                val[(r["dataset"], r["method"], region, metric)][r["pair"]] = float(r[metric])
    out = []
    for ds in sorted({r["dataset"] for r in rows}):
        for metric, region in METRICS:
            for ma, mb in CONTRASTS:
                va, vb = val.get((ds, ma, region, metric)), val.get((ds, mb, region, metric))
                if not va or not vb:
                    continue
                names = sorted(set(va) & set(vb))
                a = np.array([va[n] for n in names])
                b = np.array([vb[n] for n in names])
                clusters = np.array([scene_of(ds, n) for n in names])
                out.append({"dataset": ds, "metric": metric, "region": region, "method_a": ma, "method_b": mb, **compare(a, b, names, clusters)})
    return out


def write(table: list[dict], path: Path) -> None:
    keys = list(dict.fromkeys(k for row in table for k in row))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in table:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--split", default="test")
    args = ap.parse_args(argv)
    with open(args.results / f"{args.split}_per_image.csv") as f:
        rows = list(csv.DictReader(f))
    table = paired_table(rows)
    out = args.results / f"{args.split}_paired.csv"
    write(table, out)
    print(f"{len(table)} contrasts written to {out}")
    for r in table:
        if r["metric"] == "bad2" and r["region"] == "noc" and r["method_b"] in HEADLINE and r["method_a"] in HEADLINE:
            print(
                f"{r['dataset']:9s} {r['method_a']:>10s} - {r['method_b']:<10s} {r['mean_diff']:+6.2f} "
                f"[{r['ci95_lo']:+6.2f}, {r['ci95_hi']:+6.2f}]  lower on {r['a_lower']}/{r['n_pairs']}  p={r['sign_test_p']:.3f}"
            )


if __name__ == "__main__":
    main()
