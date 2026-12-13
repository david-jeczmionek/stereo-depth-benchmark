"""Figures for the README, drawn only from files in ``results/`` and cached predictions."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .datasets import load_split  # noqa: E402

BLUE, ORANGE, BLACK, GREY, LIGHT = "#257de0", "#f47230", "#222222", "#8c8c8c", "#e3e3e3"
DATASET_LABEL = {"middeval3": "Middlebury (MiddEval3-Q, 15 pairs)", "eth3d": "ETH3D two-view (12 pairs)", "kitti2015": "KITTI 2015 (200 pairs)"}
SHORT = {
    "sgbm_default": "OpenCV SGBM\nuntuned",
    "sgbm": "OpenCV SGBM\ntuned",
    "census_wta": "Census\nWTA",
    "census_sgm4": "Census SGM\n4 paths",
    "census_sgm": "Census SGM\n8 paths",
    "mccnn_wta": "MC-CNN\nWTA",
    "mccnn_sgm": "MC-CNN\n+ SGM",
    "tinynet": "TinyStereo-\nNet",
}
# line identity never relies on colour alone: each method also has its own marker and dash
LINE_STYLE = {
    "sgbm": dict(color=BLACK, marker="o", ls="-"),
    "census_sgm": dict(color=BLUE, marker="s", ls="-"),
    "mccnn_sgm": dict(color=ORANGE, marker="^", ls="-"),
    "tinynet": dict(color=GREY, marker="D", ls="--"),
}
EXAMPLE_METHODS = ["sgbm", "census_sgm", "mccnn_sgm", "tinynet"]
EXAMPLE_LABEL = {"sgbm": "OpenCV SGBM", "census_sgm": "Census SGM", "mccnn_sgm": "MC-CNN + SGM", "tinynet": "TinyStereoNet"}

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "savefig.dpi": 150,
    }
)


def _err_classes(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """0 no GT, 1 error <= 1 px, 2 error in (1, 2], 3 error > 2 px."""
    out = np.zeros(gt.shape, np.uint8)
    ok = np.isfinite(gt)
    e = np.abs(pred - np.nan_to_num(gt))
    out[ok & (e <= 1)] = 1
    out[ok & (e > 1) & (e <= 2)] = 2
    out[ok & (e > 2)] = 3
    return out


ERR_CMAP = ListedColormap([BLACK, LIGHT, BLUE, ORANGE])


def examples(data: Path, cache: Path, results: Path, split: str, names: list[str], out: Path) -> None:
    summary = json.loads((results / f"{split}_summary.json").read_text())
    methods = [m for m in EXAMPLE_METHODS if m in summary["methods"]]
    labels = {k: v["label"] for k, v in summary["methods"].items()}
    pairs = {p.name: p for p in load_split(data, split) if p.name in names}
    per_image = defaultdict(dict)  # (pair, region) -> method -> bad-2.0
    with open(results / f"{split}_per_image.csv") as f:
        for r in csv.DictReader(f):
            per_image[(r["pair"], r["region"])][r["method"]] = float(r["bad2"])

    ncol = 2 + len(methods)
    p0 = pairs[names[0]]
    aspect = p0.shape[0] / p0.shape[1]
    fig, axes = plt.subplots(2 * len(names), ncol, figsize=(2.3 * ncol, 2.3 * aspect * 2 * len(names) + 0.9), squeeze=False)
    for si, name in enumerate(names):
        p = pairs[name]
        pred = np.load(cache / f"{split}_{name}.npz")
        vmax = float(np.nanpercentile(p.gt, 99.5))
        top, bot = axes[2 * si], axes[2 * si + 1]
        top[0].imshow(p.left, cmap="gray")
        top[0].set_title(f"{name}: left image")
        top[1].imshow(np.where(np.isfinite(p.gt), p.gt, np.nan), cmap="viridis", vmin=0, vmax=vmax)
        top[1].set_title("ground truth disparity")
        mask_img = np.zeros(p.gt.shape)
        mask_img[p.mask_all] = 0.55
        mask_img[p.mask_noc] = 1.0
        bot[0].imshow(mask_img, cmap="gray", vmin=0, vmax=1)
        bot[0].set_title("grey = occluded, black = no GT", fontsize=8.5)
        bot[1].axis("off")
        for j, mk in enumerate(methods):
            d = pred[mk].astype(np.float32)
            im = top[2 + j].imshow(d, cmap="viridis", vmin=0, vmax=vmax)
            top[2 + j].set_title(EXAMPLE_LABEL.get(mk, labels[mk]))
            bot[2 + j].imshow(_err_classes(d, p.gt), cmap=ERR_CMAP, vmin=-0.5, vmax=3.5, interpolation="nearest")
            # the map colours every pixel with ground truth, so give both regions
            bot[2 + j].set_title(f"bad-2.0 noc {per_image[(name, 'noc')][mk]:.1f} / all {per_image[(name, 'all')][mk]:.1f} %", fontsize=8.5)
        cb = fig.colorbar(im, ax=top[1], fraction=0.046, pad=0.02)
        cb.set_label("disparity (px)")
        if si == 0:
            bot[1].legend(
                handles=[Patch(color=LIGHT, label="error <= 1 px"), Patch(color=BLUE, label="1-2 px"), Patch(color=ORANGE, label="> 2 px"), Patch(color=BLACK, label="no ground truth")],
                loc="center",
                frameon=False,
                fontsize=8.5,
            )
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Disparity maps and error classes (all pixels with ground truth) on held-out test pairs, same colour scale per scene", y=0.995)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def metric_bars(results: Path, split: str, out: Path) -> None:
    s = json.loads((results / f"{split}_summary.json").read_text())
    datasets = [d for d in ("middeval3", "eth3d", "kitti2015") if d in s["results"]]
    methods = [m for m in SHORT if m in s["methods"]]
    panels = [("bad2", "noc", "bad-2.0, non-occluded (%)"), ("d1", "all", "D1, all pixels (%)"), ("epe", "all", "EPE, all pixels (px)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    y = np.arange(len(methods))[::-1]
    hbar = 0.8 / len(datasets)
    colors = [BLUE, ORANGE, GREY]
    for ax, (metric, region, title) in zip(axes, panels):
        for di, ds in enumerate(datasets):
            vals = [s["results"][ds][m][region][metric] for m in methods]
            ax.barh(y + ((len(datasets) - 1) / 2 - di) * hbar, vals, hbar * 0.9, color=colors[di], label=DATASET_LABEL[ds])
        ax.set_title(title)
        ax.set_xlabel("pixels" if metric == "epe" else "percent of pixels")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([SHORT[m].replace("-\n", "").replace("\n", " ") for m in methods])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="lower center", ncol=len(datasets), bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"{split} split: errors per method, averaged over images (lower is better)", y=1.0)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def error_vs_disparity(results: Path, split: str, out: Path) -> None:
    rows = defaultdict(list)
    with open(results / f"{split}_error_vs_disparity.csv") as f:
        for r in csv.DictReader(f):
            rows[(r["dataset"], r["method"])].append(r)
    s = json.loads((results / f"{split}_summary.json").read_text())
    labels = {k: v["label"] for k, v in s["methods"].items()}
    datasets = [d for d in ("middeval3", "eth3d", "kitti2015") if any(k[0] == d for k in rows)]
    fig, axes = plt.subplots(2, len(datasets), figsize=(5.6 * len(datasets), 5.2), gridspec_kw={"height_ratios": [3, 1]}, sharex="col", squeeze=False)
    for j, ds in enumerate(datasets):
        ax, axh = axes[0, j], axes[1, j]
        ref = rows[(ds, "sgbm")]
        n = np.array([int(r["n_pixels"]) for r in ref], float)
        share = n / n.sum()
        keep = share >= 0.002  # bins with < 0.2 % of pixels are too noisy to read
        centers = np.array([(float(r["bin_lo"]) + float(r["bin_hi"])) / 2 for r in ref])
        width = float(ref[0]["bin_hi"]) - float(ref[0]["bin_lo"])
        for mk, st in LINE_STYLE.items():
            if (ds, mk) not in rows:
                continue
            rr = rows[(ds, mk)]
            assert [r["bin_lo"] for r in rr] == [r["bin_lo"] for r in ref]  # same pixels, same bins
            y = np.array([float(r["bad2_rate"]) for r in rr])
            ax.plot(centers, np.where(keep, y, np.nan), lw=2, ms=5, label=labels[mk], **st)  # gaps at dropped bins
        ax.set_title(f"{DATASET_LABEL[ds]}: bad-2.0 by true disparity\n(bins with < 0.2 % of the pixels left out)")
        ax.set_ylabel("bad-2.0, non-occluded (%)")
        ax.set_ylim(bottom=0)
        axh.bar(centers[keep], 100 * share[keep], width * 0.9, color=GREY)
        axh.set_ylabel("share of\npixels (%)")
        axh.set_xlabel("ground-truth disparity (px, evaluated resolution)")
        axh.grid(axis="x", visible=False)
    axes[0, -1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


DEVICE_LABEL = {"mps": "Apple GPU (MPS)", "cuda": "CUDA GPU", "cpu": "CPU"}


def training_curves(results: Path, out: Path) -> None:
    def read(name):
        p = results / name
        if not p.exists():
            return None
        with open(p) as f:
            return list(csv.DictReader(f))

    mc, tn = read("mccnn_train_log.csv"), read("tinynet_train_log.csv")
    devices = []
    for name in ("mccnn_train.json", "tinynet_train.json"):
        p = results / name
        if p.exists():
            dev = json.loads(p.read_text())["device"]
            devices.append(DEVICE_LABEL.get(dev, dev))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    if mc:
        it = [int(r["iter"]) for r in mc]
        axes[0].plot(it, [float(r["train_loss"]) for r in mc], color=BLUE, lw=2, marker="s", ms=4)
        axes[0].set_title("MC-CNN: training hinge loss")
        axes[0].set_xlabel("iteration (batch of 512 triplets)")
        axes[0].set_ylabel("hinge loss")
        axes[2].plot(
            [float(r["elapsed_s"]) / 60 for r in mc],
            [float(r["val_wta_bad2_noc"]) for r in mc],
            color=BLUE,
            lw=2,
            marker="s",
            ms=4,
            label="MC-CNN, raw WTA on learned cost\n(no median, no LR check)",
        )
    if tn:
        it = [int(r["iter"]) for r in tn]
        axes[1].plot(it, [float(r["train_loss"]) for r in tn], color=ORANGE, lw=2, marker="^", ms=4)
        axes[1].set_title("TinyStereoNet: training loss")
        axes[1].set_xlabel("iteration (batch of 4 crops)")
        axes[1].set_ylabel("coarse + refined smooth-L1 (sum, px)")
        axes[2].plot([float(r["elapsed_s"]) / 60 for r in tn], [float(r["val_bad2_noc"]) for r in tn], color=ORANGE, lw=2, marker="^", ms=4, label="TinyStereoNet")
    axes[2].set_title("Validation scenes: bad-2.0 during training")
    axes[2].set_xlabel(f"training time (min, {' / '.join(dict.fromkeys(devices)) or 'unknown device'})")
    axes[2].set_ylabel("bad-2.0, non-occluded (%)")
    axes[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("docs/images"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    examples(args.data, args.cache, args.results, "test", ["Adirondack", "MotorcycleE"], args.out / "examples_middlebury.png")
    examples(args.data, args.cache, args.results, "test", ["electro_3l", "terrains_2l"], args.out / "examples_eth3d.png")
    metric_bars(args.results, "test", args.out / "metrics_test.png")
    error_vs_disparity(args.results, "test", args.out / "error_vs_disparity.png")
    training_curves(args.results, args.out / "training_curves.png")
    if (args.results / "kitti_summary.json").exists():
        metric_bars(args.results, "kitti", args.out / "metrics_kitti.png")
        error_vs_disparity(args.results, "kitti", args.out / "error_vs_disparity_kitti.png")
    print(f"figures written to {args.out}")


if __name__ == "__main__":
    main()
