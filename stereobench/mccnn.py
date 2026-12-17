"""Learned matching cost: an MC-CNN-fast style Siamese patch network.

Follows Zbontar & LeCun (JMLR 2016, "fast" architecture): a shared stack of
3x3 convolutions maps an 11x11 grayscale patch to a unit-length 64-d vector,
and similarity is the dot product (cosine). It is trained from scratch with a
hinge loss on (reference, positive, negative) patch triplets cut out of the
*training scenes only*: the positive patch is centred on the integer column
nearest to the ground-truth match jittered by up to +-0.5 px (so at most 1 px
from the sub-pixel match), the negative on the integer column nearest to a
point 1.5-8 px away from it. At test time the convolutions run on the full
image once, and the cost ``1 - cosine`` for every disparity is handed to the
same SGM used for the census cost.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .datasets import StereoPair, load_split
from .metrics import disparity_errors
from .runtime import set_threads
from .sgm import SGMOutput, SGMParams, sgm_from_cost

INVALID_COST = 2.0  # maximum of 1 - cosine; used where x - d leaves the image


class MCCNNFast(nn.Module):
    """Fully convolutional MC-CNN feature extractor.

    The matching cost is 1 - cosine similarity of the L2-normalised features.
    """

    def __init__(self, n_layers: int = 5, features: int = 64):
        super().__init__()
        layers: list[nn.Module] = []
        c = 1
        for i in range(n_layers):
            layers.append(nn.Conv2d(c, features, 3))
            if i < n_layers - 1:
                layers.append(nn.ReLU(inplace=True))
            c = features
        self.net = nn.Sequential(*layers)
        self.radius = n_layers  # each valid 3x3 conv trims one pixel per side
        self.patch = 2 * n_layers + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (B, 1, H, W) images to (B, F, H', W') L2-normalised features."""
        return F.normalize(self.net(x), dim=1)


def pick_device() -> torch.device:
    """CUDA, then Apple MPS, then CPU. Training on the CPU works but takes many hours."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def time_limit_reached(t0: float, time_limit_min: float | None) -> bool:
    """Optional wall-clock cap; ``None`` (the default) trains for the full step count."""
    return time_limit_min is not None and (time.time() - t0) / 60 > time_limit_min


def warn_if_stopped_early(name: str, it: int, planned: int, stopped_by_time: bool) -> None:
    """Warn when a time limit ended training before the learning-rate schedule finished."""
    if stopped_by_time and it < planned:
        print(
            f"WARNING: {name}: time limit reached after {it} of {planned} steps; "
            "the learning-rate schedule did not finish, so the results will differ from the README",
            file=sys.stderr,
            flush=True,
        )


def normalize_image(img: np.ndarray) -> np.ndarray:
    """Zero mean, unit variance per image: removes global gain/offset between datasets."""
    img = img.astype(np.float32)
    return (img - img.mean()) / (img.std() + 1e-6)


@torch.no_grad()
def image_features(
    model: MCCNNFast, img: np.ndarray, device: torch.device, pad: int = 0
) -> torch.Tensor:
    """Per-pixel features (F, H, W + pad) of a grayscale image (reflect-padded to keep its size).

    ``pad`` replicates the first column of the normalised image that many times
    on the left (the normalisation uses the unpadded image).
    """
    r = model.radius
    x = torch.from_numpy(normalize_image(img))[None, None].to(device)
    if pad > 0:
        x = torch.cat([x[..., :1].expand(-1, -1, -1, pad), x], dim=3)
    x = F.pad(x, (r, r, r, r), mode="reflect")
    return model(x)[0]  # (F, H, W + pad)


@torch.no_grad()
def mccnn_cost(
    model: MCCNNFast,
    left: np.ndarray,
    right: np.ndarray,
    ndisp: int,
    device: torch.device,
    pad: int = 0,
) -> np.ndarray:
    """Cost volume (H, W + pad, D) = 1 - cos(f_L(x), f_R(x - d)), images padded on the left."""
    fl = image_features(model, left, device, pad)
    fr = image_features(model, right, device, pad)
    _, H, W = fl.shape
    C = torch.full((ndisp, H, W), INVALID_COST, device=device)
    for d in range(ndisp):
        if d >= W:
            break
        if d == 0:
            C[0] = 1.0 - (fl * fr).sum(0)
        else:
            C[d, :, d:] = 1.0 - (fl[:, :, d:] * fr[:, :, :-d]).sum(0)
    return C.permute(1, 2, 0).contiguous().cpu().numpy()


def mccnn_sgm(
    model: MCCNNFast,
    left: np.ndarray,
    right: np.ndarray,
    ndisp: int,
    device: torch.device,
    p: SGMParams,
) -> SGMOutput:
    """SGM on the learned cost, both images padded on the left by ``ndisp`` like the census SGM."""
    C = mccnn_cost(model, left, right, ndisp, device, pad=ndisp)
    return sgm_from_cost(C, left, p, pad=ndisp)


def load_model(path: Path, device: torch.device | None = None) -> tuple[MCCNNFast, torch.device]:
    """Load a committed checkpoint; returns the model in eval mode and its device."""
    device = device or pick_device()
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = MCCNNFast(**ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), device


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


class PatchSampler:
    """Draws triplets on the GPU from padded, normalised training images.

    Each training pair is drawn with equal probability (so large scenes do
    not dominate); for Middlebury 2014 scenes the right image is replaced by
    the exposure- or lighting-changed version (``im1E``/``im1L``) a quarter
    of the time, which teaches some photometric invariance with real data.
    """

    def __init__(
        self,
        pairs: list[StereoPair],
        patch: int,
        device: torch.device,
        pos: float = 0.5,
        neg: tuple[float, float] = (1.5, 8.0),
        variant_prob: float = 0.25,
        seed: int = 0,
    ):
        self.r = patch // 2
        self.pos, self.neg = pos, neg
        self.device = device
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        P = self.r + int(math.ceil(neg[1])) + 2
        self.P = P
        Hm = max(p.shape[0] for p in pairs) + 2 * P
        Wm = max(p.shape[1] for p in pairs) + 2 * P

        lefts, rights, weights, pair_of_entry = [], [], [], []
        samples, offsets, counts = [], [], []
        for pi, p in enumerate(pairs):
            gt = p.gt
            H, W = gt.shape
            ys, xs = np.nonzero(p.mask_noc)
            d = gt[ys, xs]
            xr = xs - d
            keep = (xr - neg[1] - 1 >= 0) & (xr + neg[1] + 1 < W)
            ys, xs, d = ys[keep], xs[keep], d[keep]
            offsets.append(sum(counts))
            counts.append(len(ys))
            samples.append(np.stack([ys, xs, d], 1).astype(np.float32))

            variants = [p.right] + [p.extra_right[k] for k in sorted(p.extra_right)]
            w_base = 1.0 if len(variants) == 1 else 1.0 - variant_prob
            for vi, rimg in enumerate(variants):
                lefts.append(self._pad(p.left, Hm, Wm))
                rights.append(self._pad(rimg, Hm, Wm))
                weights.append(w_base if vi == 0 else variant_prob / (len(variants) - 1))
                pair_of_entry.append(pi)

        self.L = torch.from_numpy(np.stack(lefts)).to(device)
        self.R = torch.from_numpy(np.stack(rights)).to(device)
        self.weights = torch.tensor(weights, dtype=torch.float64)
        self.pair_of_entry = torch.tensor(pair_of_entry)
        self.samples = torch.from_numpy(np.concatenate(samples)).to(device)
        self.offsets = torch.tensor(offsets)
        self.counts = torch.tensor(counts)
        o = torch.arange(-self.r, self.r + 1)
        self.oy = o.view(1, -1, 1).to(device)
        self.ox = o.view(1, 1, -1).to(device)

    def _pad(self, img: np.ndarray, Hm: int, Wm: int) -> np.ndarray:
        P = self.P
        x = np.pad(normalize_image(img), P, mode="reflect")
        out = np.zeros((Hm, Wm), np.float32)
        out[: x.shape[0], : x.shape[1]] = x
        return out

    def _patches(
        self, imgs: torch.Tensor, ent: torch.Tensor, y: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        yy = (y + self.P).view(-1, 1, 1) + self.oy
        xx = (x + self.P).view(-1, 1, 1) + self.ox
        return imgs[ent.view(-1, 1, 1), yy, xx].unsqueeze(1)

    def batch(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ent = torch.multinomial(self.weights, n, replacement=True, generator=self.gen)
        pair = self.pair_of_entry[ent]
        u = torch.rand(n, generator=self.gen)
        idx = self.offsets[pair] + (u * self.counts[pair]).long()
        s = self.samples[idx.to(self.device)]
        y, x, d = s[:, 0].long(), s[:, 1].long(), s[:, 2]
        xr = x.float() - d
        o_pos = (torch.rand(n, generator=self.gen) * 2 - 1).to(self.device) * self.pos
        mag = self.neg[0] + torch.rand(n, generator=self.gen) * (self.neg[1] - self.neg[0])
        sign = torch.where(torch.rand(n, generator=self.gen) < 0.5, -1.0, 1.0)
        o_neg = (mag * sign).to(self.device)
        xp = torch.round(xr + o_pos).long()
        xn = torch.round(xr + o_neg).long()
        ent_d = ent.to(self.device)
        ref = self._patches(self.L, ent_d, y, x)
        pos = self._patches(self.R, ent_d, y, xp)
        neg = self._patches(self.R, ent_d, y, xn)
        return ref, pos, neg


def photometric_jitter(
    p: torch.Tensor, gen: torch.Generator, scale: float = 1.3, shift: float = 0.2
) -> torch.Tensor:
    """Random per-patch contrast (log-uniform, up to ``scale``) and brightness (+-``shift``)."""
    n = p.shape[0]
    c = torch.exp((torch.rand(n, generator=gen) * 2 - 1) * math.log(scale)).to(p.device)
    b = ((torch.rand(n, generator=gen) * 2 - 1) * shift).to(p.device)
    return p * c.view(-1, 1, 1, 1) + b.view(-1, 1, 1, 1)


def warmup_cosine(total: int, warmup_frac: float = 0.03) -> Callable[[int], float]:
    """Learning-rate multiplier: linear warm-up, then cosine decay to zero over ``total`` steps."""
    warm = max(1, int(warmup_frac * total))

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))

    return f


def wta_val_bad2(model: MCCNNFast, pairs: list[StereoPair], device: torch.device) -> float:
    """Validation score used for checkpoint selection: bad-2.0 (noc) of raw WTA.

    Raw means no aggregation, no median and no left-right check, unlike the
    "MC-CNN WTA" row of the results, which keeps the median and LR check.
    """
    model.eval()
    vals = []
    for p in pairs:
        C = mccnn_cost(model, p.left, p.right, p.ndisp, device)
        disp = sgm_from_cost(C, p.left, SGMParams(paths=0, median=0, lr_thresh=0)).disp
        vals.append(disparity_errors(disp, p.gt, p.mask_noc)["bad2"])
    model.train()
    return float(np.mean(vals))


def train(
    data: Path,
    out: Path,
    log_csv: Path,
    iters: int = 40000,
    batch: int = 512,
    lr: float = 1e-3,
    margin: float = 0.2,
    eval_every: int = 2000,
    seed: int = 0,
    time_limit_min: float | None = None,
) -> dict:
    """Train the MC-CNN feature network and write the checkpoint and the training log."""
    set_threads()
    torch.manual_seed(seed)  # model initialisation; all sampling uses explicit generators
    device = pick_device()
    train_pairs = load_split(data, "train", extra=True)
    val_pairs = load_split(data, "val")
    model = MCCNNFast().to(device)
    sampler = PatchSampler(train_pairs, model.patch, device, seed=seed)
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(iters))
    print(
        f"train pairs {len(train_pairs)} ({sampler.samples.shape[0]} pixels), "
        f"val pairs {len(val_pairs)}, device {device}",
        flush=True,
    )

    best = {"val_wta_bad2": float("inf"), "iter": -1}
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    running = []
    with open(log_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["iter", "train_loss", "train_triplet_acc", "val_wta_bad2_noc", "lr", "elapsed_s"]
        )
        for it in range(1, iters + 1):
            ref, pos, neg = sampler.batch(batch)
            ref = photometric_jitter(ref, gen)
            pos = photometric_jitter(pos, gen)
            neg = photometric_jitter(neg, gen)
            feats = model(torch.cat([ref, pos, neg])).flatten(1)
            fr, fp, fn = feats.chunk(3)
            s_pos = (fr * fp).sum(1)
            s_neg = (fr * fn).sum(1)
            loss = F.relu(margin + s_neg - s_pos).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running.append(torch.stack([loss.detach(), (s_pos > s_neg).float().mean()]))
            out_of_time = time_limit_reached(t0, time_limit_min)
            if it % eval_every == 0 or it == iters or out_of_time:
                stats = torch.stack(running).mean(0).cpu().numpy()
                running = []
                vb = wta_val_bad2(model, val_pairs, device)
                el = time.time() - t0
                w.writerow(
                    [
                        it,
                        f"{stats[0]:.5f}",
                        f"{stats[1]:.4f}",
                        f"{vb:.3f}",
                        f"{sched.get_last_lr()[0]:.2e}",
                        f"{el:.0f}",
                    ]
                )
                f.flush()
                print(
                    f"it {it}: loss {stats[0]:.4f} acc {stats[1]:.3f} "
                    f"val WTA bad-2 {vb:.2f}% ({el / 60:.1f} min)",
                    flush=True,
                )
                if vb < best["val_wta_bad2"]:
                    best = {"val_wta_bad2": vb, "iter": it}
                    torch.save(
                        {"arch": {"n_layers": 5, "features": 64}, "state_dict": model.state_dict()},
                        out,
                    )
            if out_of_time:
                break
    warn_if_stopped_early("MC-CNN", it, iters, out_of_time)
    best.update(
        {
            "iters_run": it,
            "planned_iters": iters,
            "stopped_by_time_limit": bool(out_of_time and it < iters),
            "train_minutes": (time.time() - t0) / 60,
            "batch": batch,
            "lr": lr,
            "margin": margin,
            "device": str(device),
            "n_params": sum(p.numel() for p in model.parameters()),
            "train_pairs": [p.name for p in train_pairs],
            "val_pairs": [p.name for p in val_pairs],
        }
    )
    return best


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="train the MC-CNN-fast matching cost")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("weights/mccnn.pt"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--iters", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument(
        "--time-limit-min",
        type=float,
        default=None,
        help="optional wall-clock cap (off by default)",
    )
    args = ap.parse_args(argv)
    info = train(
        args.data,
        args.out,
        args.results / "mccnn_train_log.csv",
        iters=args.iters,
        batch=args.batch,
        time_limit_min=args.time_limit_min,
    )
    (args.results / "mccnn_train.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: v for k, v in info.items() if not k.endswith("pairs")}, indent=2))


if __name__ == "__main__":
    main()
