"""A tiny end-to-end cost-volume network (StereoNet-style), trained from scratch.

Second learned variant, to see how far a fully learned pipeline gets when it
only sees the 22 training pairs (no synthetic pre-training):

1. shared feature tower, three stride-2 5x5 convolutions to 1/8 resolution
   plus residual blocks (Khamis et al., ECCV 2018);
2. difference cost volume over MAX_DISP/8 disparity levels, filtered by four
   3x3x3 convolutions and a fifth one down to a single cost channel;
3. soft-argmin over disparity, bilinear upsampling to full resolution;
4. a dilated residual refinement guided by the left image.

The loss is the sum of two smooth-L1 terms (coarse and refined output) over
every pixel with ground truth below ``MAX_DISP``. It is the same data split as
MC-CNN: train scenes for fitting, val scenes for checkpoint selection, test
scenes never seen.

Training length is a step count, not a wall-clock budget, so that a run on
another machine gives the same schedule: the cosine decay is planned over
``--iters`` (3,000) steps and ``--max-steps`` (2,682 in ``make all``) stops
the run where the committed one ended.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .datasets import StereoPair, load_split
from .mccnn import (
    normalize_image,
    pick_device,
    time_limit_reached,
    warmup_cosine,
    warn_if_stopped_early,
)
from .metrics import disparity_errors
from .runtime import set_threads

SCALE = 8
# Disparity range (px) of training. Inference uses the same range on every
# scene: the 3D convolutions zero-pad the disparity axis and the refinement
# sees coarse / max_disp, so a different range at test time feeds the network
# inputs it was never trained on.
MAX_DISP = 192


def _conv_bn(cin: int, cout: int, k: int = 3, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    pad = dilation * (k // 2)
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride, pad, dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.LeakyReLU(0.2, inplace=True),
    )


class ResBlock(nn.Module):
    """Residual block of two dilated 3x3 convolutions with batch norm."""

    def __init__(self, c: int, dilation: int = 1):
        super().__init__()
        self.a = _conv_bn(c, c, dilation=dilation)
        self.b = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, dilation, dilation, bias=False), nn.BatchNorm2d(c)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(x + self.b(self.a(x)), 0.2)


class Conv3dVia2d(nn.Module):
    """Exact 3x3x3 convolution over a (B, C, D, h, w) volume built from three 2D convolutions.

    out[d] = sum_k conv2d_k(in[d + k - 1]). PyTorch's Conv3d trained much
    more slowly on Apple MPS in a quick trial; 2D convolutions are the
    well-optimised path on every backend.
    """

    def __init__(self, cin: int, cout: int, bias: bool = True):
        super().__init__()
        self.taps = nn.ModuleList(
            [nn.Conv2d(cin, cout, 3, 1, 1, bias=bias and k == 1) for k in range(3)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, h, w = x.shape
        xp = F.pad(x, (0, 0, 0, 0, 1, 1))  # zero-pad the disparity axis
        out = None
        for k, conv in enumerate(self.taps):
            xs = xp[:, :, k : k + D].transpose(1, 2).reshape(B * D, C, h, w)
            y = conv(xs)
            out = y if out is None else out + y
        return out.reshape(B, D, -1, h, w).transpose(1, 2)


class BatchNormVol(nn.Module):
    """BatchNorm over (B, D, h, w) per channel, same statistics as BatchNorm3d."""

    def __init__(self, c: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, h, w = x.shape
        return self.bn(x.reshape(B, C, D * h, w)).reshape(B, C, D, h, w)


class TinyStereoNet(nn.Module):
    """Small cost-volume network: shared features, filtered cost volume, soft-argmin, refinement."""

    def __init__(self, c: int = 32, cv: int = 16):
        super().__init__()
        down: list[nn.Module] = []
        cin = 1
        for _ in range(3):
            down += [nn.Conv2d(cin, c, 5, 2, 2), nn.LeakyReLU(0.2, inplace=True)]
            cin = c
        self.features = nn.Sequential(
            *down, *[ResBlock(c) for _ in range(4)], nn.Conv2d(c, cv, 3, 1, 1)
        )
        layers: list[nn.Module] = []
        for _ in range(4):
            layers += [
                Conv3dVia2d(cv, cv, bias=False),
                BatchNormVol(cv),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        self.filter = nn.Sequential(*layers, Conv3dVia2d(cv, 1))
        self.refine = nn.Sequential(
            _conv_bn(2, 32),
            *[ResBlock(32, d) for d in (1, 2, 4, 8, 1, 1)],
            nn.Conv2d(32, 1, 3, 1, 1),
        )

    def forward(
        self, left: torch.Tensor, right: torch.Tensor, max_disp: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inputs (B, 1, H, W) normalised, H and W multiples of 8.

        Returns coarse and refined disparities, each (B, H, W).
        """
        B, _, H, W = left.shape
        fl = self.features(left)
        fr = self.features(right)
        D = max(2, int(math.ceil(max_disp / SCALE)))
        w = fl.shape[-1]
        vol = fl.new_zeros(B, fl.shape[1], D, fl.shape[2], w)
        for d in range(D):
            if d == 0:
                vol[:, :, 0] = fl - fr
            elif d < w:
                vol[:, :, d, :, d:] = fl[..., d:] - fr[..., :-d]
        cost = self.filter(vol).squeeze(1)  # (B, D, h, w)
        prob = F.softmax(-cost, dim=1)
        levels = torch.arange(D, device=left.device, dtype=left.dtype).view(1, D, 1, 1)
        disp_lr = (prob * levels).sum(1, keepdim=True) * SCALE
        coarse = F.interpolate(disp_lr, size=(H, W), mode="bilinear", align_corners=False)
        res = self.refine(torch.cat([coarse / max_disp, left], 1))
        refined = F.relu(coarse + res)
        return coarse[:, 0], refined[:, 0]


def _pad_to(x: torch.Tensor, m: int = SCALE) -> tuple[torch.Tensor, int, int]:
    H, W = x.shape[-2:]
    ph, pw = (-H) % m, (-W) % m
    return F.pad(x, (0, pw, 0, ph), mode="replicate"), H, W


@torch.no_grad()
def predict(
    net: TinyStereoNet, left: np.ndarray, right: np.ndarray, device: torch.device
) -> np.ndarray:
    """Refined disparity for a full image, always over the training range ``MAX_DISP``."""
    lt = torch.from_numpy(normalize_image(left))[None, None].to(device)
    rt = torch.from_numpy(normalize_image(right))[None, None].to(device)
    lt, H, W = _pad_to(lt)
    rt, _, _ = _pad_to(rt)
    _, ref = net(lt, rt, MAX_DISP)
    return ref[0, :H, :W].float().cpu().numpy()


def load_tinynet(
    path: Path, device: torch.device | None = None
) -> tuple[TinyStereoNet, torch.device]:
    """Load a committed checkpoint; returns the network in eval mode and its device."""
    device = device or pick_device()
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = TinyStereoNet(**ckpt["arch"])
    net.load_state_dict(ckpt["state_dict"])
    return net.to(device).eval(), device


class CropSampler:
    """Random crops with photometric jitter, E/L right-image variants and vertical flips."""

    def __init__(
        self,
        pairs: list[StereoPair],
        crop: tuple[int, int],
        seed: int = 0,
        variant_prob: float = 0.25,
    ):
        self.pairs = pairs
        self.crop = crop
        self.rng = np.random.default_rng(seed)
        self.variant_prob = variant_prob

    def _jitter(self, img: np.ndarray) -> np.ndarray:
        g = self.rng.uniform(0.8, 1.25)
        gamma = self.rng.uniform(0.8, 1.25)
        b = self.rng.uniform(-20, 20)
        x = 255.0 * (np.clip(img, 0, 255) / 255.0) ** gamma
        return np.clip(x * g + b, 0, 255).astype(np.float32)

    def batch(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ch, cw = self.crop
        L, R, G = [], [], []
        for _ in range(n):
            p = self.pairs[self.rng.integers(len(self.pairs))]
            right = p.right
            if p.extra_right and self.rng.uniform() < self.variant_prob:
                right = p.extra_right[sorted(p.extra_right)[self.rng.integers(len(p.extra_right))]]
            H, W = p.shape
            y0 = self.rng.integers(0, H - ch + 1)
            x0 = self.rng.integers(0, W - cw + 1)
            sl = (slice(y0, y0 + ch), slice(x0, x0 + cw))
            li, ri, gi = self._jitter(p.left[sl]), self._jitter(right[sl]), p.gt[sl].copy()
            if self.rng.uniform() < 0.5:  # a vertical flip keeps rows epipolar
                li, ri, gi = li[::-1], ri[::-1], gi[::-1]
            L.append(normalize_image(li))
            R.append(normalize_image(ri))
            G.append(np.ascontiguousarray(gi))
        return (
            torch.from_numpy(np.stack(L))[:, None],
            torch.from_numpy(np.stack(R))[:, None],
            torch.from_numpy(np.stack(G)),
        )


def masked_loss(
    coarse: torch.Tensor, refined: torch.Tensor, G: torch.Tensor, max_disp: int = MAX_DISP
) -> torch.Tensor:
    """Sum of the smooth-L1 losses of both outputs over pixels with ground truth below ``max_disp``.

    Pixels without ground truth (``nan``) or beyond the range the cost volume
    can represent contribute nothing.
    """
    valid = torch.isfinite(G) & (max_disp > G)
    if not valid.any():
        return refined.sum() * 0.0
    gt = torch.where(valid, G, torch.zeros_like(G))
    return F.smooth_l1_loss(coarse[valid], gt[valid]) + F.smooth_l1_loss(refined[valid], gt[valid])


def val_bad2(net: TinyStereoNet, pairs: list[StereoPair], device: torch.device) -> float:
    """Mean bad-2.0 (non-occluded, %) over ``pairs``."""
    net.eval()
    v = float(
        np.mean(
            [
                disparity_errors(predict(net, p.left, p.right, device), p.gt, p.mask_noc)["bad2"]
                for p in pairs
            ]
        )
    )
    net.train()
    return v


def train(
    data: Path,
    out: Path,
    log_csv: Path,
    iters: int = 3000,
    batch: int = 4,
    crop: tuple[int, int] = (256, 512),
    lr: float = 1e-3,
    eval_every: int = 250,
    max_steps: int | None = None,
    time_limit_min: float | None = None,
    seed: int = 0,
) -> dict:
    """Train for ``max_steps`` (default ``iters``) of a schedule planned over ``iters`` steps."""
    last = iters if max_steps is None else min(iters, max_steps)
    set_threads()
    torch.manual_seed(seed)
    device = pick_device()
    train_pairs = load_split(data, "train", extra=True)
    val_pairs = load_split(data, "val")
    net = TinyStereoNet().to(device)
    sampler = CropSampler(train_pairs, crop, seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(iters))
    print(
        f"tinynet: {sum(p.numel() for p in net.parameters())} params, "
        f"{len(train_pairs)} train pairs, device {device}",
        flush=True,
    )
    best = {"val_bad2": float("inf"), "iter": -1}
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    running: list[float] = []
    with open(log_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iter", "train_loss", "val_bad2_noc", "lr", "elapsed_s"])
        for it in range(1, last + 1):
            L, R, G = (t.to(device) for t in sampler.batch(batch))
            coarse, refined = net(L, R, MAX_DISP)
            loss = masked_loss(coarse, refined, G)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running.append(float(loss.detach()))
            out_of_time = time_limit_reached(t0, time_limit_min)
            if it % eval_every == 0 or it == last or out_of_time:
                vb = val_bad2(net, val_pairs, device)
                el = time.time() - t0
                w.writerow(
                    [
                        it,
                        f"{np.mean(running):.4f}",
                        f"{vb:.3f}",
                        f"{sched.get_last_lr()[0]:.2e}",
                        f"{el:.0f}",
                    ]
                )
                f.flush()
                print(
                    f"it {it}: loss {np.mean(running):.3f} val bad-2 {vb:.2f}% ({el / 60:.1f} min)",
                    flush=True,
                )
                running = []
                if vb < best["val_bad2"]:
                    best = {"val_bad2": vb, "iter": it}
                    torch.save({"arch": {"c": 32, "cv": 16}, "state_dict": net.state_dict()}, out)
            if out_of_time:
                break
    warn_if_stopped_early("TinyStereoNet", it, last, out_of_time)
    best.update(
        {
            "iters_run": it,
            "planned_iters": iters,
            "max_steps": last,
            "stopped_by_time_limit": bool(out_of_time and it < last),
            "train_minutes": (time.time() - t0) / 60,
            "batch": batch,
            "crop": list(crop),
            "max_disp": MAX_DISP,
            "lr": lr,
            "device": str(device),
            "n_params": sum(p.numel() for p in net.parameters()),
        }
    )
    return best


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="train the tiny end-to-end stereo network")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("weights/tinynet.pt"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--iters", type=int, default=3000, help="length of the learning-rate schedule")
    ap.add_argument(
        "--max-steps", type=int, default=None, help="stop after this many steps (default: --iters)"
    )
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
        args.results / "tinynet_train_log.csv",
        iters=args.iters,
        max_steps=args.max_steps,
        time_limit_min=args.time_limit_min,
    )
    (args.results / "tinynet_train.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
