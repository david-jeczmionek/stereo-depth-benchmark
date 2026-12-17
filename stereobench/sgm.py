"""Semi-global matching written from scratch (numba).

Pipeline (Hirschmueller 2008, with the census cost of Zabih & Woodfill 1994):

1. census transform of both images, Hamming distance as matching cost
   (or any external cost volume, e.g. the learned MC-CNN cost);
2. cost aggregation along 4 or 8 scanline directions with penalties P1
   (|delta d| = 1) and P2 (larger jumps), optionally lowering P2 across
   intensity edges where depth discontinuities are likely;
3. winner-takes-all + parabola subpixel refinement;
4. right-view disparities read from the *same* aggregated volume along the
   diagonal d -> x - d (no second aggregation pass);
5. 3x3 median filter of the left disparity map, then the left-right check;
6. background interpolation of the rejected pixels so that every method is
   scored on a dense map.

With ``paths=0`` (the "WTA" rows of the results) only the aggregation is
skipped: steps 3-6 still run.

Left border: a pixel whose true match lies left of the right image has no
correct candidate. As for OpenCV SGBM (``stereobench/sgbm.py``), both images
are padded on the left with ``pad`` copies of their first column (the
evaluation and the searches use ``pad = ndisp``): the cost volume covers the
padded columns, steps 2-5 run on the padded width, and the result is cropped
before step 6. Without the padding such pixels could only take a disparity of
at most ``x`` and often passed the left-right check with it.

Disparity convention everywhere: left image is the reference and pixel
``(y, x)`` matches ``(y, x - d)`` in the right image, ``d >= 0``.
Cost volumes are float32 arrays of shape (H, W, D), D contiguous.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numba as nb
import numpy as np

# ---------------------------------------------------------------------------
# Census cost
# ---------------------------------------------------------------------------


@nb.njit(cache=True, parallel=True)
def census_transform(img: np.ndarray, wh: int = 7, ww: int = 9) -> np.ndarray:
    """Census signature: one bit per window pixel, set if darker than the centre.

    The border is handled by clamping coordinates so every pixel gets a full
    signature. ``wh * ww - 1`` must fit in 64 bits.
    """
    H, W = img.shape
    rh = wh // 2
    rw = ww // 2
    out = np.zeros((H, W), np.uint64)
    one = np.uint64(1)
    zero = np.uint64(0)
    for y in nb.prange(H):
        for x in range(W):
            c = img[y, x]
            code = zero
            for dy in range(-rh, rh + 1):
                yy = min(max(y + dy, 0), H - 1)
                for dx in range(-rw, rw + 1):
                    if dy == 0 and dx == 0:
                        continue
                    xx = min(max(x + dx, 0), W - 1)
                    bit = one if img[yy, xx] < c else zero
                    code = (code << one) | bit
            out[y, x] = code
    return out


@nb.njit(cache=True, inline="always")
def _popcount64(x: np.uint64) -> np.uint64:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@nb.njit(cache=True, parallel=True)
def census_cost_volume(
    cl: np.ndarray, cr: np.ndarray, ndisp: int, invalid_cost: float
) -> np.ndarray:
    """Hamming distance between left census at x and right census at x - d.

    Disparities that point outside the right image get ``invalid_cost`` so
    WTA never prefers them unless nothing better exists.
    """
    H, W = cl.shape
    C = np.empty((H, W, ndisp), np.float32)
    for y in nb.prange(H):
        for x in range(W):
            a = cl[y, x]
            for d in range(ndisp):
                if x - d >= 0:
                    C[y, x, d] = np.float32(_popcount64(a ^ cr[y, x - d]))
                else:
                    C[y, x, d] = invalid_cost
    return C


def pad_left(img: np.ndarray, n: int) -> np.ndarray:
    """``img`` with ``n`` copies of its first column added on the left (replicated border)."""
    if n <= 0:
        return img
    return np.ascontiguousarray(np.concatenate([np.repeat(img[:, :1], n, axis=1), img], axis=1))


def census_cost(
    left: np.ndarray, right: np.ndarray, ndisp: int, wh: int = 7, ww: int = 9, pad: int = 0
) -> np.ndarray:
    """Census cost volume (H, W + pad, ndisp) of both images padded on the left by ``pad``."""
    if wh * ww - 1 > 64:
        raise ValueError("census window must have at most 65 pixels")
    cl = census_transform(np.ascontiguousarray(pad_left(left, pad), np.float32), wh, ww)
    cr = census_transform(np.ascontiguousarray(pad_left(right, pad), np.float32), wh, ww)
    return census_cost_volume(cl, cr, int(ndisp), float(wh * ww - 1))


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


@nb.njit(cache=True, inline="always", fastmath=True)
def _path_step(Lprev, Cpix, P1, P2, out, Sacc):
    """One SGM recursion step, fused with the accumulation into S.

    L(p,d) = C(p,d) + min(L(p-r,d), L(p-r,d+-1) + P1, min_k L(p-r,k) + P2) - min_k L(p-r,k)

    The end points d = 0 and d = D-1 are peeled off so the inner loop has no
    branches and LLVM can vectorise it.
    """
    D = Cpix.shape[0]
    mprev = Lprev[0]
    for d in range(1, D):
        mprev = min(mprev, Lprev[d])
    jump = mprev + P2
    if D == 1:
        v = Cpix[0] + min(Lprev[0], jump) - mprev
        out[0] = v
        Sacc[0] += v
        return
    v = Cpix[0] + min(min(Lprev[0], Lprev[1] + P1), jump) - mprev
    out[0] = v
    Sacc[0] += v
    for d in range(1, D - 1):
        b = min(Lprev[d], min(Lprev[d - 1], Lprev[d + 1]) + P1)
        v = Cpix[d] + min(b, jump) - mprev
        out[d] = v
        Sacc[d] += v
    v = Cpix[D - 1] + min(min(Lprev[D - 1], Lprev[D - 2] + P1), jump) - mprev
    out[D - 1] = v
    Sacc[D - 1] += v


@nb.njit(cache=True, inline="always")
def _p2(I, y, x, yp, xp, P1, P2, tau, q):
    """Edge-aware P2: divide by q when the guide image has a step >= tau."""
    p2 = P2
    if abs(I[y, x] - I[yp, xp]) >= tau:
        p2 = P2 / q
    if p2 < P1:
        p2 = P1
    return p2


@nb.njit(cache=True, parallel=True)
def _aggregate_horizontal(C, S, I, P1, P2, tau, q, dx):
    H, W, D = C.shape
    for y in nb.prange(H):
        Lprev = np.empty(D, np.float32)
        Lcur = np.empty(D, np.float32)
        x = 0 if dx > 0 else W - 1
        for d in range(D):
            Lprev[d] = C[y, x, d]
            S[y, x, d] += Lprev[d]
        for _ in range(W - 1):
            xp = x
            x += dx
            p2 = _p2(I, y, x, y, xp, P1, P2, tau, q)
            _path_step(Lprev, C[y, x], P1, p2, Lcur, S[y, x])
            Lprev, Lcur = Lcur, Lprev


@nb.njit(cache=True, parallel=True)
def _aggregate_rows(C, S, I, P1, P2, tau, q, dy, dx):
    """Paths with a vertical component: rows are sequential, columns parallel."""
    H, W, D = C.shape
    Lprev = np.empty((W, D), np.float32)
    Lcur = np.empty((W, D), np.float32)
    y = 0 if dy > 0 else H - 1
    for x in nb.prange(W):
        for d in range(D):
            Lprev[x, d] = C[y, x, d]
            S[y, x, d] += C[y, x, d]
    for _ in range(H - 1):
        yp = y
        y += dy
        for x in nb.prange(W):
            xp = x - dx
            if xp < 0 or xp >= W:
                for d in range(D):
                    Lcur[x, d] = C[y, x, d]
                    S[y, x, d] += C[y, x, d]
            else:
                p2 = _p2(I, y, x, yp, xp, P1, P2, tau, q)
                _path_step(Lprev[xp], C[y, x], P1, p2, Lcur[x], S[y, x])
        Lprev, Lcur = Lcur, Lprev


PATHS_4 = ((0, 1), (0, -1), (1, 0), (-1, 0))
PATHS_8 = PATHS_4 + ((1, 1), (1, -1), (-1, 1), (-1, -1))


def aggregate(
    C: np.ndarray,
    guide: np.ndarray,
    P1: float,
    P2: float,
    paths: int = 8,
    tau: float = 15.0,
    q: float = 1.0,
) -> np.ndarray:
    """Sum of path costs over 4 or 8 directions (0 returns the raw cost)."""
    if paths == 0:
        return C
    dirs = {4: PATHS_4, 8: PATHS_8}[paths]
    C = np.ascontiguousarray(C, np.float32)
    I = np.ascontiguousarray(guide, np.float32)
    S = np.zeros_like(C)
    for dy, dx in dirs:
        if dy == 0:
            _aggregate_horizontal(
                C, S, I, np.float32(P1), np.float32(P2), np.float32(tau), np.float32(q), dx
            )
        else:
            _aggregate_rows(
                C, S, I, np.float32(P1), np.float32(P2), np.float32(tau), np.float32(q), dy, dx
            )
    return S


# ---------------------------------------------------------------------------
# Disparity selection and post-processing
# ---------------------------------------------------------------------------


@nb.njit(cache=True, parallel=True)
def wta_subpixel(S: np.ndarray) -> np.ndarray:
    """Arg-min over d with a parabola through the minimum and its neighbours."""
    H, W, D = S.shape
    disp = np.empty((H, W), np.float32)
    for y in nb.prange(H):
        for x in range(W):
            best = 0
            bv = S[y, x, 0]
            for d in range(1, D):
                if S[y, x, d] < bv:
                    bv = S[y, x, d]
                    best = d
            off = np.float32(0.0)
            if 0 < best < D - 1:
                a = S[y, x, best - 1]
                c = S[y, x, best + 1]
                den = a - 2.0 * bv + c
                if den > 0:
                    off = np.float32((a - c) / (2.0 * den))
            disp[y, x] = best + off
    return disp


@nb.njit(cache=True, parallel=True)
def right_wta(S: np.ndarray) -> np.ndarray:
    """Right-view disparity from the left volume: min over d of S(y, xr + d, d)."""
    H, W, D = S.shape
    disp = np.empty((H, W), np.float32)
    for y in nb.prange(H):
        for xr in range(W):
            best = 0
            bv = np.inf
            for d in range(D):
                xl = xr + d
                if xl >= W:
                    break
                v = S[y, xl, d]
                if v < bv:
                    bv = v
                    best = d
            disp[y, xr] = best
    return disp


@nb.njit(cache=True, parallel=True)
def lr_check(dL: np.ndarray, dR: np.ndarray, thresh: float) -> np.ndarray:
    """True where left and right disparities agree within ``thresh`` px."""
    H, W = dL.shape
    ok = np.zeros((H, W), np.bool_)
    for y in nb.prange(H):
        for x in range(W):
            xr = int(np.floor(x - dL[y, x] + 0.5))
            if 0 <= xr < W and abs(dL[y, x] - dR[y, xr]) <= thresh:
                ok[y, x] = True
    return ok


@nb.njit(cache=True, parallel=True)
def fill_background(disp: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill invalid runs per row with the smaller of the two bordering values.

    Rejected pixels are mostly occlusions, which belong to the background
    (smaller disparity). This is the per-row part of the KITTI devkit's
    ``interpolateBackground``; a row without any valid pixel is set to 0
    here, where the devkit would extrapolate vertically.
    """
    H, W = disp.shape
    out = disp.copy()
    for y in nb.prange(H):
        last = -1.0
        x = 0
        while x < W:
            if valid[y, x]:
                last = disp[y, x]
                x += 1
                continue
            x0 = x
            while x < W and not valid[y, x]:
                x += 1
            nxt = disp[y, x] if x < W else -1.0
            if last >= 0 and nxt >= 0:
                v = min(last, nxt)
            elif last >= 0:
                v = last
            elif nxt >= 0:
                v = nxt
            else:
                v = 0.0
            for k in range(x0, x):
                out[y, k] = v
    return out


@dataclass
class SGMParams:
    """Parameters of the from-scratch SGM. Defaults are overwritten by the search."""

    P1: float = 8.0
    P2: float = 96.0
    paths: int = 8
    tau: float = 15.0
    q: float = 1.0
    median: int = 3
    lr_thresh: float = 1.0

    def to_dict(self) -> dict:
        """Parameters as a plain dictionary (as stored in the results)."""
        return asdict(self)


@dataclass
class SGMOutput:
    """Disparity maps produced by one SGM run, all in pixels."""

    disp: np.ndarray  # dense, after hole filling (what is scored)
    raw: np.ndarray  # after WTA/subpixel/median, before LR rejection
    valid: np.ndarray  # pixels that passed the LR check


def sgm_from_cost(C: np.ndarray, guide: np.ndarray, p: SGMParams, pad: int = 0) -> SGMOutput:
    """Run aggregation + selection + post-processing on a given cost volume.

    With ``pad`` > 0, ``C`` covers the image padded on the left by ``pad``
    columns (see :func:`census_cost`); ``guide`` is the unpadded left image.
    Everything up to the left-right check runs on the padded width, and the
    maps are cropped back before the hole filling.
    """
    guide = pad_left(guide, pad)
    if C.shape[:2] != guide.shape:
        raise ValueError(f"cost volume {C.shape[:2]} does not match the padded image {guide.shape}")
    S = aggregate(C, guide, p.P1, p.P2, p.paths, p.tau, p.q)
    dL = wta_subpixel(S)
    dR = right_wta(S)
    if p.median:
        dL = cv2.medianBlur(dL, p.median)
    if p.lr_thresh > 0:
        valid = lr_check(dL, dR, np.float32(p.lr_thresh))
    else:
        valid = np.ones(dL.shape, bool)
    if pad:
        dL = np.ascontiguousarray(dL[:, pad:])
        valid = np.ascontiguousarray(valid[:, pad:])
    return SGMOutput(disp=fill_background(dL, valid), raw=dL, valid=valid)


def census_sgm(
    left: np.ndarray,
    right: np.ndarray,
    ndisp: int,
    p: SGMParams | None = None,
    census_window: tuple[int, int] = (7, 9),
    pad: int | None = None,
) -> SGMOutput:
    """Full classical pipeline: census cost + SGM, padded by ``ndisp`` unless ``pad`` is given."""
    p = p or SGMParams()
    pad = ndisp if pad is None else pad
    C = census_cost(left, right, ndisp, *census_window, pad=pad)
    return sgm_from_cost(C, left, p, pad=pad)
