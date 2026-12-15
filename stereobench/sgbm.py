"""OpenCV StereoSGBM wrapper with the same dense output convention as the census SGM."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .sgm import fill_background

MODES = {
    "sgbm": cv2.STEREO_SGBM_MODE_SGBM,  # 5 directions, single pass
    "hh": cv2.STEREO_SGBM_MODE_HH,  # full 8 directions
    "3way": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
}


@dataclass
class SGBMParams:
    """P1/P2 are given as multiples of blockSize^2 (OpenCV's documented scaling)."""

    block_size: int = 5
    p1_mult: int = 8
    p2_mult: int = 32
    uniqueness: int = 10
    disp12_max_diff: int = 1
    pre_filter_cap: int = 63
    speckle_window: int = 100
    speckle_range: int = 2
    mode: str = "hh"

    def to_dict(self) -> dict:
        """Parameters as a plain dictionary (as stored in the results)."""
        return asdict(self)


def opencv_sgbm(
    left: np.ndarray, right: np.ndarray, ndisp: int, p: SGBMParams
) -> tuple[np.ndarray, np.ndarray]:
    """Dense disparity from cv2.StereoSGBM plus its validity mask.

    OpenCV leaves the first ``numDisparities`` columns undefined because the
    full disparity range does not fit there. Both images are padded on the
    left by that many replicated columns and the result is cropped, so SGBM
    is scored on the whole image like the other methods. ``numDisparities``
    is ``ndisp`` rounded up to a multiple of 16 (an OpenCV requirement), so on
    Middlebury scenes whose ``ndisp`` is not a multiple of 16 OpenCV searches
    up to 15 more disparities than the census SGM.
    """
    nd = int(math.ceil(ndisp / 16) * 16)
    bs2 = p.block_size * p.block_size
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=nd,
        blockSize=p.block_size,
        P1=p.p1_mult * bs2,
        P2=p.p2_mult * bs2,
        disp12MaxDiff=p.disp12_max_diff,
        preFilterCap=p.pre_filter_cap,
        uniquenessRatio=p.uniqueness,
        speckleWindowSize=p.speckle_window,
        speckleRange=p.speckle_range,
        mode=MODES[p.mode],
    )
    lu = np.clip(left, 0, 255).astype(np.uint8)
    ru = np.clip(right, 0, 255).astype(np.uint8)
    lu = cv2.copyMakeBorder(lu, 0, 0, nd, 0, cv2.BORDER_REPLICATE)
    ru = cv2.copyMakeBorder(ru, 0, 0, nd, 0, cv2.BORDER_REPLICATE)
    raw = matcher.compute(lu, ru)[:, nd:]
    valid = raw >= 0
    disp = raw.astype(np.float32) / 16.0
    return fill_background(disp, valid), valid
