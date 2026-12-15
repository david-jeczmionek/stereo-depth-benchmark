"""The compared methods behind one interface: ``method(pair) -> dense disparity``.

Every method gets grayscale images and the scene's disparity range, and
returns a disparity for every pixel (rejected pixels are filled by background
interpolation), so all are scored on exactly the same pixels.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .datasets import StereoPair
from .sgbm import SGBMParams, opencv_sgbm
from .sgm import SGMParams, census_cost, sgm_from_cost


@dataclass
class Method:
    """A named stereo method: ``fn`` maps a pair to a dense disparity map in pixels."""

    key: str
    label: str
    fn: Callable[[StereoPair], np.ndarray]
    device: object = None  # torch device to synchronise before timing
    info: dict = field(default_factory=dict)

    def __call__(self, pair: StereoPair) -> np.ndarray:
        return self.fn(pair)


def _params(results: Path, name: str) -> dict | None:
    p = results / "params" / f"{name}.json"
    return json.loads(p.read_text())["params"] if p.exists() else None


CLASSICAL_KEYS = ["sgbm_default", "sgbm", "census_wta", "census_sgm4", "census_sgm"]
WEIGHT_FILE = {"mccnn_wta": "mccnn.pt", "mccnn_sgm": "mccnn.pt", "tinynet": "tinynet.pt"}
ALL_KEYS = CLASSICAL_KEYS + list(WEIGHT_FILE)


def build_methods(
    results: Path, weights_dir: Path, only: list[str] | None = None, allow_missing: bool = False
) -> list[Method]:
    """The methods named in ``only`` (default: all eight), with the parameters found by
    ``stereobench.search``.

    Stops with a clear message when a wanted learned method has no weight
    file, so that an evaluation can never silently write results for fewer
    methods than asked for. ``allow_missing`` turns that into a warning and
    skips those methods. Missing search results fall back to defaults so the
    code still runs, but ``make all`` always runs the search first.
    """
    wanted = list(only) if only else ALL_KEYS
    unknown = [k for k in wanted if k not in ALL_KEYS]
    if unknown:
        raise SystemExit(f"unknown method keys {unknown}; known: {ALL_KEYS}")
    missing = {
        k: weights_dir / WEIGHT_FILE[k]
        for k in wanted
        if k in WEIGHT_FILE and not (weights_dir / WEIGHT_FILE[k]).exists()
    }
    if missing:
        files = sorted({str(f) for f in missing.values()})
        msg = (
            f"weight file(s) missing: {files}, needed by {sorted(missing)}. "
            "Run `make train`, or restore the committed weights/ folder."
        )
        if not allow_missing:
            raise SystemExit(msg + " Pass --allow-missing to evaluate without these methods.")
        print(f"WARNING: {msg} Skipping these methods.", file=sys.stderr, flush=True)
        wanted = [k for k in wanted if k not in missing]
    if not wanted:
        raise SystemExit("no method left to evaluate")

    sgbm_p = SGBMParams(**(_params(results, "sgbm") or {}))
    sgm_p = SGMParams(**(_params(results, "sgm") or {}))
    sgm4_p = SGMParams(**{**sgm_p.to_dict(), "paths": 4})
    census_wta_p = SGMParams(**{**sgm_p.to_dict(), "paths": 0})

    methods = [
        Method(
            "sgbm_default",
            "OpenCV SGBM (untuned)",
            lambda p: opencv_sgbm(p.left, p.right, p.ndisp, SGBMParams())[0],
        ),
        Method(
            "sgbm",
            "OpenCV SGBM",
            lambda p: opencv_sgbm(p.left, p.right, p.ndisp, sgbm_p)[0],
            info=sgbm_p.to_dict(),
        ),
        Method(
            "census_wta",
            "Census WTA",
            lambda p: (
                sgm_from_cost(census_cost(p.left, p.right, p.ndisp), p.left, census_wta_p).disp
            ),
        ),
        Method(
            "census_sgm4",
            "Census SGM (4 paths)",
            lambda p: sgm_from_cost(census_cost(p.left, p.right, p.ndisp), p.left, sgm4_p).disp,
            info=sgm4_p.to_dict(),
        ),
        Method(
            "census_sgm",
            "Census SGM (8 paths)",
            lambda p: sgm_from_cost(census_cost(p.left, p.right, p.ndisp), p.left, sgm_p).disp,
            info=sgm_p.to_dict(),
        ),
    ]

    mccnn_w = weights_dir / "mccnn.pt"
    if {"mccnn_wta", "mccnn_sgm"} & set(wanted):
        from .mccnn import load_model, mccnn_cost

        model, device = load_model(mccnn_w)
        mc_p = SGMParams(**(_params(results, "mccnn") or {"P1": 0.3, "P2": 4.0}))
        mc_wta_p = SGMParams(**{**mc_p.to_dict(), "paths": 0})
        methods += [
            Method(
                "mccnn_wta",
                "MC-CNN WTA",
                lambda p: (
                    sgm_from_cost(
                        mccnn_cost(model, p.left, p.right, p.ndisp, device), p.left, mc_wta_p
                    ).disp
                ),
                device=device,
            ),
            Method(
                "mccnn_sgm",
                "MC-CNN + SGM",
                lambda p: (
                    sgm_from_cost(
                        mccnn_cost(model, p.left, p.right, p.ndisp, device), p.left, mc_p
                    ).disp
                ),
                device=device,
                info=mc_p.to_dict(),
            ),
        ]

    tiny_w = weights_dir / "tinynet.pt"
    if "tinynet" in wanted:
        from .tinynet import load_tinynet, predict

        net, device = load_tinynet(tiny_w)
        methods.append(
            Method(
                "tinynet",
                "TinyStereoNet (end-to-end)",
                lambda p: predict(net, p.left, p.right, device),
                device=device,
            )
        )

    return [m for m in methods if m.key in wanted]
