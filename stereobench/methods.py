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


CLASSICAL_KEYS = ["sgbm_default", "sgbm", "census_wta", "census_sgm4", "census_sgm"]
WEIGHT_FILE = {"mccnn_wta": "mccnn.pt", "mccnn_sgm": "mccnn.pt", "tinynet": "tinynet.pt"}
ALL_KEYS = CLASSICAL_KEYS + list(WEIGHT_FILE)
# search result each method needs: results/params/<name>.json
PARAM_FILE = {
    "sgbm": "sgbm",
    "census_wta": "sgm",
    "census_sgm4": "sgm4",
    "census_sgm": "sgm",
    "mccnn_wta": "mccnn",
    "mccnn_sgm": "mccnn",
}


def _load_params(results: Path, wanted: list[str]) -> dict[str, dict]:
    """The searched parameters the wanted methods need; stops if a file is missing."""
    names = sorted({PARAM_FILE[k] for k in wanted if k in PARAM_FILE})
    files = {n: results / "params" / f"{n}.json" for n in names}
    missing = sorted(str(f) for f in files.values() if not f.exists())
    if missing:
        raise SystemExit(
            f"search result(s) missing: {missing}. Run `make search` (and `make train` for "
            "mccnn.json), or restore the committed results/params/ folder."
        )
    return {n: json.loads(f.read_text())["params"] for n, f in files.items()}


def build_methods(
    results: Path, weights_dir: Path, only: list[str] | None = None, allow_missing: bool = False
) -> list[Method]:
    """The methods named in ``only`` (default: all eight), with the parameters found by
    ``stereobench.search``.

    Stops with a clear message when a wanted learned method has no weight
    file, so that an evaluation can never silently write results for fewer
    methods than asked for. ``allow_missing`` turns that into a warning and
    skips those methods. A missing search result in ``results/params/`` always
    stops the run: no method is silently scored with default parameters.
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

    params = _load_params(results, wanted)

    methods = [
        Method(
            "sgbm_default",
            "OpenCV SGBM (untuned)",
            lambda p: opencv_sgbm(p.left, p.right, p.ndisp, SGBMParams())[0],
        )
    ]
    if "sgbm" in params:
        sgbm_p = SGBMParams(**params["sgbm"])
        methods.append(
            Method(
                "sgbm",
                "OpenCV SGBM",
                lambda p: opencv_sgbm(p.left, p.right, p.ndisp, sgbm_p)[0],
                info=sgbm_p.to_dict(),
            )
        )
    if "sgm" in params:
        sgm_p = SGMParams(**params["sgm"])
        census_wta_p = SGMParams(**{**sgm_p.to_dict(), "paths": 0})
        methods.append(
            Method(
                "census_wta",
                "Census WTA",
                lambda p: (
                    sgm_from_cost(census_cost(p.left, p.right, p.ndisp), p.left, census_wta_p).disp
                ),
            )
        )
    if "sgm4" in params:
        sgm4_p = SGMParams(**{**params["sgm4"], "paths": 4})
        methods.append(
            Method(
                "census_sgm4",
                "Census SGM (4 paths)",
                lambda p: sgm_from_cost(census_cost(p.left, p.right, p.ndisp), p.left, sgm4_p).disp,
                info=sgm4_p.to_dict(),
            )
        )
    if "sgm" in params:
        methods.append(
            Method(
                "census_sgm",
                "Census SGM (8 paths)",
                lambda p: sgm_from_cost(census_cost(p.left, p.right, p.ndisp), p.left, sgm_p).disp,
                info=sgm_p.to_dict(),
            )
        )

    mccnn_w = weights_dir / "mccnn.pt"
    if {"mccnn_wta", "mccnn_sgm"} & set(wanted):
        from .mccnn import load_model, mccnn_cost

        model, device = load_model(mccnn_w)
        mc_p = SGMParams(**params["mccnn"])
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
