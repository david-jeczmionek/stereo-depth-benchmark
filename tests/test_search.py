"""Parameter search: the selection logic and which split each search may read."""

from dataclasses import asdict, dataclass

import numpy as np
import pytest
import torch

from stereobench import search as se
from stereobench.datasets import StereoPair
from stereobench.sgbm import SGBMParams
from stereobench.sgm import SGMParams

from .test_sgm import shifted_pair


@dataclass
class Toy:
    a: int = 0
    b: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _toy_pair() -> StereoPair:
    gt = np.full((4, 20), 5.0, np.float32)
    mask = np.ones(gt.shape, bool)
    return StereoPair("toy", "mb2014", "toy", gt, gt, gt, mask, mask, 16)


def _toy_run(p: StereoPair, cfg: Toy) -> np.ndarray:
    """bad-2.0 = 5 % per unit of distance from the optimum (a, b) = (3, 2)."""
    pred = p.gt.copy()
    pred[:, : abs(cfg.a - 3) + abs(cfg.b - 2)] += 5.0
    return pred


def test_best_is_the_lowest_score_and_descent_never_gets_worse():
    s = se.Search([_toy_pair()], _toy_run, Toy)
    s.stage([Toy(0, 0), Toy(5, 5), Toy(1, 0)], "grid")
    best, score = s.best()
    assert (best.a, best.b) == (1, 0) and score == pytest.approx(20.0)
    accepted = []
    orig = s.score

    def spy(cfg, stage):
        v = orig(cfg, stage)
        accepted.append(v)
        return v

    s.score = spy
    s.coordinate_descent({"a": [0, 1, 2, 3, 4, 5], "b": [0, 1, 2, 3]}, lambda c: True)
    best, score = s.best()
    assert (best.a, best.b) == (3, 2) and score == pytest.approx(0.0)
    # a worse candidate (a = 4, 5 after a = 3) is scored but not taken as the new starting point:
    # the b sweep then starts from a = 3, so (3, 0) is evaluated and (5, 0) + b steps are not
    keys = {(r["a"], r["b"]) for r in s.rows}
    assert (3, 1) in keys and (5, 1) not in keys and (4, 1) not in keys
    assert all(r["mean_bad2_noc"] >= score for r in s.rows)


def test_descent_skips_invalid_candidates_and_stops_without_gain():
    s = se.Search([_toy_pair()], _toy_run, Toy)
    s.stage([Toy(0, 0)], "grid")
    s.coordinate_descent({"a": [1, 2, 3]}, lambda c: c.a != 3, max_rounds=3)
    best, _ = s.best()
    assert best.a == 2  # 3 is the optimum but not allowed
    assert {r["stage"] for r in s.rows} <= {
        "grid",
        "refine1",
        "refine2",
    }  # round 2 finds nothing and ends the search


def _tiny_pair() -> StereoPair:
    left, right = shifted_pair(h=40, w=96, d=5)
    gt = np.full(left.shape, 5.0, np.float32)
    mask = np.ones(left.shape, bool)
    return StereoPair("syn", "mb2014", "syn", left, right, gt, mask, mask, 16)


@pytest.mark.parametrize(
    "which,split", [("sgbm", "trainval"), ("sgm", "trainval"), ("mccnn", "val")]
)
def test_searches_never_read_the_test_split(which, split, tmp_path, monkeypatch):
    asked = []

    def fake_load(data, name, extra=False):
        asked.append(name)
        return [_tiny_pair()]

    monkeypatch.setattr(se, "load_split", fake_load)
    monkeypatch.setattr(se, "sgbm_configs", lambda n: [SGBMParams()])
    monkeypatch.setattr(se, "sgm_grid", lambda scale=1.0: [SGMParams(P1=8 * scale, P2=64 * scale)])
    monkeypatch.setattr(se, "sgm_refine_space", lambda scale=1.0: {})
    monkeypatch.setattr(se, "SGBM_REFINE_SPACE", {})
    weights = tmp_path / "mccnn.pt"
    if which == "mccnn":
        from stereobench.mccnn import MCCNNFast

        torch.manual_seed(0)
        torch.save(
            {"arch": {"n_layers": 5, "features": 64}, "state_dict": MCCNNFast().state_dict()},
            weights,
        )
    se.main(
        [
            which,
            "--data",
            str(tmp_path),
            "--results",
            str(tmp_path / "res"),
            "--weights",
            str(weights),
        ]
    )
    assert asked == [split]
    assert (tmp_path / "res" / "params" / f"{which}.json").exists()


def test_training_reads_train_and_val_only(tmp_path, monkeypatch):
    """Both training scripts fit on ``train`` and pick checkpoints on ``val``."""
    from stereobench import mccnn, tinynet

    for mod in (mccnn, tinynet):
        asked = []

        class Stop(Exception):
            pass

        def fake_load(data, name, extra=False, _asked=asked, _stop=Stop):
            _asked.append(name)
            if len(_asked) == 2:
                raise _stop  # both splits are loaded before any training starts
            return [_tiny_pair()]

        monkeypatch.setattr(mod, "load_split", fake_load)
        with pytest.raises(Stop):
            mod.train(tmp_path, tmp_path / "w.pt", tmp_path / "log.csv")
        assert asked == ["train", "val"]
