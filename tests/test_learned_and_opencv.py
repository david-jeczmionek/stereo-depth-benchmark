import numpy as np
import pytest
import torch

from stereobench.datasets import StereoPair
from stereobench.mccnn import INVALID_COST, MCCNNFast, PatchSampler, mccnn_cost
from stereobench.sgbm import SGBMParams, opencv_sgbm
from stereobench.search import SGBM_REFINE_SPACE, sgbm_configs, sgm_grid, sgm_refine_space

from .test_sgm import shifted_pair


def test_opencv_sgbm_recovers_shift_including_left_border():
    d = 7
    left, right = shifted_pair(h=60, w=160, d=d)
    disp, valid = opencv_sgbm(left * 1.0, right * 1.0, 32, SGBMParams(block_size=5))
    assert np.isfinite(disp).all()
    # the left padding makes SGBM produce values in the first numDisparities columns too
    assert valid[:, d + 3 : 40].mean() > 0.9
    assert (np.abs(disp - d)[:, d + 3 :] < 1.0).mean() > 0.95


def test_search_spaces_are_valid():
    cfgs = sgbm_configs(20, seed=0)
    assert len(cfgs) == 20
    assert len({tuple(c.to_dict().items()) for c in cfgs}) == 20
    assert all(c.p1_mult < c.p2_mult for c in cfgs)
    g = sgm_grid()
    assert all(c.P1 < c.P2 for c in g) and len(g) == 18
    assert set(sgm_refine_space()) <= set(g[0].to_dict())
    assert set(SGBM_REFINE_SPACE) <= set(cfgs[0].to_dict())


def test_mccnn_features_unit_norm_and_patch_size():
    torch.manual_seed(0)
    m = MCCNNFast()
    x = torch.randn(4, 1, m.patch, m.patch)
    f = m(x)
    assert f.shape == (4, 64, 1, 1)
    assert torch.allclose(f.flatten(1).norm(dim=1), torch.ones(4), atol=1e-5)


def test_mccnn_cost_volume_shape_and_invalid_region():
    torch.manual_seed(0)
    m = MCCNNFast().eval()
    left, right = shifted_pair(h=30, w=50, d=4)
    C = mccnn_cost(m, left, right, 8, torch.device("cpu"))
    assert C.shape == (30, 50, 8)
    assert np.all(C[:, 2, 3:] == INVALID_COST)  # x - d < 0
    assert C[:, 10:, :].min() >= -1e-5 and C.max() <= INVALID_COST + 1e-5
    # identical images: zero cost at d = 0
    C0 = mccnn_cost(m, left, left, 2, torch.device("cpu"))
    assert np.abs(C0[:, :, 0]).max() < 1e-5


def test_patch_sampler_positive_is_the_true_match():
    """Integer constant disparity, no positive jitter: ref and positive show the same pixels.

    Left and right images are normalised separately, so the patches agree up
    to a global gain/offset; compare them after per-patch standardisation.
    """
    d = 5
    left, right = shifted_pair(h=40, w=80, d=d)
    gt = np.full(left.shape, float(d), np.float32)
    mask = np.zeros(left.shape, bool)
    mask[:, 20:-6] = True  # keep patches clear of the left/right border, where padding differs
    pair = StereoPair("syn", "mb2014", "syn", left, right, gt, mask, mask, 16)
    s = PatchSampler([pair], 11, torch.device("cpu"), pos=0.0, neg=(2.0, 4.0))
    ref, pos, neg = s.batch(256)
    assert ref.shape == (256, 1, 11, 11)

    def z(p):
        p = p.flatten(1)
        return (p - p.mean(1, keepdim=True)) / p.std(1, keepdim=True)

    assert torch.allclose(z(ref), z(pos), atol=1e-4)
    assert (z(ref) - z(neg)).abs().mean(1).min() > 0.1


@pytest.mark.parametrize("n_layers", [4, 5])
def test_mccnn_patch_size_follows_depth(n_layers):
    assert MCCNNFast(n_layers=n_layers).patch == 2 * n_layers + 1


def test_conv3d_via_2d_matches_conv3d():
    """The three-2D-convolution module is an exact 3x3x3 convolution with zero padding."""
    from stereobench.tinynet import Conv3dVia2d

    torch.manual_seed(0)
    m = Conv3dVia2d(4, 5)
    ref = torch.nn.Conv3d(4, 5, 3, padding=1)
    with torch.no_grad():
        ref.weight.copy_(torch.stack([t.weight for t in m.taps], dim=2))
        ref.bias.copy_(m.taps[1].bias)
    x = torch.randn(2, 4, 6, 7, 9)
    assert torch.allclose(m(x), ref(x), atol=1e-5)


def test_tinynet_predict_full_resolution_output():
    from stereobench.tinynet import TinyStereoNet, predict

    torch.manual_seed(0)
    net = TinyStereoNet().eval()
    left, right = shifted_pair(h=45, w=70, d=4)
    disp = predict(net, left, right, torch.device("cpu"))
    assert disp.shape == (45, 70) and np.isfinite(disp).all() and (disp >= 0).all()
