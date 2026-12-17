import cv2
import numpy as np
import pytest
import torch

from stereobench.datasets import StereoPair
from stereobench.mccnn import INVALID_COST, MCCNNFast, PatchSampler, image_features, mccnn_cost
from stereobench.search import SGBM_REFINE_SPACE, sgbm_configs, sgm_grid, sgm_refine_space
from stereobench.sgbm import SGBMParams, opencv_sgbm

from .test_sgm import shifted_pair, textured


def _box_scene(h=80, w=160, d_bg=4, d_fg=12):
    """Background at d_bg with a textured box at d_fg, built so that left (y, x) matches right (y, x - d)."""
    base = textured(h, w + 40, 5)
    d = np.full((h, w), d_bg, np.int64)
    d[20:60, 70:110] = d_fg
    right = base[:, 20 : 20 + w].copy()
    xs = np.arange(w)[None, :] + 20 - d
    left = np.take_along_axis(base, xs, axis=1).astype(np.float32)
    return left, right


def test_opencv_sgbm_recovers_shift_including_left_border():
    d = 7
    left, right = shifted_pair(h=60, w=160, d=d)
    disp, valid = opencv_sgbm(left * 1.0, right * 1.0, 32, SGBMParams(block_size=5))
    assert np.isfinite(disp).all()
    # the left padding makes SGBM produce values in the first numDisparities columns too
    assert valid[:, d + 3 : 40].mean() > 0.9
    assert (np.abs(disp - d)[:, d + 3 :] < 1.0).mean() > 0.95


@pytest.mark.parametrize("mode,bs", [("hh", 5), ("sgbm", 3)])
def test_opencv_wrapper_equals_plain_opencv_where_defined(mode, bs):
    """Padding only fills the left border: elsewhere the output is the plain OpenCV result.

    The reference call writes the documented constants literally (P1 = 8 bs^2,
    P2 = 32 bs^2), so a wrong penalty scaling or a shifted crop fails here.
    """
    left, right = _box_scene()
    disp, valid = opencv_sgbm(left, right, 32, SGBMParams(block_size=bs, mode=mode))
    ref = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=32,
        blockSize=bs,
        P1=8 * bs * bs,
        P2=32 * bs * bs,
        disp12MaxDiff=1,
        preFilterCap=63,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        mode={"hh": cv2.STEREO_SGBM_MODE_HH, "sgbm": cv2.STEREO_SGBM_MODE_SGBM}[mode],
    )
    raw = ref.compute(left.astype(np.uint8), right.astype(np.uint8))[:, 60:]
    ok = raw >= 0
    assert (valid[:, 60:] == ok).mean() > 0.999
    both = ok & valid[:, 60:]
    assert (disp[:, 60:][both] == raw[both] / 16.0).mean() > 0.999


def test_opencv_zero_disparity_is_valid():
    """OpenCV marks rejected pixels with a negative value; a true disparity of 0 is a valid result."""
    left = textured(60, 160, 3)
    disp, valid = opencv_sgbm(left, left.copy(), 16, SGBMParams())
    assert valid[:, 20:].mean() > 0.95
    assert np.abs(disp[:, 20:]).max() < 0.5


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


def test_mccnn_cost_is_one_minus_cosine_at_x_minus_d():
    """C[y, x, d] compares the left feature at x with the right feature at x - d."""
    torch.manual_seed(0)
    m = MCCNNFast().eval()
    left, right = shifted_pair(h=30, w=50, d=4)
    cpu = torch.device("cpu")
    C = mccnn_cost(m, left, right, 8, cpu)
    fl, fr = image_features(m, left, cpu), image_features(m, right, cpu)
    for y, x, d in [(3, 10, 1), (15, 20, 4), (7, 49, 7), (20, 5, 5), (12, 30, 7), (28, 7, 7)]:
        expected = 1.0 - float((fl[:, y, x] * fr[:, y, x - d]).sum())
        assert abs(C[y, x, d] - expected) < 1e-5
    for d in range(1, 8):  # every disparity of the volume, on one row
        expected = 1.0 - np.asarray((fl[:, 15, 10:] * fr[:, 15, 10 - d : 50 - d]).sum(0))
        assert np.abs(C[15, 10:, d] - expected).max() < 1e-5
    # the true shift is the cost minimum on most pixels even with random weights
    assert (C[:, 12:].argmin(2) == 4).mean() > 0.5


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
def test_mccnn_patch_size_is_the_receptive_field(n_layers):
    """``patch`` (used by the sampler and the image padding) is exactly what the convolutions consume."""
    m = MCCNNFast(n_layers=n_layers)
    assert m.net(torch.zeros(1, 1, m.patch, m.patch)).shape[-2:] == (1, 1)
    with pytest.raises(RuntimeError):
        m.net(torch.zeros(1, 1, m.patch - 1, m.patch - 1))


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
    assert disp.shape == (45, 70) and np.isfinite(disp).all()


class _L1Cost(torch.nn.Module):
    def forward(self, vol: torch.Tensor) -> torch.Tensor:
        return 100.0 * vol.abs().sum(1, keepdim=True)


class _Zero(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x[:, :1])


def test_tinynet_cost_volume_and_soft_argmin_geometry():
    """With exact 1/8-resolution features, an L1 cost and no refinement, a 16 px shift comes out as 16.

    This pins the cost-volume indexing (left x against right x - d), the sign
    of the soft-argmin and the x8 scaling back to full-resolution pixels.
    """
    from stereobench.tinynet import TinyStereoNet, predict

    net = TinyStereoNet().eval()
    net.features = torch.nn.PixelUnshuffle(8)  # 64 channels, an integer shift stays exact at 1/8
    net.filter = _L1Cost()
    net.refine = _Zero()
    left, right = shifted_pair(h=64, w=512, d=16)
    disp = predict(net, left, right, torch.device("cpu"))
    # from column 200 on (1/8 column 25) all 24 disparity levels are inside the image
    assert abs(float(np.median(disp[:, 200:])) - 16.0) <= 0.5


def test_tinynet_loss_ignores_pixels_without_usable_ground_truth():
    """nan ground truth and disparities at or beyond the cost-volume range add nothing to the loss."""
    from stereobench.tinynet import MAX_DISP, masked_loss

    G = torch.tensor([[[10.0, float("nan"), float(MAX_DISP), 250.0]]])
    coarse = torch.tensor([[[12.0, 500.0, 0.0, 0.0]]])
    refined = torch.tensor([[[10.5, -500.0, 0.0, 0.0]]])
    # one valid pixel: smooth-L1 of 2.0 is 1.5, of 0.5 is 0.125
    assert float(masked_loss(coarse, refined, G)) == pytest.approx(1.625)
    just_inside = torch.tensor([[[10.0, float(MAX_DISP) - 0.5]]])
    assert (
        float(
            masked_loss(torch.tensor([[[10.0, 0.0]]]), torch.tensor([[[10.0, 0.0]]]), just_inside)
        )
        > 100
    )
    none = torch.full((1, 1, 4), float("nan"))
    loss = masked_loss(coarse, refined.requires_grad_(), none)
    assert loss.requires_grad and float(loss.detach()) == 0.0  # still differentiable


def test_tinynet_predict_calls_the_network_and_returns_its_refined_output():
    """predict must run the network at the training range and crop the padding off its refined output."""
    from stereobench.tinynet import MAX_DISP, predict

    seen = {}

    class Stub(torch.nn.Module):
        def forward(self, lt, rt, max_disp):
            seen["shape"], seen["max_disp"] = tuple(lt.shape), max_disp
            h, w = lt.shape[-2:]
            coarse = torch.full((1, h, w), -1.0)
            ref = torch.arange(h * w, dtype=torch.float32).reshape(1, h, w)
            return coarse, ref

    left, right = shifted_pair(h=45, w=70, d=4)
    out = predict(Stub(), left, right, torch.device("cpu"))
    assert seen["max_disp"] == MAX_DISP and seen["shape"][0] == 1
    assert (
        out.shape == (45, 70) and out[0, 0] == 0.0 and out[1, 0] == seen["shape"][-1]
    )  # padded width, cropped output
    assert (out >= 0).all()  # the coarse output (-1) is not the one returned


def test_mccnn_left_padding_replicates_the_first_column():
    """With pad=k the features gain k columns on the left; away from the border they are unchanged."""
    torch.manual_seed(0)
    m = MCCNNFast().eval()
    left, right = shifted_pair(h=30, w=50, d=4)
    cpu, k, r = torch.device("cpu"), 12, MCCNNFast().radius
    f, fp = image_features(m, left, cpu), image_features(m, left, cpu, pad=k)
    assert fp.shape == (f.shape[0], 30, 50 + k)
    assert torch.allclose(fp[:, :, k + r :], f[:, :, r:], atol=1e-5)
    assert torch.allclose(fp[:, :, : k - r], fp[:, :, :1].expand(-1, -1, k - r), atol=1e-5)
    C = mccnn_cost(m, left, right, 8, cpu, pad=k)
    assert C.shape == (30, 50 + k, 8) and np.all(C[:, k:] <= 2.0 + 1e-5)
