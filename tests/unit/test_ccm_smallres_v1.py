import torch

from microfluidics_chip.stage2_correction.models.ccm_smallres_v1 import CCMSmallResV1
from microfluidics_chip.stage2_correction.trainer import _forward_stage2_output


def test_ccm_smallres_v1_output_shape_range_and_aux():
    torch.manual_seed(1234)
    model = CCMSmallResV1(
        signal_channels=3,
        ref_channels=9,
        out_channels=3,
        sm_scale=0.1,
        sb_scale=0.05,
        delta_small_scale=0.10,
    )
    x = torch.rand(4, 3, 64, 64)
    r = torch.rand(4, 9, 64, 64)
    pred, aux = model(x, r)

    assert pred.shape == x.shape
    assert float(pred.min()) >= 0.0
    assert float(pred.max()) <= 1.0

    assert isinstance(aux, dict)
    for key in ("ccm_m", "ccm_b", "ccm_m_dist_fro", "ccm_b_norm", "pred_ccm", "delta_small"):
        assert key in aux
    assert aux["ccm_m"].shape == (4, 3, 3)
    assert aux["ccm_b"].shape == (4, 3)
    assert aux["pred_ccm"].shape == x.shape
    assert aux["delta_small"].shape == x.shape


def test_ccm_smallres_delta_small_is_bounded():
    torch.manual_seed(99)
    scale = 0.10
    model = CCMSmallResV1(delta_small_scale=scale)
    x = torch.rand(2, 3, 48, 48)
    r = torch.rand(2, 9, 48, 48)
    _, aux = model(x, r)
    d = aux["delta_small"]
    assert float(d.abs().max()) <= scale + 1e-6


class _DummyTupleModel(torch.nn.Module):
    def forward(self, signal: torch.Tensor, ref: torch.Tensor):
        pred = torch.clamp(signal + 0.15, 0.0, 1.0)
        delta_small = torch.full_like(signal, 0.03)
        aux = {"delta_small": delta_small}
        return pred, aux


def test_forward_stage2_output_prefers_delta_small_from_aux():
    model = _DummyTupleModel()
    signal = torch.rand(1, 3, 16, 16)
    ref = torch.rand(1, 9, 16, 16)
    pred, delta, _, aux = _forward_stage2_output(
        model=model,
        signal=signal,
        ref=ref,
        model_output_mode="direct",
        context="unit_test",
    )
    assert pred.shape == signal.shape
    assert aux is not None and "delta_small" in aux
    assert torch.allclose(delta, aux["delta_small"], atol=1e-7, rtol=1e-6)

