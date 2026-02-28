import torch

from microfluidics_chip.stage2_correction.models.ccm_affine_v1 import CCMAffineV1


def test_ccm_affine_v1_output_shape_range_and_aux():
    torch.manual_seed(123)
    model = CCMAffineV1(signal_channels=3, ref_channels=9, out_channels=3, sm_scale=0.1, sb_scale=0.05)
    x = torch.rand(4, 3, 64, 64)
    r = torch.rand(4, 9, 64, 64)
    pred, aux = model(x, r)

    assert pred.shape == x.shape
    assert float(pred.min()) >= 0.0
    assert float(pred.max()) <= 1.0

    assert isinstance(aux, dict)
    assert "ccm_m" in aux and "ccm_b" in aux
    assert aux["ccm_m"].shape == (4, 3, 3)
    assert aux["ccm_b"].shape == (4, 3)
    assert aux["ccm_m_dist_fro"].shape == (4,)
    assert aux["ccm_b_norm"].shape == (4,)


def test_ccm_affine_v1_identity_neighborhood_init():
    torch.manual_seed(7)
    model = CCMAffineV1(signal_channels=3, ref_channels=9, out_channels=3, sm_scale=0.1, sb_scale=0.05)
    x = torch.rand(2, 3, 32, 32)
    r = torch.rand(2, 9, 32, 32)
    pred, aux = model(x, r)

    diff = (pred - x).abs().mean().item()
    assert diff < 0.05
    assert float(aux["ccm_m_dist_fro"].mean()) < 0.1
    assert float(aux["ccm_b_norm"].mean()) < 0.05
