import torch

from microfluidics_chip.stage2_correction.models.ccm_smallres_v2 import CCMSmallResV2


def test_ccm_smallres_v2_output_shape_range_and_aux():
    torch.manual_seed(7)
    model = CCMSmallResV2(
        signal_channels=3,
        ref_channels=9,
        out_channels=3,
        delta_small_scale=0.10,
        g_guardrail_floor=0.02,
        g_guardrail_drop_max=0.05,
        g_guardrail_enabled=True,
    )
    x = torch.rand(3, 3, 48, 48)
    r = torch.rand(3, 9, 48, 48)
    pred, aux = model(x, r)

    assert pred.shape == x.shape
    assert float(pred.min()) >= 0.0
    assert float(pred.max()) <= 1.0

    for key in (
        "ccm_m",
        "ccm_b",
        "ccm_m_dist_fro",
        "ccm_b_norm",
        "pred_ccm",
        "delta_small",
        "pred_pre_guard",
        "g_guardrail_lower",
        "g_guardrail_applied_mask",
        "g_guardrail_applied_frac",
        "g_guardrail_applied_count",
    ):
        assert key in aux


def test_ccm_smallres_v2_guardrail_enforces_g_lower_bound():
    torch.manual_seed(42)
    floor = 0.02
    drop_max = 0.05
    model = CCMSmallResV2(
        delta_small_scale=0.10,
        g_guardrail_floor=floor,
        g_guardrail_drop_max=drop_max,
        g_guardrail_enabled=True,
    )
    x = torch.rand(2, 3, 32, 32)
    r = torch.rand(2, 9, 32, 32)
    pred, aux = model(x, r)

    pred_ccm_g = aux["pred_ccm"][:, 1:2, :, :]
    pred_final_g = pred[:, 1:2, :, :]
    lower = torch.maximum(pred_ccm_g - drop_max, torch.full_like(pred_ccm_g, floor))
    assert torch.all(pred_final_g >= (lower - 1e-6))

