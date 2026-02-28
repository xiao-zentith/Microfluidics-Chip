import torch
import torch.nn.functional as F

from microfluidics_chip.stage2_correction.losses import (
    ROIWeightedLoss,
    Stage2CompositeLoss,
    pseudo_ratio_loss,
    resolve_ratio_mask_effective,
)
from microfluidics_chip.stage2_correction.roi_utils import build_circular_roi_mask_torch


def _legacy_baseline_reference(
    pred: torch.Tensor,
    target: torch.Tensor,
    roi_radius: int,
    edge_weight: float,
    lambda_cos: float,
):
    h, w = int(pred.shape[-2]), int(pred.shape[-1])
    roi = build_circular_roi_mask_torch(
        height=h,
        width=w,
        radius=int(roi_radius),
        device=pred.device,
        dtype=pred.dtype,
    )
    weight_map = roi + (1.0 - roi) * float(edge_weight)
    mse = torch.mean(weight_map * (pred - target) ** 2)
    cos = 1.0 - F.cosine_similarity(pred, target, dim=1, eps=1e-8).mean()
    total = mse + float(lambda_cos) * cos
    return total, mse, cos


def test_legacy_vs_composite_baseline_forward_equal():
    torch.manual_seed(123)
    pred = torch.rand(2, 3, 80, 80)
    gt = torch.rand(2, 3, 80, 80)
    roi_radius = 20
    edge_weight = 0.3
    lambda_cos = 0.2

    total_ref, mse_ref, cos_ref = _legacy_baseline_reference(
        pred=pred,
        target=gt,
        roi_radius=roi_radius,
        edge_weight=edge_weight,
        lambda_cos=lambda_cos,
    )

    comp_loss = Stage2CompositeLoss(
        roi_radius=roi_radius,
        edge_weight=edge_weight,
        lambda_cos=lambda_cos,
        lambda_ratio=0.0,
        lambda_logratio=0.0,
        ratio_eps=1e-4,
        ratio_weight_mode="none",
        ratio_gamma=1.0,
        use_roi_mask=True,
        ratio_valid_min_g=0.02,
        cosine_scope="full",
    )
    total_comp, comp = comp_loss(pred, gt)

    legacy = ROIWeightedLoss(
        roi_radius=roi_radius,
        edge_weight=edge_weight,
        lambda_cos=lambda_cos,
    )
    total_legacy, mse_legacy, cos_legacy = legacy(pred, gt)

    assert torch.allclose(total_comp, total_ref, atol=1e-7, rtol=1e-6)
    assert torch.allclose(comp["mse"], mse_ref, atol=1e-7, rtol=1e-6)
    assert torch.allclose(comp["cos"], cos_ref, atol=1e-7, rtol=1e-6)

    assert torch.allclose(total_legacy, total_ref, atol=1e-7, rtol=1e-6)
    assert torch.allclose(mse_legacy, mse_ref, atol=1e-7, rtol=1e-6)
    assert torch.allclose(cos_legacy, cos_ref, atol=1e-7, rtol=1e-6)


def test_pseudoratio_gt_product_norm_finite():
    pred = torch.zeros(1, 3, 8, 8)
    gt = torch.zeros(1, 3, 8, 8)
    gt[:, 0] = 0.2
    gt[:, 1] = 0.0

    loss_fn = Stage2CompositeLoss(
        lambda_cos=0.0,
        lambda_ratio=0.01,
        lambda_logratio=0.0,
        ratio_eps=1e-4,
        ratio_weight_mode="none",
        ratio_valid_min_g=0.0,  # keep all pixels valid for this test
        use_roi_mask=False,
    )
    total, comp = loss_fn(pred, gt)
    assert torch.isfinite(total)
    assert torch.isfinite(comp["pseudoratio"])


def test_ratio_logratio_valid_gate_fraction():
    pred = torch.rand(1, 3, 4, 4)
    gt = torch.zeros(1, 3, 4, 4)
    gt[:, 0] = 0.3
    gt[:, 1, :2, :] = 0.03  # valid half
    gt[:, 1, 2:, :] = 0.01  # invalid half

    loss_fn = Stage2CompositeLoss(
        lambda_cos=0.0,
        lambda_ratio=0.01,
        lambda_logratio=0.01,
        ratio_eps=1e-4,
        ratio_weight_mode="none",
        ratio_valid_min_g=0.02,
        use_roi_mask=False,
    )
    _, comp = loss_fn(pred, gt)

    assert abs(float(comp["ratio_valid_fraction"]) - 0.5) < 1e-6
    assert abs(float(comp["logratio_valid_fraction"]) - 0.5) < 1e-6


def test_ratio_logratio_no_valid_pixels_returns_zero_and_fraction_zero():
    pred = torch.rand(1, 3, 6, 6)
    gt = torch.zeros(1, 3, 6, 6)
    gt[:, 0] = 0.3
    gt[:, 1] = 0.005  # all invalid for threshold 0.02

    loss_fn = Stage2CompositeLoss(
        lambda_cos=0.0,
        lambda_ratio=0.05,
        lambda_logratio=0.05,
        ratio_eps=1e-4,
        ratio_weight_mode="none",
        ratio_valid_min_g=0.02,
        use_roi_mask=False,
    )
    _, comp = loss_fn(pred, gt)

    assert abs(float(comp["pseudoratio"])) < 1e-12
    assert abs(float(comp["logratio"])) < 1e-12
    assert abs(float(comp["ratio_valid_fraction"])) < 1e-12
    assert abs(float(comp["logratio_valid_fraction"])) < 1e-12


def test_ratio_mask_auto_resolution_locked():
    assert resolve_ratio_mask_effective("auto", use_roi_mask=True) == "roi"
    assert resolve_ratio_mask_effective("auto", use_roi_mask=False) == "full"
    assert resolve_ratio_mask_effective("roi", use_roi_mask=False) == "roi"


def test_pseudoratio_legacy_branch_no_extra_denom_clamp():
    torch.manual_seed(7)
    pred = torch.rand(2, 3, 10, 10)
    gt = torch.rand(2, 3, 10, 10)
    roi = build_circular_roi_mask_torch(
        height=10,
        width=10,
        radius=3,
        device=pred.device,
        dtype=pred.dtype,
    )
    ratio_eps = 1e-4
    loss_new, _ = pseudo_ratio_loss(
        pred=pred,
        target=gt,
        roi_mask_1x1hw=roi,
        ratio_eps=ratio_eps,
        ratio_weight_mode="none",
        ratio_gamma=1.0,
        ratio_mask_effective="roi",
        ratio_brightness_g_min=0.02,
        ratio_valid_min_g=0.02,
        ratio_denom_min=None,
    )

    base = roi.expand(pred.shape[0], 1, 10, 10)
    valid = (gt[:, 1:2] >= 0.02).to(dtype=pred.dtype)
    eff = base * valid
    err = pred[:, 0:1] * gt[:, 1:2] - gt[:, 0:1] * pred[:, 1:2]
    gt_prod_legacy = gt[:, 0:1] * gt[:, 1:2] + ratio_eps
    ref = ((err * err) / gt_prod_legacy * eff).sum() / torch.clamp(eff.sum(), min=ratio_eps)
    assert torch.allclose(loss_new, ref, atol=1e-7, rtol=1e-6)


def test_pseudoratio_denom_min_only_applies_when_explicit():
    pred = torch.zeros(1, 3, 8, 8)
    gt = torch.zeros(1, 3, 8, 8)
    gt[:, 0] = 0.05
    gt[:, 1] = 0.01
    pred[:, 0] = 0.25
    pred[:, 1] = 0.12
    roi = build_circular_roi_mask_torch(height=8, width=8, radius=3, device=pred.device, dtype=pred.dtype)

    loss_no_clamp, _ = pseudo_ratio_loss(
        pred=pred,
        target=gt,
        roi_mask_1x1hw=roi,
        ratio_eps=1e-4,
        ratio_weight_mode="none",
        ratio_gamma=1.0,
        ratio_mask_effective="roi",
        ratio_brightness_g_min=0.02,
        ratio_valid_min_g=0.0,
        ratio_denom_min=None,
    )
    loss_clamp, _ = pseudo_ratio_loss(
        pred=pred,
        target=gt,
        roi_mask_1x1hw=roi,
        ratio_eps=1e-4,
        ratio_weight_mode="none",
        ratio_gamma=1.0,
        ratio_mask_effective="roi",
        ratio_brightness_g_min=0.02,
        ratio_valid_min_g=0.0,
        ratio_denom_min=1e-2,
    )
    assert torch.isfinite(loss_no_clamp)
    assert torch.isfinite(loss_clamp)
    assert float(loss_clamp) <= float(loss_no_clamp)


def test_roi_mean_ratio_zero_when_pred_equals_gt():
    torch.manual_seed(11)
    gt = torch.rand(3, 3, 16, 16)
    pred = gt.clone()
    loss_fn = Stage2CompositeLoss(
        lambda_cos=0.0,
        lambda_ratio=0.0,
        lambda_logratio=0.0,
        lambda_rgmean=0.05,
        ratio_eps=1e-4,
        use_roi_mask=True,
        ratio_mode="roi_mean",
        ratio_mask_effective="auto",
        ratio_valid_min_g=0.02,
        rgmean_form="log",
    )
    total, comp = loss_fn(pred, gt)
    assert abs(float(comp["rgmean"])) < 1e-12
    assert abs(float(comp["weighted_rgmean"])) < 1e-12
    assert abs(float(total)) < 1e-12


def test_ccm_reg_is_zero_for_identity_and_positive_otherwise():
    torch.manual_seed(19)
    pred = torch.rand(2, 3, 12, 12)
    gt = torch.rand(2, 3, 12, 12)
    eye = torch.eye(3, dtype=pred.dtype).unsqueeze(0).expand(pred.shape[0], 3, 3).clone()
    b0 = torch.zeros((pred.shape[0], 3), dtype=pred.dtype)

    loss_fn = Stage2CompositeLoss(
        lambda_cos=0.0,
        lambda_ratio=0.0,
        lambda_logratio=0.0,
        lambda_rgmean=0.0,
        lambda_delta=0.0,
        lambda_ccm_reg=1.0,
        ccm_reg_alpha_b=1.0,
        use_roi_mask=False,
    )

    total_id, comp_id = loss_fn(pred, gt, aux={"ccm_m": eye, "ccm_b": b0})
    assert abs(float(comp_id["ccm_reg"])) < 1e-12
    assert abs(float(comp_id["weighted_ccm_reg"])) < 1e-12

    m_bad = eye.clone()
    m_bad[:, 0, 0] += 0.2
    b_bad = b0.clone()
    b_bad[:, 1] = 0.1
    total_bad, comp_bad = loss_fn(pred, gt, aux={"ccm_m": m_bad, "ccm_b": b_bad})
    assert float(comp_bad["ccm_reg"]) > 0.0
    assert float(comp_bad["weighted_ccm_reg"]) > 0.0
    assert float(total_bad) > float(total_id)
