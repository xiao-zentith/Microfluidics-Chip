"""
Stage2 loss modules (composable + backward-compatible).

Key points:
- Keep baseline behavior unchanged by default:
  ROI-weighted MSE + full-image RGB cosine.
- Add optional pseudo-ratio and log-ratio losses in ROI.
- Ratio terms support valid gating and diagnostics (valid_fraction).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .roi_utils import build_circular_roi_mask_torch


def _ensure_bchw_pair(pred: torch.Tensor, target: torch.Tensor) -> None:
    if pred.ndim != 4 or target.ndim != 4:
        raise ValueError(f"Expected BCHW tensors, got {pred.shape}, {target.shape}")
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {target.shape}")
    if pred.shape[1] < 2:
        raise ValueError(f"Expected at least 2 channels (R/G), got {pred.shape}")


def _resolve_base_mask(
    pred: torch.Tensor,
    roi_mask_1x1hw: Optional[torch.Tensor],
    use_roi_mask: bool,
) -> torch.Tensor:
    """
    Returns base mask as shape (B,1,H,W), dtype/device aligned to pred.
    """
    b, _, h, w = pred.shape
    if use_roi_mask:
        if roi_mask_1x1hw is None:
            raise ValueError("roi_mask_1x1hw is required when use_roi_mask=True")
        if roi_mask_1x1hw.ndim != 4 or roi_mask_1x1hw.shape[:2] != (1, 1):
            raise ValueError(f"ROI mask must be (1,1,H,W), got {roi_mask_1x1hw.shape}")
        if tuple(roi_mask_1x1hw.shape[-2:]) != (h, w):
            raise ValueError(
                f"ROI mask spatial mismatch: mask={roi_mask_1x1hw.shape[-2:]}, input={(h, w)}"
            )
        base = roi_mask_1x1hw.to(device=pred.device, dtype=pred.dtype)
    else:
        base = torch.ones((1, 1, h, w), device=pred.device, dtype=pred.dtype)
    return base.expand(b, 1, h, w)


def roi_weighted_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    roi_mask_1x1hw: Optional[torch.Tensor],
    edge_weight: float = 0.1,
    use_roi_mask: bool = True,
) -> torch.Tensor:
    """
    Baseline ROI-weighted MSE.
    - use_roi_mask=True: ROI=1.0, edge=edge_weight
    - use_roi_mask=False: plain global MSE
    """
    _ensure_bchw_pair(pred, target)
    if use_roi_mask:
        roi = _resolve_base_mask(pred, roi_mask_1x1hw, use_roi_mask=True)
        w_map = roi + (1.0 - roi) * float(edge_weight)
        return torch.mean(w_map * (pred - target) ** 2)
    return torch.mean((pred - target) ** 2)


def rgb_cosine_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    roi_mask_1x1hw: Optional[torch.Tensor] = None,
    scope: str = "full",
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    RGB cosine loss.
    - scope='full' keeps baseline behavior.
    - scope='roi' computes ROI-only mean.
    """
    _ensure_bchw_pair(pred, target)
    loss_map = 1.0 - F.cosine_similarity(pred, target, dim=1, eps=float(eps))  # (B,H,W)

    if scope == "full":
        return loss_map.mean()
    if scope == "roi":
        roi = _resolve_base_mask(pred, roi_mask_1x1hw, use_roi_mask=True).squeeze(1)  # (B,H,W)
        denom = torch.clamp(roi.sum(), min=1e-12)
        return (loss_map * roi).sum() / denom
    raise ValueError(f"Unknown cosine scope: {scope}")


def _build_ratio_weight_from_gt(
    target: torch.Tensor,
    ratio_weight_mode: str,
    ratio_gamma: float,
) -> torch.Tensor:
    r_gt = target[:, 0:1]
    g_gt = target[:, 1:2]

    mode = str(ratio_weight_mode)
    if mode == "none":
        return torch.ones_like(r_gt)
    sum_gt = torch.clamp(r_gt + g_gt, min=0.0)
    if mode == "sum_gt":
        return sum_gt
    if mode == "sum_gt_pow":
        return torch.pow(sum_gt, float(ratio_gamma))
    raise ValueError(f"Unknown ratio_weight_mode: {ratio_weight_mode}")


def _apply_valid_gate(
    pred: torch.Tensor,
    target: torch.Tensor,
    base_mask_b1hw: torch.Tensor,
    ratio_valid_min_g: float,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    g_gt = target[:, 1:2]
    valid = (g_gt >= float(ratio_valid_min_g)).to(dtype=pred.dtype, device=pred.device)
    eff = base_mask_b1hw * valid

    base_sum = torch.clamp(base_mask_b1hw.sum(), min=float(eps))
    valid_fraction = torch.clamp(eff.sum() / base_sum, min=0.0, max=1.0)
    return eff, valid_fraction


def pseudo_ratio_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    roi_mask_1x1hw: Optional[torch.Tensor],
    ratio_eps: float = 1e-4,
    ratio_weight_mode: str = "none",
    ratio_gamma: float = 1.0,
    use_roi_mask: bool = True,
    ratio_valid_min_g: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pseudo-ratio (cross-product) loss with default gt-product normalization:
      e = R_pred*G_gt - R_gt*G_pred
      e2_norm = e^2 / (R_gt*G_gt + ratio_eps)
    """
    _ensure_bchw_pair(pred, target)
    base_mask = _resolve_base_mask(pred, roi_mask_1x1hw, use_roi_mask=use_roi_mask)
    eff_mask, valid_fraction = _apply_valid_gate(
        pred=pred,
        target=target,
        base_mask_b1hw=base_mask,
        ratio_valid_min_g=ratio_valid_min_g,
        eps=ratio_eps,
    )

    r_pred = pred[:, 0:1]
    g_pred = pred[:, 1:2]
    r_gt = target[:, 0:1]
    g_gt = target[:, 1:2]

    err = r_pred * g_gt - r_gt * g_pred
    gt_prod = torch.clamp(r_gt * g_gt + float(ratio_eps), min=float(ratio_eps))
    err2_norm = (err * err) / gt_prod

    weight = _build_ratio_weight_from_gt(
        target=target,
        ratio_weight_mode=ratio_weight_mode,
        ratio_gamma=ratio_gamma,
    )

    weighted_mask = eff_mask * weight
    denom = torch.clamp(weighted_mask.sum(), min=float(ratio_eps))
    loss = (err2_norm * weighted_mask).sum() / denom
    return loss, valid_fraction


def log_ratio_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    roi_mask_1x1hw: Optional[torch.Tensor],
    ratio_eps: float = 1e-4,
    use_roi_mask: bool = True,
    ratio_valid_min_g: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Log-ratio loss:
      (log(R_pred+eps)-log(G_pred+eps) - (log(R_gt+eps)-log(G_gt+eps)))^2
    """
    _ensure_bchw_pair(pred, target)
    base_mask = _resolve_base_mask(pred, roi_mask_1x1hw, use_roi_mask=use_roi_mask)
    eff_mask, valid_fraction = _apply_valid_gate(
        pred=pred,
        target=target,
        base_mask_b1hw=base_mask,
        ratio_valid_min_g=ratio_valid_min_g,
        eps=ratio_eps,
    )

    r_pred = torch.clamp(pred[:, 0:1], min=0.0)
    g_pred = torch.clamp(pred[:, 1:2], min=0.0)
    r_gt = torch.clamp(target[:, 0:1], min=0.0)
    g_gt = torch.clamp(target[:, 1:2], min=0.0)

    d_pred = torch.log(r_pred + float(ratio_eps)) - torch.log(g_pred + float(ratio_eps))
    d_gt = torch.log(r_gt + float(ratio_eps)) - torch.log(g_gt + float(ratio_eps))
    err2 = (d_pred - d_gt) ** 2

    denom = torch.clamp(eff_mask.sum(), min=float(ratio_eps))
    loss = (err2 * eff_mask).sum() / denom
    return loss, valid_fraction


class Stage2CompositeLoss(nn.Module):
    """
    Composable Stage2 loss entrypoint.

    Returns:
      total_loss, components_dict
    """

    def __init__(
        self,
        roi_radius: int = 20,
        edge_weight: float = 0.1,
        lambda_cos: float = 0.2,
        lambda_ratio: float = 0.0,
        lambda_logratio: float = 0.0,
        ratio_eps: float = 1e-4,
        ratio_weight_mode: str = "none",
        ratio_gamma: float = 1.0,
        use_roi_mask: bool = True,
        ratio_valid_min_g: float = 0.02,
        cosine_scope: str = "full",
    ):
        super().__init__()
        self.roi_radius = int(roi_radius)
        self.edge_weight = float(edge_weight)
        self.lambda_cos = float(lambda_cos)
        self.lambda_ratio = float(lambda_ratio)
        self.lambda_logratio = float(lambda_logratio)
        self.ratio_eps = float(ratio_eps)
        self.ratio_weight_mode = str(ratio_weight_mode)
        self.ratio_gamma = float(ratio_gamma)
        self.use_roi_mask = bool(use_roi_mask)
        self.ratio_valid_min_g = float(ratio_valid_min_g)
        self.cosine_scope = str(cosine_scope)

        self._roi_mask: Optional[torch.Tensor] = None
        self._mask_hw: Optional[Tuple[int, int]] = None
        self._mask_device: Optional[torch.device] = None
        self._mask_dtype: Optional[torch.dtype] = None

    def _get_roi_mask(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if (
            self._roi_mask is None
            or self._mask_hw != (h, w)
            or self._mask_device != device
            or self._mask_dtype != dtype
        ):
            self._roi_mask = build_circular_roi_mask_torch(
                height=h,
                width=w,
                radius=int(self.roi_radius),
                device=device,
                dtype=dtype,
            )
            self._mask_hw = (h, w)
            self._mask_device = device
            self._mask_dtype = dtype
        return self._roi_mask

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        _ensure_bchw_pair(pred, target)
        h, w = int(pred.shape[-2]), int(pred.shape[-1])
        roi_mask = self._get_roi_mask(h, w, pred.device, pred.dtype) if self.use_roi_mask else None

        l_mse = roi_weighted_mse(
            pred=pred,
            target=target,
            roi_mask_1x1hw=roi_mask,
            edge_weight=self.edge_weight,
            use_roi_mask=self.use_roi_mask,
        )
        l_cos = rgb_cosine_loss(
            pred=pred,
            target=target,
            roi_mask_1x1hw=roi_mask,
            scope=self.cosine_scope,
            eps=1e-8,
        )
        l_ratio, ratio_valid_fraction = pseudo_ratio_loss(
            pred=pred,
            target=target,
            roi_mask_1x1hw=roi_mask,
            ratio_eps=self.ratio_eps,
            ratio_weight_mode=self.ratio_weight_mode,
            ratio_gamma=self.ratio_gamma,
            use_roi_mask=self.use_roi_mask,
            ratio_valid_min_g=self.ratio_valid_min_g,
        )
        l_logratio, logratio_valid_fraction = log_ratio_loss(
            pred=pred,
            target=target,
            roi_mask_1x1hw=roi_mask,
            ratio_eps=self.ratio_eps,
            use_roi_mask=self.use_roi_mask,
            ratio_valid_min_g=self.ratio_valid_min_g,
        )

        weighted_cos = self.lambda_cos * l_cos
        weighted_ratio = self.lambda_ratio * l_ratio
        weighted_logratio = self.lambda_logratio * l_logratio
        total = l_mse + weighted_cos + weighted_ratio + weighted_logratio

        components: Dict[str, torch.Tensor] = {
            "mse": l_mse.detach(),
            "cos": l_cos.detach(),
            "pseudoratio": l_ratio.detach(),
            "logratio": l_logratio.detach(),
            "weighted_cos": weighted_cos.detach(),
            "weighted_pseudoratio": weighted_ratio.detach(),
            "weighted_logratio": weighted_logratio.detach(),
            "ratio_valid_fraction": ratio_valid_fraction.detach(),
            "logratio_valid_fraction": logratio_valid_fraction.detach(),
            "total": total.detach(),
        }
        return total, components


class ROIWeightedLoss(nn.Module):
    """
    Backward-compatible baseline loss:
    ROI-weighted MSE + full-image cosine.
    """

    def __init__(
        self,
        roi_radius: int = 20,
        edge_weight: float = 0.1,
        lambda_cos: float = 0.2,
    ):
        super().__init__()
        self.roi_radius = int(roi_radius)
        self.edge_weight = float(edge_weight)
        self.lambda_cos = float(lambda_cos)

        # Legacy attributes kept for compatibility.
        self.weight_map = None
        self.current_size = None

        self._impl = Stage2CompositeLoss(
            roi_radius=self.roi_radius,
            edge_weight=self.edge_weight,
            lambda_cos=self.lambda_cos,
            lambda_ratio=0.0,
            lambda_logratio=0.0,
            ratio_eps=1e-4,
            ratio_weight_mode="none",
            ratio_gamma=1.0,
            use_roi_mask=True,
            ratio_valid_min_g=0.02,
            cosine_scope="full",
        )

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        *_args,
        **_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        total, comp = self._impl(pred, target)
        return total, comp["mse"], comp["cos"]
