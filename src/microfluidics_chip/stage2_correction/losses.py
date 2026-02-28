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


def resolve_ratio_mask_effective(
    ratio_mask_effective: str,
    use_roi_mask: bool,
) -> str:
    """
    Resolve ratio mask mode with locked behavior:
    - auto + use_roi_mask=True -> roi
    - auto + use_roi_mask=False -> full
    """
    mode = str(ratio_mask_effective).strip().lower()
    if mode == "auto":
        return "roi" if bool(use_roi_mask) else "full"
    if mode in ("full", "roi", "brightness"):
        return mode
    raise ValueError(f"Unknown ratio_mask_effective: {ratio_mask_effective}")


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


def _resolve_ratio_base_mask(
    pred: torch.Tensor,
    target: torch.Tensor,
    roi_mask_1x1hw: Optional[torch.Tensor],
    ratio_mask_effective: str,
    ratio_brightness_g_min: float,
) -> torch.Tensor:
    mode = str(ratio_mask_effective).strip().lower()
    if mode == "full":
        return _resolve_base_mask(pred, roi_mask_1x1hw, use_roi_mask=False)
    if mode == "roi":
        return _resolve_base_mask(pred, roi_mask_1x1hw, use_roi_mask=True)
    if mode == "brightness":
        base = _resolve_base_mask(pred, roi_mask_1x1hw, use_roi_mask=False)
        g_gt = target[:, 1:2]
        bright = (g_gt >= float(ratio_brightness_g_min)).to(dtype=pred.dtype, device=pred.device)
        return base * bright
    raise ValueError(f"Unknown ratio_mask_effective (resolved): {ratio_mask_effective}")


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
    ratio_mask_effective: str = "roi",
    ratio_brightness_g_min: float = 0.02,
    ratio_valid_min_g: float = 0.02,
    ratio_denom_min: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pseudo-ratio (cross-product) loss with default gt-product normalization:
      e = R_pred*G_gt - R_gt*G_pred
      e2_norm = e^2 / (R_gt*G_gt + ratio_eps)
    """
    _ensure_bchw_pair(pred, target)
    base_mask = _resolve_ratio_base_mask(
        pred=pred,
        target=target,
        roi_mask_1x1hw=roi_mask_1x1hw,
        ratio_mask_effective=ratio_mask_effective,
        ratio_brightness_g_min=ratio_brightness_g_min,
    )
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
    gt_prod = r_gt * g_gt + float(ratio_eps)
    if ratio_denom_min is None:
        # Legacy branch: keep old denominator behavior exactly.
        denom_term = gt_prod
    else:
        denom_floor = float(max(float(ratio_eps), float(ratio_denom_min)))
        denom_term = torch.maximum(gt_prod, torch.tensor(denom_floor, device=pred.device, dtype=pred.dtype))
    err2_norm = (err * err) / denom_term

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
    ratio_mask_effective: str = "roi",
    ratio_brightness_g_min: float = 0.02,
    ratio_valid_min_g: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Log-ratio loss:
      (log(R_pred+eps)-log(G_pred+eps) - (log(R_gt+eps)-log(G_gt+eps)))^2
    """
    _ensure_bchw_pair(pred, target)
    base_mask = _resolve_ratio_base_mask(
        pred=pred,
        target=target,
        roi_mask_1x1hw=roi_mask_1x1hw,
        ratio_mask_effective=ratio_mask_effective,
        ratio_brightness_g_min=ratio_brightness_g_min,
    )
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


def roi_mean_ratio_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    roi_mask_1x1hw: Optional[torch.Tensor],
    ratio_eps: float = 1e-4,
    ratio_mask_effective: str = "roi",
    ratio_brightness_g_min: float = 0.02,
    ratio_valid_min_g: float = 0.02,
    rgmean_form: str = "log",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Readout-level ratio loss on masked region means.
    Default form locks to log(Rmean+eps)-log(Gmean+eps).
    """
    _ensure_bchw_pair(pred, target)
    base_mask = _resolve_ratio_base_mask(
        pred=pred,
        target=target,
        roi_mask_1x1hw=roi_mask_1x1hw,
        ratio_mask_effective=ratio_mask_effective,
        ratio_brightness_g_min=ratio_brightness_g_min,
    )
    eps = float(ratio_eps)
    r_pred = torch.clamp(pred[:, 0:1], min=0.0, max=1.0)
    g_pred = torch.clamp(pred[:, 1:2], min=0.0, max=1.0)
    r_gt = torch.clamp(target[:, 0:1], min=0.0, max=1.0)
    g_gt = torch.clamp(target[:, 1:2], min=0.0, max=1.0)

    mask_sum = torch.clamp(base_mask.sum(dim=(2, 3), keepdim=False), min=eps)  # (B,1)
    r_mean_pred = (r_pred * base_mask).sum(dim=(2, 3), keepdim=False) / mask_sum
    g_mean_pred = (g_pred * base_mask).sum(dim=(2, 3), keepdim=False) / mask_sum
    r_mean_gt = (r_gt * base_mask).sum(dim=(2, 3), keepdim=False) / mask_sum
    g_mean_gt = (g_gt * base_mask).sum(dim=(2, 3), keepdim=False) / mask_sum

    valid = (g_mean_gt >= float(ratio_valid_min_g)).to(dtype=pred.dtype, device=pred.device)  # (B,1)
    valid_sum = valid.sum()
    valid_fraction = torch.clamp(valid.mean(), min=0.0, max=1.0)

    if valid_sum <= 0:
        zero = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        return zero, valid_fraction

    mode = str(rgmean_form).strip().lower()
    if mode == "log":
        d_pred = torch.log(r_mean_pred + eps) - torch.log(g_mean_pred + eps)
        d_gt = torch.log(r_mean_gt + eps) - torch.log(g_mean_gt + eps)
        err2 = (d_pred - d_gt) ** 2
    elif mode == "l2":
        rg_pred = r_mean_pred / (g_mean_pred + eps)
        rg_gt = r_mean_gt / (g_mean_gt + eps)
        err2 = (rg_pred - rg_gt) ** 2
    else:
        raise ValueError(f"Unknown rgmean_form: {rgmean_form}")

    denom = torch.clamp(valid_sum, min=1.0)
    loss = (err2 * valid).sum() / denom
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
        lambda_rgmean: float = 0.0,
        lambda_delta: float = 0.0,
        lambda_ccm_reg: float = 0.0,
        ccm_reg_alpha_b: float = 1.0,
        ratio_eps: float = 1e-4,
        ratio_weight_mode: str = "none",
        ratio_gamma: float = 1.0,
        use_roi_mask: bool = True,
        ratio_mode: str = "pixel",
        ratio_mask_effective: str = "auto",
        ratio_brightness_g_min: float = 0.02,
        ratio_denom_min: Optional[float] = None,
        ratio_valid_min_g: float = 0.02,
        rgmean_form: str = "log",
        cosine_scope: str = "full",
    ):
        super().__init__()
        self.roi_radius = int(roi_radius)
        self.edge_weight = float(edge_weight)
        self.lambda_cos = float(lambda_cos)
        self.lambda_ratio = float(lambda_ratio)
        self.lambda_logratio = float(lambda_logratio)
        self.lambda_rgmean = float(lambda_rgmean)
        self.lambda_delta = float(lambda_delta)
        self.lambda_ccm_reg = float(lambda_ccm_reg)
        self.ccm_reg_alpha_b = float(ccm_reg_alpha_b)
        self.ratio_eps = float(ratio_eps)
        self.ratio_weight_mode = str(ratio_weight_mode)
        self.ratio_gamma = float(ratio_gamma)
        self.use_roi_mask = bool(use_roi_mask)
        self.ratio_mode = str(ratio_mode).strip().lower()
        self.ratio_mask_input = str(ratio_mask_effective).strip().lower()
        self.ratio_mask_effective = resolve_ratio_mask_effective(self.ratio_mask_input, self.use_roi_mask)
        self.ratio_brightness_g_min = float(ratio_brightness_g_min)
        self.ratio_denom_min = (None if ratio_denom_min is None else float(ratio_denom_min))
        self.ratio_valid_min_g = float(ratio_valid_min_g)
        self.rgmean_form = str(rgmean_form).strip().lower()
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

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        delta: Optional[torch.Tensor] = None,
        aux: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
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
        zero = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        l_ratio = zero
        l_logratio = zero
        l_rgmean = zero
        ratio_valid_fraction = zero
        logratio_valid_fraction = zero
        rgmean_valid_fraction = zero
        if self.ratio_mode == "pixel":
            l_ratio, ratio_valid_fraction = pseudo_ratio_loss(
                pred=pred,
                target=target,
                roi_mask_1x1hw=roi_mask,
                ratio_eps=self.ratio_eps,
                ratio_weight_mode=self.ratio_weight_mode,
                ratio_gamma=self.ratio_gamma,
                ratio_mask_effective=self.ratio_mask_effective,
                ratio_brightness_g_min=self.ratio_brightness_g_min,
                ratio_valid_min_g=self.ratio_valid_min_g,
                ratio_denom_min=self.ratio_denom_min,
            )
            l_logratio, logratio_valid_fraction = log_ratio_loss(
                pred=pred,
                target=target,
                roi_mask_1x1hw=roi_mask,
                ratio_eps=self.ratio_eps,
                ratio_mask_effective=self.ratio_mask_effective,
                ratio_brightness_g_min=self.ratio_brightness_g_min,
                ratio_valid_min_g=self.ratio_valid_min_g,
            )
        elif self.ratio_mode == "roi_mean":
            l_rgmean, rgmean_valid_fraction = roi_mean_ratio_loss(
                pred=pred,
                target=target,
                roi_mask_1x1hw=roi_mask,
                ratio_eps=self.ratio_eps,
                ratio_mask_effective=self.ratio_mask_effective,
                ratio_brightness_g_min=self.ratio_brightness_g_min,
                ratio_valid_min_g=self.ratio_valid_min_g,
                rgmean_form=self.rgmean_form,
            )
        else:
            raise ValueError(f"Unknown ratio_mode: {self.ratio_mode}")

        weighted_cos = self.lambda_cos * l_cos
        weighted_ratio = self.lambda_ratio * l_ratio
        weighted_logratio = self.lambda_logratio * l_logratio
        weighted_rgmean = self.lambda_rgmean * l_rgmean
        l_delta = zero
        if delta is not None:
            _ensure_bchw_pair(delta, pred)
            delta2 = delta * delta
            if self.use_roi_mask:
                # Masked mean in ROI: sum(mask * delta^2) / sum(mask)
                # (intentional: avoid using plain mean(mask * ...), which dilutes
                # by total image pixels and breaks lambda comparability).
                roi = _resolve_base_mask(pred, roi_mask, use_roi_mask=True)
                l_delta = (delta2 * roi).sum() / torch.clamp(roi.sum(), min=1e-12)
            else:
                l_delta = torch.mean(delta2)
        weighted_delta = self.lambda_delta * l_delta

        l_ccm_reg = zero
        if aux is not None and self.lambda_ccm_reg > 0.0:
            m = aux.get("ccm_m", None)
            b = aux.get("ccm_b", None)
            if isinstance(m, torch.Tensor) and isinstance(b, torch.Tensor):
                if m.ndim != 3 or tuple(m.shape[1:]) != (3, 3):
                    raise ValueError(f"aux['ccm_m'] must be (B,3,3), got {tuple(m.shape)}")
                if b.ndim != 2 or int(b.shape[1]) != 3:
                    raise ValueError(f"aux['ccm_b'] must be (B,3), got {tuple(b.shape)}")
                eye = torch.eye(3, device=m.device, dtype=m.dtype).unsqueeze(0).expand(m.shape[0], 3, 3)
                m_dist2 = torch.sum((m - eye) ** 2, dim=(1, 2))
                b_dist2 = torch.sum(b * b, dim=1)
                l_ccm_reg = torch.mean(m_dist2 + float(self.ccm_reg_alpha_b) * b_dist2)
        weighted_ccm_reg = self.lambda_ccm_reg * l_ccm_reg

        total = (
            l_mse
            + weighted_cos
            + weighted_ratio
            + weighted_logratio
            + weighted_rgmean
            + weighted_delta
            + weighted_ccm_reg
        )

        ratio_mask_code = {"full": 0.0, "roi": 1.0, "brightness": 2.0}[self.ratio_mask_effective]

        components: Dict[str, torch.Tensor] = {
            "mse": l_mse.detach(),
            "cos": l_cos.detach(),
            "pseudoratio": l_ratio.detach(),
            "logratio": l_logratio.detach(),
            "rgmean": l_rgmean.detach(),
            "delta": l_delta.detach(),
            "ccm_reg": l_ccm_reg.detach(),
            "weighted_cos": weighted_cos.detach(),
            "weighted_pseudoratio": weighted_ratio.detach(),
            "weighted_logratio": weighted_logratio.detach(),
            "weighted_rgmean": weighted_rgmean.detach(),
            "weighted_delta": weighted_delta.detach(),
            "weighted_ccm_reg": weighted_ccm_reg.detach(),
            "ratio_valid_fraction": ratio_valid_fraction.detach(),
            "logratio_valid_fraction": logratio_valid_fraction.detach(),
            "rgmean_valid_fraction": rgmean_valid_fraction.detach(),
            "ratio_mask_effective_code": torch.tensor(
                float(ratio_mask_code), device=pred.device, dtype=pred.dtype
            ),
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
            lambda_rgmean=0.0,
            lambda_delta=0.0,
            ratio_eps=1e-4,
            ratio_weight_mode="none",
            ratio_gamma=1.0,
            use_roi_mask=True,
            ratio_mode="pixel",
            ratio_mask_effective="auto",
            ratio_brightness_g_min=0.02,
            ratio_denom_min=None,
            ratio_valid_min_g=0.02,
            rgmean_form="log",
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
