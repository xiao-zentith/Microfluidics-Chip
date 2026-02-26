"""
Shared ROI utilities for Stage2 training/evaluation.

The ROI is a circular mask on spatial axes (H, W), centered at image center by default.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import torch


def _resolve_center(height: int, width: int, center: Optional[Sequence[float]]) -> Tuple[float, float]:
    if center is None:
        return float((height - 1) * 0.5), float((width - 1) * 0.5)
    if len(center) < 2:
        raise ValueError(f"center must have len>=2, got {center}")
    return float(center[0]), float(center[1])


def build_circular_roi_mask_np(
    height: int,
    width: int,
    radius: int,
    center: Optional[Sequence[float]] = None,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """
    Build ROI mask in numpy format.

    Returns:
      mask with shape (H, W), values in {0,1} with specified dtype.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid mask size: {(height, width)}")
    if radius < 0:
        raise ValueError(f"radius must be >=0, got {radius}")

    cy, cx = _resolve_center(height, width, center)
    yy, xx = np.ogrid[:height, :width]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mask = (rr <= float(radius)).astype(dtype, copy=False)
    return mask


def build_circular_roi_mask_torch(
    height: int,
    width: int,
    radius: int,
    device: torch.device,
    center: Optional[Sequence[float]] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Build ROI mask in torch format.

    Returns:
      mask with shape (1,1,H,W), values in {0,1}.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid mask size: {(height, width)}")
    if radius < 0:
        raise ValueError(f"radius must be >=0, got {radius}")

    cy, cx = _resolve_center(height, width, center)
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    rr = torch.sqrt((yy - float(cy)) ** 2 + (xx - float(cx)) ** 2)
    mask = (rr <= float(radius)).to(dtype=dtype)
    return mask.view(1, 1, height, width)


def masked_mse_torch(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask_1x1hw: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Compute per-sample masked MSE for BCHW tensors.

    Args:
      pred/target: (B,C,H,W)
      mask_1x1hw: (1,1,H,W), values in [0,1]
    Returns:
      mse_per_sample: (B,)
    """
    if pred.ndim != 4 or target.ndim != 4:
        raise ValueError(f"pred/target must be BCHW, got {pred.shape}, {target.shape}")
    if pred.shape != target.shape:
        raise ValueError(f"pred/target shape mismatch: {pred.shape} vs {target.shape}")
    if mask_1x1hw.ndim != 4 or mask_1x1hw.shape[0] != 1 or mask_1x1hw.shape[1] != 1:
        raise ValueError(f"mask must be (1,1,H,W), got {mask_1x1hw.shape}")
    if mask_1x1hw.shape[-2:] != pred.shape[-2:]:
        raise ValueError(
            f"mask spatial mismatch: mask={mask_1x1hw.shape[-2:]}, pred={pred.shape[-2:]}"
        )

    mask = mask_1x1hw.to(device=pred.device, dtype=pred.dtype)
    diff2 = (pred - target) ** 2
    denom = torch.clamp(mask.sum() * float(pred.shape[1]), min=float(eps))
    mse = (diff2 * mask).sum(dim=(1, 2, 3)) / denom
    return mse


def psnr_from_mse_torch(
    mse: torch.Tensor,
    max_val: float = 1.0,
    eps: float = 1e-12,
    zero_psnr: float = 100.0,
) -> torch.Tensor:
    """
    Compute PSNR from MSE tensor.
    """
    if not torch.is_tensor(mse):
        raise TypeError("mse must be torch.Tensor")
    mse_safe = torch.clamp(mse, min=float(eps))
    psnr = 10.0 * torch.log10((float(max_val) ** 2) / mse_safe)
    zero_mask = mse <= float(eps)
    if torch.any(zero_mask):
        psnr = torch.where(
            zero_mask,
            torch.full_like(psnr, float(zero_psnr)),
            psnr,
        )
    return psnr


def roi_mse_torch(
    pred: torch.Tensor,
    target: torch.Tensor,
    roi_radius: int,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Convenience helper: per-sample ROI-MSE from BCHW tensors.
    """
    if pred.ndim != 4:
        raise ValueError(f"pred must be BCHW, got {pred.shape}")
    mask = build_circular_roi_mask_torch(
        height=int(pred.shape[-2]),
        width=int(pred.shape[-1]),
        radius=int(roi_radius),
        device=pred.device,
        dtype=pred.dtype,
    )
    return masked_mse_torch(pred=pred, target=target, mask_1x1hw=mask, eps=eps)


def roi_psnr_torch(
    pred: torch.Tensor,
    target: torch.Tensor,
    roi_radius: int,
    eps: float = 1e-12,
    max_val: float = 1.0,
) -> torch.Tensor:
    """
    Convenience helper: per-sample ROI-PSNR from BCHW tensors.
    """
    mse = roi_mse_torch(pred=pred, target=target, roi_radius=roi_radius, eps=eps)
    return psnr_from_mse_torch(mse=mse, max_val=max_val, eps=eps)


def roi_channel_means_np(image_hwc: np.ndarray, roi_mask_hw: np.ndarray) -> np.ndarray:
    """
    Compute per-channel mean inside ROI for HWC image.
    """
    img = np.asarray(image_hwc)
    if img.ndim != 3:
        raise ValueError(f"image must be HWC, got {img.shape}")
    mask = np.asarray(roi_mask_hw).astype(bool)
    if mask.shape != img.shape[:2]:
        raise ValueError(f"ROI mask shape mismatch: mask={mask.shape}, image={img.shape[:2]}")
    if not np.any(mask):
        return np.mean(img.reshape(-1, img.shape[2]), axis=0)
    return np.mean(img[mask], axis=0)
