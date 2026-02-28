"""
Lightweight sample-wise affine color correction model (CCM affine v1).

Given signal (dirty) and reference stack, predicts one 3x3 matrix + 3x1 bias
per sample and applies it globally to all pixels.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


class CCMAffineV1(nn.Module):
    """
    Global affine color correction model.

    Input:
      - x_signal: (B, 3, H, W)
      - x_ref:    (B, 9, H, W)

    Output:
      - pred: (B, 3, H, W), clamped to [0, 1]
      - aux: {"ccm_m", "ccm_b", "ccm_m_dist_fro", "ccm_b_norm"}
    """

    def __init__(
        self,
        signal_channels: int = 3,
        ref_channels: int = 9,
        out_channels: int = 3,
        hidden_channels: Tuple[int, int, int] = (32, 64, 128),
        sm_scale: float = 0.1,
        sb_scale: float = 0.05,
    ) -> None:
        super().__init__()
        self.signal_channels = int(signal_channels)
        self.ref_channels = int(ref_channels)
        self.out_channels = int(out_channels)
        if self.out_channels != 3:
            raise ValueError(f"CCMAffineV1 expects out_channels=3, got {self.out_channels}")

        self.sm_scale = float(sm_scale)
        self.sb_scale = float(sb_scale)

        in_ch = self.signal_channels + self.ref_channels
        c1, c2, c3 = [int(x) for x in hidden_channels]
        self.backbone = nn.Sequential(
            nn.Conv2d(in_ch, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.GELU(),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.GELU(),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c3, 12)

        # Initialize close to identity mapping.
        nn.init.normal_(self.fc.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x_signal: torch.Tensor, x_ref: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if x_signal.ndim != 4 or x_ref.ndim != 4:
            raise ValueError(f"Expected BCHW tensors, got {x_signal.shape} and {x_ref.shape}")
        if x_signal.shape[1] != self.signal_channels:
            raise ValueError(
                f"Signal channels mismatch: expected {self.signal_channels}, got {x_signal.shape[1]}"
            )
        if x_ref.shape[1] != self.ref_channels:
            raise ValueError(
                f"Reference channels mismatch: expected {self.ref_channels}, got {x_ref.shape[1]}"
            )
        if x_signal.shape[0] != x_ref.shape[0] or x_signal.shape[2:] != x_ref.shape[2:]:
            raise ValueError(f"Signal/ref shape mismatch: {x_signal.shape} vs {x_ref.shape}")

        bsz, _, h, w = x_signal.shape
        x = torch.cat([x_signal, x_ref], dim=1)
        feat = self.backbone(x)
        feat = self.gap(feat).flatten(1)
        params = self.fc(feat)

        delta_m = params[:, :9].reshape(bsz, 3, 3)
        delta_b = params[:, 9:].reshape(bsz, 3)

        eye = torch.eye(3, device=x_signal.device, dtype=x_signal.dtype).unsqueeze(0).expand(bsz, 3, 3)
        m = eye + self.sm_scale * delta_m
        b = self.sb_scale * delta_b

        # Apply affine transform in RGB vector space: p' = M p + b
        p = x_signal.permute(0, 2, 3, 1).reshape(bsz, h * w, 3)
        p_out = torch.bmm(p, m.transpose(1, 2)) + b.unsqueeze(1)
        pred = p_out.reshape(bsz, h, w, 3).permute(0, 3, 1, 2).contiguous()
        pred = torch.clamp(pred, 0.0, 1.0)

        m_dist_fro = torch.linalg.norm(m - eye, ord="fro", dim=(1, 2))
        b_norm = torch.linalg.norm(b, ord=2, dim=1)

        aux: Dict[str, torch.Tensor] = {
            "ccm_m": m,
            "ccm_b": b,
            "ccm_m_dist_fro": m_dist_fro,
            "ccm_b_norm": b_norm,
        }
        return pred, aux
