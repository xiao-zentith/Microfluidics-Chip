"""
CCM + small residual prototype (v2, guardrail-first).

Compared with v1, v2 adds a structure-level guardrail on G channel to prevent
denominator-collapse failures in RG metrics:
  G_final >= max(G_ccm - g_drop_max, g_floor)
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


class CCMSmallResV2(nn.Module):
    """
    Inputs:
      - x_signal: (B, 3, H, W)
      - x_ref:    (B, 9, H, W)

    Outputs:
      - pred: (B, 3, H, W), clamped to [0, 1]
      - aux: {
          "ccm_m", "ccm_b", "ccm_m_dist_fro", "ccm_b_norm",
          "pred_ccm", "delta_small", "pred_pre_guard",
          "g_guardrail_lower", "g_guardrail_applied_mask",
          "g_guardrail_applied_frac", "g_guardrail_applied_count"
        }
    """

    def __init__(
        self,
        signal_channels: int = 3,
        ref_channels: int = 9,
        out_channels: int = 3,
        hidden_channels: Tuple[int, int, int] = (32, 64, 128),
        smallres_channels: Tuple[int, int] = (32, 32),
        sm_scale: float = 0.1,
        sb_scale: float = 0.05,
        delta_small_scale: float = 0.10,
        g_guardrail_floor: float = 0.02,
        g_guardrail_drop_max: float = 0.05,
        g_guardrail_enabled: bool = True,
    ) -> None:
        super().__init__()
        self.signal_channels = int(signal_channels)
        self.ref_channels = int(ref_channels)
        self.out_channels = int(out_channels)
        if self.signal_channels != 3 or self.ref_channels != 9 or self.out_channels != 3:
            raise ValueError(
                "CCMSmallResV2 expects signal/ref/out channels = 3/9/3, "
                f"got {self.signal_channels}/{self.ref_channels}/{self.out_channels}"
            )

        self.sm_scale = float(sm_scale)
        self.sb_scale = float(sb_scale)
        self.delta_small_scale = float(delta_small_scale)
        if self.delta_small_scale <= 0.0:
            raise ValueError(f"delta_small_scale must be > 0, got {self.delta_small_scale}")

        self.g_guardrail_floor = float(g_guardrail_floor)
        self.g_guardrail_drop_max = float(g_guardrail_drop_max)
        self.g_guardrail_enabled = bool(g_guardrail_enabled)
        if self.g_guardrail_floor < 0.0:
            raise ValueError(f"g_guardrail_floor must be >= 0, got {self.g_guardrail_floor}")
        if self.g_guardrail_drop_max < 0.0:
            raise ValueError(f"g_guardrail_drop_max must be >= 0, got {self.g_guardrail_drop_max}")

        in_ch = self.signal_channels + self.ref_channels
        c1, c2, c3 = [int(x) for x in hidden_channels]
        self.ccm_backbone = nn.Sequential(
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
        self.ccm_gap = nn.AdaptiveAvgPool2d(1)
        self.ccm_fc = nn.Linear(c3, 12)
        # Keep initial solution close to identity.
        nn.init.normal_(self.ccm_fc.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.ccm_fc.bias)

        rs1, rs2 = [int(x) for x in smallres_channels]
        self.smallres_head = nn.Sequential(
            nn.Conv2d(self.signal_channels + self.ref_channels + self.out_channels, rs1, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(rs1, rs2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(rs2, self.out_channels, kernel_size=3, padding=1),
        )
        for m in self.smallres_head.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=1e-3)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x_signal: torch.Tensor, x_ref: torch.Tensor):
        if x_signal.ndim != 4 or x_ref.ndim != 4:
            raise ValueError(f"Expected BCHW tensors, got {x_signal.shape} and {x_ref.shape}")
        if x_signal.shape[1] != self.signal_channels:
            raise ValueError(f"Signal channels mismatch: expected {self.signal_channels}, got {x_signal.shape[1]}")
        if x_ref.shape[1] != self.ref_channels:
            raise ValueError(f"Reference channels mismatch: expected {self.ref_channels}, got {x_ref.shape[1]}")
        if x_signal.shape[0] != x_ref.shape[0] or x_signal.shape[2:] != x_ref.shape[2:]:
            raise ValueError(f"Signal/ref shape mismatch: {x_signal.shape} vs {x_ref.shape}")

        bsz, _, h, w = x_signal.shape

        ccm_in = torch.cat([x_signal, x_ref], dim=1)
        feat = self.ccm_backbone(ccm_in)
        feat = self.ccm_gap(feat).flatten(1)
        params = self.ccm_fc(feat)

        delta_m = params[:, :9].reshape(bsz, 3, 3)
        delta_b = params[:, 9:].reshape(bsz, 3)
        eye = torch.eye(3, device=x_signal.device, dtype=x_signal.dtype).unsqueeze(0).expand(bsz, 3, 3)
        m = eye + self.sm_scale * delta_m
        b = self.sb_scale * delta_b

        p = x_signal.permute(0, 2, 3, 1).reshape(bsz, h * w, 3)
        p_out = torch.bmm(p, m.transpose(1, 2)) + b.unsqueeze(1)
        pred_ccm = p_out.reshape(bsz, h, w, 3).permute(0, 3, 1, 2).contiguous()
        pred_ccm = torch.clamp(pred_ccm, 0.0, 1.0)

        smallres_in = torch.cat([x_signal, x_ref, pred_ccm], dim=1)
        delta_small_raw = self.smallres_head(smallres_in)
        delta_small = self.delta_small_scale * torch.tanh(delta_small_raw)

        pred_pre_guard = pred_ccm + delta_small
        g_guardrail_lower = torch.maximum(
            pred_ccm[:, 1:2, :, :] - self.g_guardrail_drop_max,
            torch.full_like(pred_ccm[:, 1:2, :, :], self.g_guardrail_floor),
        )
        if self.g_guardrail_enabled:
            g_before = pred_pre_guard[:, 1:2, :, :]
            g_after = torch.maximum(g_before, g_guardrail_lower)
            g_guardrail_applied_mask = (g_after > (g_before + 1e-8)).float()
            pred_guarded = pred_pre_guard.clone()
            pred_guarded[:, 1:2, :, :] = g_after
        else:
            g_guardrail_applied_mask = torch.zeros_like(pred_ccm[:, 1:2, :, :])
            pred_guarded = pred_pre_guard

        pred = torch.clamp(pred_guarded, 0.0, 1.0)

        m_dist_fro = torch.linalg.norm(m - eye, ord="fro", dim=(1, 2))
        b_norm = torch.linalg.norm(b, ord=2, dim=1)
        g_guardrail_applied_frac = torch.mean(g_guardrail_applied_mask, dim=(1, 2, 3))
        g_guardrail_applied_count = torch.sum(g_guardrail_applied_mask, dim=(1, 2, 3))

        aux: Dict[str, torch.Tensor] = {
            "ccm_m": m,
            "ccm_b": b,
            "ccm_m_dist_fro": m_dist_fro,
            "ccm_b_norm": b_norm,
            "pred_ccm": pred_ccm,
            "delta_small": delta_small,
            "pred_pre_guard": pred_pre_guard,
            "g_guardrail_lower": g_guardrail_lower,
            "g_guardrail_applied_mask": g_guardrail_applied_mask,
            "g_guardrail_applied_frac": g_guardrail_applied_frac,
            "g_guardrail_applied_count": g_guardrail_applied_count,
        }
        return pred, aux

