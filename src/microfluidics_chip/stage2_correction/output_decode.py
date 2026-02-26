"""
Stage2 output decoding helpers.

Single source of truth for model output interpretation:
- direct: raw_out is final prediction in [0,1]
- residual: raw_out is sigmoid output in [0,1], mapped to delta in [-1,1]
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch


def _tensor_stats(x: torch.Tensor) -> Dict[str, float]:
    return {
        "min": float(x.min().item()),
        "max": float(x.max().item()),
        "mean": float(x.mean().item()),
    }


def decode_stage2_output(
    raw_out: torch.Tensor,
    signal_in: torch.Tensor,
    mode: str = "direct",
    check_sigmoid: bool = True,
    context: Optional[str] = None,
    sigmoid_min_tol: float = -0.1,
    sigmoid_max_tol: float = 1.1,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """
    Decode model raw output to final prediction + residual delta.

    Returns:
      pred: final prediction in [0,1]
      delta: correction term in prediction space
      debug_stats: raw/pred/delta range stats

    Notes:
    - In direct mode we still return delta = pred - signal_in so downstream
      logging/eval code can be unified.
    - In residual mode we assume raw_out is sigmoid-like [0,1] and map it:
        delta = 2 * raw_out - 1
        pred = clamp(signal_in + delta, 0, 1)
    """
    if raw_out.ndim != 4 or signal_in.ndim != 4:
        raise ValueError(f"decode expects BCHW tensors, got raw={raw_out.shape}, signal={signal_in.shape}")
    if raw_out.shape != signal_in.shape:
        raise ValueError(f"decode shape mismatch: raw={raw_out.shape}, signal={signal_in.shape}")

    mode_norm = str(mode).strip().lower()
    raw_min = float(raw_out.min().item())
    raw_max = float(raw_out.max().item())

    if bool(check_sigmoid):
        if raw_min < float(sigmoid_min_tol) or raw_max > float(sigmoid_max_tol):
            prefix = f"[{context}] " if context else ""
            raise ValueError(
                f"{prefix}raw_out out of expected sigmoid range: "
                f"min={raw_min:.6f}, max={raw_max:.6f}, "
                f"tol=[{float(sigmoid_min_tol):.3f},{float(sigmoid_max_tol):.3f}]"
            )

    if mode_norm == "direct":
        pred = torch.clamp(raw_out, 0.0, 1.0)
        delta = pred - signal_in
    elif mode_norm == "residual":
        delta = 2.0 * raw_out - 1.0
        pred = torch.clamp(signal_in + delta, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown model output mode: {mode}")

    debug_stats: Dict[str, Any] = {
        "mode": mode_norm,
        "raw": _tensor_stats(raw_out),
        "pred": _tensor_stats(pred),
        "delta_abs_mean": float(torch.mean(torch.abs(delta)).item()),
        "delta_l2_mean": float(torch.mean(delta * delta).item()),
    }
    return pred, delta, debug_stats

