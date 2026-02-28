#!/usr/bin/env python3
"""
Stage2 ROI evaluation with RG-ratio diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from microfluidics_chip.stage2_correction.models.dual_stream_unet import RefGuidedUNet
from microfluidics_chip.stage2_correction.models.ccm_affine_v1 import CCMAffineV1
from microfluidics_chip.stage2_correction.models.ccm_smallres_v1 import CCMSmallResV1
from microfluidics_chip.stage2_correction.models.ccm_smallres_v2 import CCMSmallResV2
from microfluidics_chip.stage2_correction.losses import resolve_ratio_mask_effective
from microfluidics_chip.stage2_correction.output_decode import decode_stage2_output
from microfluidics_chip.stage2_correction.roi_utils import (
    build_circular_roi_mask_np,
    build_circular_roi_mask_torch,
    masked_mse_torch,
    psnr_from_mse_torch,
    roi_channel_means_np,
)


LS_REASON_OK = "OK"
LS_REASON_MISSING_TRACE_GT_INDEX = "MISSING_TRACE_GT_INDEX"
LS_REASON_MISSING_TRACE_CHIP_ID = "MISSING_TRACE_CHIP_ID"
LS_REASON_ONLY_ONE_GT_CLASS = "ONLY_ONE_GT_CLASS"
LS_REASON_POOL_EMPTY = "POOL_EMPTY"
LS_REASON_NO_CANDIDATE_AFTER_FILTER = "NO_CANDIDATE_AFTER_FILTER"
LS_REASON_POOL_MISSING_REQUIRED_FIELDS = "POOL_MISSING_REQUIRED_FIELDS"
LS_REASON_STRICT_ABORT = "STRICT_ABORT"


class LabelShuffleBuildError(RuntimeError):
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = str(reason)


def _stats(values: np.ndarray, include_min: bool = False) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        out = {"mean": float("nan"), "p50": float("nan"), "p95": float("nan"), "max": float("nan")}
        if include_min:
            out["min"] = float("nan")
        return out
    out = {
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }
    if include_min:
        out["min"] = float(np.min(arr))
    return out


def _quantile_stats(values: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "min": float("nan"),
            "p0": float("nan"),
            "p1": float("nan"),
            "p5": float("nan"),
            "p50": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
            "max": float("nan"),
        }
    return {
        "min": float(np.min(arr)),
        "p0": float(np.percentile(arr, 0)),
        "p1": float(np.percentile(arr, 1)),
        "p5": float(np.percentile(arr, 5)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def _normalize_float01(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.size == 0:
        return x
    max_v = float(np.nanmax(x))
    if np.isfinite(max_v) and max_v > 1.5:
        x = x / 255.0
    return np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)


def _bgr3_to_rgb3_batch(x: np.ndarray) -> np.ndarray:
    """Convert (N,H,W,3) BGR batch to RGB batch."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 4 or int(arr.shape[-1]) != 3:
        raise ValueError(f"Expected (N,H,W,3), got {arr.shape}")
    return arr[:, :, :, ::-1].copy()


def _bgr9_to_rgb9_stack_batch(x: np.ndarray) -> np.ndarray:
    """Convert (N,H,W,9) [blank/ref2/ref1 in BGR] to RGB-per-slice stack."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 4 or int(arr.shape[-1]) != 9:
        raise ValueError(f"Expected (N,H,W,9), got {arr.shape}")
    return np.concatenate(
        [
            arr[:, :, :, 2::-1],   # blank: BGR->RGB
            arr[:, :, :, 5:2:-1],  # ref2:  BGR->RGB
            arr[:, :, :, 8:5:-1],  # ref1:  BGR->RGB
        ],
        axis=3,
    ).copy()


def _ssim_global_from_vectors(x: np.ndarray, y: np.ndarray) -> float:
    """Simple global SSIM proxy on 1D vectors (ROI pixels flattened)."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    xv = np.asarray(x, dtype=np.float64).reshape(-1)
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    if xv.size == 0 or yv.size == 0:
        return float("nan")
    ux = float(np.mean(xv))
    uy = float(np.mean(yv))
    vx = float(np.var(xv))
    vy = float(np.var(yv))
    cov = float(np.mean((xv - ux) * (yv - uy)))
    num = (2.0 * ux * uy + c1) * (2.0 * cov + c2)
    den = (ux * ux + uy * uy + c1) * (vx + vy + c2)
    if den <= 1e-12:
        return float("nan")
    return float(num / den)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for row in rows:
        for k in row.keys():
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _extract_trace_array(
    payload: Any,
    key: str,
    n_expected: int,
) -> Tuple[Optional[np.ndarray], bool]:
    if key not in payload.files:
        return None, False
    arr = np.asarray(payload[key])
    if arr.shape[0] != int(n_expected):
        return None, False
    return arr, True


def _roi_mse_np(a: np.ndarray, b: np.ndarray, roi_mask_bool: np.ndarray) -> float:
    diff2 = (np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)) ** 2
    roi_vals = diff2[roi_mask_bool]
    if roi_vals.size == 0:
        return float("nan")
    return float(np.mean(roi_vals))


def _safe_rg_ratio(
    r_mean: float,
    g_mean: float,
    *,
    eps: float,
    denom_floor: float,
) -> float:
    # rg_denom_floor is an analysis-time denominator floor.
    # It is distinct from rg_min_g valid-gate logic.
    g_safe = max(float(g_mean), float(denom_floor))
    return float(float(r_mean) / (g_safe + float(eps)))


def _safe_trace_value(arr: Optional[np.ndarray], idx: int) -> str:
    if arr is None:
        return ""
    try:
        return str(arr[int(idx)])
    except Exception:
        return ""


def _resolve_ratio_mask_bool(
    gt: np.ndarray,
    *,
    ratio_mask_effective: str,
    roi_mask_bool: np.ndarray,
    ratio_brightness_g_min: float,
) -> np.ndarray:
    mode = str(ratio_mask_effective).strip().lower()
    n, h, w, _ = gt.shape
    if mode == "full":
        return np.ones((n, h, w), dtype=bool)
    if mode == "roi":
        return np.broadcast_to(roi_mask_bool[None, :, :], (n, h, w)).copy()
    if mode == "brightness":
        return (gt[..., 1] >= float(ratio_brightness_g_min))
    raise ValueError(f"Unknown ratio_mask_effective: {ratio_mask_effective}")


def _ratio_loss_value_np(
    pred_img: np.ndarray,
    gt_img: np.ndarray,
    *,
    ratio_mode: str,
    ratio_eps: float,
    ratio_denom_min: Optional[float],
    ratio_valid_min_g: float,
    ratio_mask_effective: str,
    ratio_brightness_g_min: float,
    rgmean_form: str,
    roi_mask_bool: np.ndarray,
) -> float:
    p = np.clip(np.asarray(pred_img, dtype=np.float32), 0.0, 1.0)
    g = np.clip(np.asarray(gt_img, dtype=np.float32), 0.0, 1.0)
    mask = _resolve_ratio_mask_bool(
        g[None, ...],
        ratio_mask_effective=ratio_mask_effective,
        roi_mask_bool=roi_mask_bool,
        ratio_brightness_g_min=ratio_brightness_g_min,
    )[0]
    eps = float(ratio_eps)
    mode = str(ratio_mode).strip().lower()
    if mode == "pixel":
        valid = (g[..., 1] >= float(ratio_valid_min_g))
        eff = mask & valid
        if not np.any(eff):
            return 0.0
        err = p[..., 0] * g[..., 1] - g[..., 0] * p[..., 1]
        denom = g[..., 0] * g[..., 1] + eps
        if ratio_denom_min is not None:
            denom = np.maximum(denom, float(max(eps, float(ratio_denom_min))))
        err2 = (err * err) / denom
        return float(np.mean(err2[eff]))

    if mode == "roi_mean":
        eff = mask
        if not np.any(eff):
            return 0.0
        r_pred = float(np.mean(p[..., 0][eff]))
        g_pred = float(np.mean(p[..., 1][eff]))
        r_gt = float(np.mean(g[..., 0][eff]))
        g_gt = float(np.mean(g[..., 1][eff]))
        if g_gt < float(ratio_valid_min_g):
            return 0.0
        if str(rgmean_form).strip().lower() == "l2":
            rg_pred = r_pred / (g_pred + eps)
            rg_gt = r_gt / (g_gt + eps)
            return float((rg_pred - rg_gt) ** 2)
        d_pred = np.log(r_pred + eps) - np.log(g_pred + eps)
        d_gt = np.log(r_gt + eps) - np.log(g_gt + eps)
        return float((d_pred - d_gt) ** 2)

    raise ValueError(f"Unknown ratio_mode: {ratio_mode}")


def _compute_ratio_debug(
    *,
    gt_eval: np.ndarray,
    roi_mask_bool: np.ndarray,
    ratio_eps: float,
    ratio_denom_min: Optional[float],
    ratio_valid_min_g: float,
    ratio_mode: str,
    ratio_mask_effective: str,
    ratio_brightness_g_min: float,
    rgmean_form: str,
    roi_radius: int,
    ratio_debug_zero_error: bool,
) -> Dict[str, Any]:
    eps = float(ratio_eps)
    g = np.clip(np.asarray(gt_eval, dtype=np.float32), 0.0, 1.0)
    denom = g[..., 0] * g[..., 1] + eps
    inv = 1.0 / np.maximum(denom, 1e-30)
    denom_full = _quantile_stats(denom)
    denom_roi = _quantile_stats(denom[:, roi_mask_bool])
    inv_roi = _quantile_stats(inv[:, roi_mask_bool])
    out: Dict[str, Any] = {
        "denom_stats_full": denom_full,
        "denom_stats_roi": denom_roi,
        "inv_denom_stats_roi": inv_roi,
        "denom_min_suggest": {
            "p1": float(denom_roi.get("p1", float("nan"))),
            "p5": float(denom_roi.get("p5", float("nan"))),
            "source": "denom_stats_roi",
        },
    }
    if not bool(ratio_debug_zero_error):
        out["zero_error_sanity"] = None
        return out

    losses = [
        _ratio_loss_value_np(
            pred_img=g[i],
            gt_img=g[i],
            ratio_mode=ratio_mode,
            ratio_eps=eps,
            ratio_denom_min=ratio_denom_min,
            ratio_valid_min_g=ratio_valid_min_g,
            ratio_mask_effective=ratio_mask_effective,
            ratio_brightness_g_min=ratio_brightness_g_min,
            rgmean_form=rgmean_form,
            roi_mask_bool=roi_mask_bool,
        )
        for i in range(g.shape[0])
    ]
    out["zero_error_sanity"] = {
        "enabled": True,
        "mode": str(ratio_mode),
        "mask_effective": str(ratio_mask_effective),
        "clamp_applied": True,
        "ratio_eps": float(eps),
        "ratio_denom_min": (None if ratio_denom_min is None else float(ratio_denom_min)),
        "ratio_valid_min_g": float(ratio_valid_min_g),
        "roi_radius": int(roi_radius),
        "rgmean_form": str(rgmean_form),
        "loss_stats": _quantile_stats(np.asarray(losses, dtype=np.float64)),
    }
    return out


def _load_ref_pool(
    ref_pool_npz: Optional[Path],
    ref_pool_dir: Optional[Path],
    h: int,
    w: int,
) -> Dict[str, Any]:
    if ref_pool_npz is not None and ref_pool_dir is not None:
        raise ValueError("Only one of --ref-pool-npz or --ref-pool-dir can be set.")

    pool_refs: List[np.ndarray] = []
    pool_chips: List[np.ndarray] = []
    loaded_paths: List[str] = []

    def _load_one(path: Path) -> None:
        payload = np.load(path.resolve(), allow_pickle=True)
        if "ref_in" not in payload.files:
            return
        ref_arr = _bgr9_to_rgb9_stack_batch(_normalize_float01(payload["ref_in"]))
        if ref_arr.ndim != 4 or ref_arr.shape[3] != 9:
            return
        if ref_arr.shape[1] != h or ref_arr.shape[2] != w:
            return
        n = int(ref_arr.shape[0])
        chips_arr, ok_chips = _extract_trace_array(payload, "trace_chip_id", n)
        chips = chips_arr if ok_chips and chips_arr is not None else np.asarray([""] * n, dtype=object)
        pool_refs.append(ref_arr.astype(np.float32, copy=False))
        pool_chips.append(np.asarray(chips, dtype=object))
        loaded_paths.append(str(path.resolve()))

    if ref_pool_npz is not None:
        if not ref_pool_npz.exists():
            raise FileNotFoundError(f"ref pool npz not found: {ref_pool_npz}")
        _load_one(ref_pool_npz)
    elif ref_pool_dir is not None:
        if not ref_pool_dir.exists():
            raise FileNotFoundError(f"ref pool dir not found: {ref_pool_dir}")
        for p in sorted(ref_pool_dir.rglob("*.npz")):
            _load_one(p)

    if not pool_refs:
        return {"ref": None, "chips": None, "paths": loaded_paths, "n_rows": 0}

    ref_cat = np.concatenate(pool_refs, axis=0)
    chip_cat = np.concatenate(pool_chips, axis=0)
    return {
        "ref": ref_cat,
        "chips": chip_cat,
        "paths": loaded_paths,
        "n_rows": int(ref_cat.shape[0]),
    }


def _load_label_pool(
    label_pool_npz: Optional[Path],
    label_pool_dir: Optional[Path],
    h: int,
    w: int,
) -> Dict[str, Any]:
    if label_pool_npz is not None and label_pool_dir is not None:
        raise ValueError("Only one of --label-pool-npz or --label-pool-dir can be set.")

    loaded_paths: List[str] = []
    labels_list: List[np.ndarray] = []
    chips_list: List[np.ndarray] = []
    gt_list: List[np.ndarray] = []
    has_gt = True

    def _load_one(path: Path) -> None:
        nonlocal has_gt
        payload = np.load(path.resolve(), allow_pickle=True)
        if "labels" not in payload.files or "trace_chip_id" not in payload.files:
            return
        labels = _bgr3_to_rgb3_batch(_normalize_float01(payload["labels"]))
        if labels.ndim != 4 or labels.shape[3] != 3:
            return
        if labels.shape[1] != h or labels.shape[2] != w:
            return
        n = int(labels.shape[0])
        chips_arr, ok_chips = _extract_trace_array(payload, "trace_chip_id", n)
        if not ok_chips or chips_arr is None:
            return
        gt_arr, ok_gt = _extract_trace_array(payload, "trace_gt_index", n)
        if not ok_gt or gt_arr is None:
            has_gt = False
            gt_arr = np.asarray([""] * n, dtype=object)
        labels_list.append(labels.astype(np.float32, copy=False))
        chips_list.append(np.asarray(chips_arr, dtype=object))
        gt_list.append(np.asarray(gt_arr, dtype=object))
        loaded_paths.append(str(path.resolve()))

    if label_pool_npz is not None:
        if not label_pool_npz.exists():
            raise FileNotFoundError(f"label pool npz not found: {label_pool_npz}")
        _load_one(label_pool_npz)
    elif label_pool_dir is not None:
        if not label_pool_dir.exists():
            raise FileNotFoundError(f"label pool dir not found: {label_pool_dir}")
        for p in sorted(label_pool_dir.rglob("*.npz")):
            _load_one(p)

    if not labels_list:
        return {
            "labels": None,
            "trace_chip_id": None,
            "trace_gt_index": None,
            "paths": loaded_paths,
            "n_rows": 0,
            "unique_chip_count": 0,
            "unique_gt_count": 0,
            "required_fields_ok": False,
        }

    labels_cat = np.concatenate(labels_list, axis=0)
    chips_cat = np.concatenate(chips_list, axis=0)
    gt_cat = np.concatenate(gt_list, axis=0)
    unique_chip_count = int(len(set(str(x) for x in chips_cat.tolist() if str(x))))
    unique_gt_count = int(len(set(str(x) for x in gt_cat.tolist() if str(x))))
    return {
        "labels": labels_cat,
        "trace_chip_id": chips_cat,
        "trace_gt_index": (gt_cat if has_gt else None),
        "paths": loaded_paths,
        "n_rows": int(labels_cat.shape[0]),
        "unique_chip_count": unique_chip_count,
        "unique_gt_count": unique_gt_count,
        "required_fields_ok": True,
    }


def _select_ref_batch(
    ref_mode: str,
    ref_raw: np.ndarray,
    chip_ids: np.ndarray,
    seed: int,
    ref_pool: Dict[str, Any],
    strict_ref_mode: bool,
) -> Dict[str, Any]:
    n = int(ref_raw.shape[0])
    idx = np.arange(n, dtype=np.int64)
    mode = str(ref_mode).strip().lower()
    chips = np.asarray(chip_ids, dtype=object)
    if chips.shape[0] != n:
        chips = np.asarray([""] * n, dtype=object)
    rng = np.random.default_rng(int(seed))

    out = {
        "ref": ref_raw.copy(),
        "source_index": idx.copy(),
        "source_kind": "self",
        "requested_ref_mode": mode,
        "executed_ref_mode": mode,
        "ref_shuffle_requested": bool(mode in ("shuffle_same_chip", "shuffle_cross_chip")),
        "ref_shuffle_executed": bool(mode in ("shuffle_same_chip", "shuffle_cross_chip")),
        "ref_shuffle_strategy": "none",
        "ref_shuffle_applied_count": 0,
        "ref_shuffle_total_count": int(n),
        "ref_shuffle_applied_fraction": 0.0,
        "ref_shuffle_reason": LS_REASON_OK,
        "audit_flags": [],
        "crosschip_unavailable": False,
        "ref_pool_path": (None if not ref_pool.get("paths") else ",".join(ref_pool.get("paths", []))),
        "ref_pool_n_rows": int(ref_pool.get("n_rows", 0)),
        "ref_pool_candidate_count_total": 0,
        "ref_pool_candidate_count_used": 0,
        "ref_pool_sampling": None,
    }

    if mode == "normal":
        return out

    if mode == "zero":
        out["ref"] = np.zeros_like(ref_raw, dtype=np.float32)
        out["source_kind"] = "zero"
        out["source_index"] = np.full((n,), -1, dtype=np.int64)
        out["ref_shuffle_executed"] = False
        return out

    if mode == "shuffle_same_chip":
        map_idx = idx.copy()
        for c in sorted(set(str(x) for x in chips.tolist())):
            g = np.where(chips == c)[0].astype(np.int64)
            if g.size <= 1:
                continue
            perm = g.copy()
            rng.shuffle(perm)
            if np.any(perm == g):
                perm = np.roll(g, -1)
            map_idx[g] = perm
        out["source_index"] = map_idx
        out["ref"] = ref_raw[map_idx].copy()
        out["source_kind"] = "self"
        out["ref_shuffle_strategy"] = "batch_perm"
        applied = (map_idx != idx)
        out["ref_shuffle_applied_count"] = int(np.sum(applied))
        out["ref_shuffle_applied_fraction"] = float(np.mean(applied.astype(np.float32))) if n > 0 else 0.0
        if out["ref_shuffle_applied_count"] <= 0:
            out["ref_shuffle_reason"] = LS_REASON_NO_CANDIDATE_AFTER_FILTER
        return out

    if mode != "shuffle_cross_chip":
        raise ValueError(f"Unsupported --ref-mode: {ref_mode}")

    pool_ref = ref_pool.get("ref", None)
    pool_chips = ref_pool.get("chips", None)
    use_pool = bool(pool_ref is not None and pool_chips is not None and int(ref_pool.get("n_rows", 0)) > 0)
    src_ref = pool_ref if use_pool else ref_raw
    src_chips = np.asarray(pool_chips if use_pool else chips, dtype=object)
    source_kind = "pool" if use_pool else "self"

    picked = np.zeros((n,), dtype=np.int64)
    candidate_sizes: List[int] = []
    for i in range(n):
        c = str(chips[i])
        cand = np.where(src_chips != c)[0].astype(np.int64)
        candidate_sizes.append(int(cand.size))
        if cand.size <= 0:
            out["crosschip_unavailable"] = True
            out["audit_flags"].append("AUDIT_CROSS_CHIP_UNAVAILABLE")
            break
        picked[i] = int(cand[int(rng.integers(0, cand.size))])

    if not out["crosschip_unavailable"]:
        out["source_index"] = (picked + n).astype(np.int64) if source_kind == "pool" else picked
        out["ref"] = src_ref[picked].copy().astype(np.float32, copy=False)
        out["source_kind"] = source_kind
        out["ref_pool_candidate_count_total"] = int(np.sum(candidate_sizes))
        out["ref_pool_candidate_count_used"] = int(np.unique(picked).shape[0])
        out["ref_pool_sampling"] = "uniform_random_per_sample_different_chip"
        out["ref_shuffle_strategy"] = "dataset_swap"
        applied = (out["source_index"] != idx)
        out["ref_shuffle_applied_count"] = int(np.sum(applied))
        out["ref_shuffle_applied_fraction"] = float(np.mean(applied.astype(np.float32))) if n > 0 else 0.0
        return out

    if bool(strict_ref_mode):
        raise RuntimeError("cross-chip ref shuffle unavailable: no different-chip candidates")

    out["executed_ref_mode"] = "shuffle_same_chip"
    map_idx = idx.copy()
    for c in sorted(set(str(x) for x in chips.tolist())):
        g = np.where(chips == c)[0].astype(np.int64)
        if g.size <= 1:
            continue
        perm = g.copy()
        rng.shuffle(perm)
        if np.any(perm == g):
            perm = np.roll(g, -1)
        map_idx[g] = perm
    out["source_index"] = map_idx
    out["ref"] = ref_raw[map_idx].copy()
    out["source_kind"] = "self"
    out["ref_pool_candidate_count_total"] = int(np.sum(candidate_sizes))
    out["ref_pool_candidate_count_used"] = 0
    out["ref_pool_sampling"] = "fallback_shuffle_same_chip"
    out["ref_shuffle_strategy"] = "batch_perm"
    out["ref_shuffle_reason"] = LS_REASON_NO_CANDIDATE_AFTER_FILTER
    applied = (map_idx != idx)
    out["ref_shuffle_applied_count"] = int(np.sum(applied))
    out["ref_shuffle_applied_fraction"] = float(np.mean(applied.astype(np.float32))) if n > 0 else 0.0
    return out


def _build_farthest_map(
    labels_all: np.ndarray,
    trace_gt_index_all: np.ndarray,
    roi_mask_bool: np.ndarray,
) -> Dict[str, Any]:
    gt_arr = np.asarray(trace_gt_index_all)
    unique_gt = sorted(set(str(x) for x in gt_arr.tolist()))
    if len(unique_gt) <= 1:
        raise LabelShuffleBuildError(LS_REASON_ONLY_ONE_GT_CLASS, "ONLY_ONE_GT_CLASS: farthest map needs >=2 classes")

    template_source_indices: Dict[str, int] = {}
    for g in unique_gt:
        cls_idx = np.where(gt_arr.astype(str) == str(g))[0].astype(np.int64)
        if cls_idx.size <= 0:
            continue
        template_source_indices[str(g)] = int(np.min(cls_idx))

    if len(template_source_indices) <= 1:
        raise LabelShuffleBuildError(LS_REASON_ONLY_ONE_GT_CLASS, "ONLY_ONE_GT_CLASS: template_source_indices has <=1 class")

    gt_order = sorted(template_source_indices.keys())
    m = len(gt_order)
    dist = np.zeros((m, m), dtype=np.float64)
    for i, gi in enumerate(gt_order):
        ai = labels_all[int(template_source_indices[gi])]
        for j, gj in enumerate(gt_order):
            if i == j:
                continue
            bj = labels_all[int(template_source_indices[gj])]
            dist[i, j] = _roi_mse_np(ai, bj, roi_mask_bool)

    farthest_map: Dict[str, str] = {}
    for i, gi in enumerate(gt_order):
        row = dist[i].copy()
        row[i] = -1.0
        j = int(np.argmax(row))
        farthest_map[str(gi)] = str(gt_order[j])

    return {
        "template_source_indices": template_source_indices,
        "farthest_map": farthest_map,
        "roi_radius_used": None,
        "dtype": "float32",
        "clamp_applied": True,
    }


def _build_label_source_assignment(
    *,
    labels_all: np.ndarray,
    eval_indices: np.ndarray,
    batch_size: int,
    label_shuffle_requested: bool,
    label_shuffle_mode: str,
    shuffle_seed: int,
    strict_label_shuffle: bool,
    trace_gt_index_all: Optional[np.ndarray],
    has_trace_gt_index: bool,
    trace_chip_id_all: Optional[np.ndarray],
    has_trace_chip_id: bool,
    roi_mask_bool: np.ndarray,
    roi_radius: int,
    label_pool: Dict[str, Any],
    label_pool_allow_same_chip: bool,
    label_pool_sample: str,
    label_pool_topk: int,
    label_pool_max_candidates: int,
) -> Dict[str, Any]:
    eval_indices = np.asarray(eval_indices, dtype=np.int64)
    n_eval = int(eval_indices.shape[0])
    local_idx = np.arange(n_eval, dtype=np.int64)

    req_mode = str(label_shuffle_mode).strip().lower()
    if label_shuffle_requested and req_mode == "none":
        req_mode = "any"

    if not label_shuffle_requested and req_mode == "none":
        src_global = eval_indices.copy()
        return {
            "label_source_global_index": src_global,
            "label_source_pool_index": np.full((n_eval,), -1, dtype=np.int64),
            "label_source_kind": "self",
            "label_source_encoded": src_global.copy(),
            "label_source_labels": labels_all[src_global].copy(),
            "label_shuffle_requested": False,
            "label_shuffle_requested_mode": "none",
            "label_shuffle_executed_mode": "none",
            "label_shuffle_executed_mode_reason": LS_REASON_OK,
            "label_shuffle_strategy": "none",
            "label_shuffle_applied": False,
            "label_shuffle_applied_count": 0,
            "label_shuffle_total_count": int(n_eval),
            "label_shuffle_applied_fraction": 0.0 if n_eval > 0 else 0.0,
            "label_shuffle_gtindex_change_fraction": 0.0 if n_eval > 0 else 0.0,
            "label_shuffle_perm_checksum": (hashlib.sha1(src_global.tobytes()).hexdigest() if n_eval > 0 else None),
            "label_shuffle_warnings": [],
            "label_shuffle_farthest": None,
            "label_pool_used": False,
            "label_pool_path": None,
            "label_pool_n_rows": int(label_pool.get("n_rows", 0)),
            "label_pool_unique_chip_count": int(label_pool.get("unique_chip_count", 0)),
            "label_pool_unique_gt_count": int(label_pool.get("unique_gt_count", 0)),
            "label_pool_candidate_count_total": 0,
            "label_pool_candidate_count_used": 0,
            "label_pool_allow_same_chip": bool(label_pool_allow_same_chip),
            "label_pool_sample_strategy": "none",
            "label_pool_topk": int(max(1, int(label_pool_topk))),
            "label_pool_max_candidates": int(max(0, int(label_pool_max_candidates))),
            "label_pool_candidate_count_before_cap_total": 0,
            "label_pool_candidate_count_after_cap_total": 0,
            "label_pool_selected_mse_roi": _stats(np.asarray([], dtype=np.float64)),
            "label_pool_tiebreaker": "min_global_index",
            "label_pool_tie_count": 0,
        }

    warnings: List[str] = []

    def _fallback(reason: str, warn_msg: str) -> Dict[str, Any]:
        if strict_label_shuffle:
            raise LabelShuffleBuildError(reason, f"{reason}: {warn_msg}")
        src_global = eval_indices.copy()
        warnings.append(f"{reason}: {warn_msg}")
        return {
            "label_source_global_index": src_global,
            "label_source_pool_index": np.full((n_eval,), -1, dtype=np.int64),
            "label_source_kind": "self",
            "label_source_encoded": src_global.copy(),
            "label_source_labels": labels_all[src_global].copy(),
            "label_shuffle_requested": True,
            "label_shuffle_requested_mode": req_mode,
            "label_shuffle_executed_mode": "none",
            "label_shuffle_executed_mode_reason": reason,
            "label_shuffle_strategy": "none",
            "label_shuffle_applied": False,
            "label_shuffle_applied_count": 0,
            "label_shuffle_total_count": int(n_eval),
            "label_shuffle_applied_fraction": 0.0 if n_eval > 0 else 0.0,
            "label_shuffle_gtindex_change_fraction": float("nan"),
            "label_shuffle_perm_checksum": (hashlib.sha1(src_global.tobytes()).hexdigest() if n_eval > 0 else None),
            "label_shuffle_warnings": warnings,
            "label_shuffle_farthest": None,
            "label_pool_used": bool(req_mode in ("cross_chip_pool", "cross_chip_pool_farthest")),
            "label_pool_path": (None if not label_pool.get("paths") else ",".join(label_pool.get("paths", []))),
            "label_pool_n_rows": int(label_pool.get("n_rows", 0)),
            "label_pool_unique_chip_count": int(label_pool.get("unique_chip_count", 0)),
            "label_pool_unique_gt_count": int(label_pool.get("unique_gt_count", 0)),
            "label_pool_candidate_count_total": 0,
            "label_pool_candidate_count_used": 0,
            "label_pool_allow_same_chip": bool(label_pool_allow_same_chip),
            "label_pool_sample_strategy": "none",
            "label_pool_topk": int(max(1, int(label_pool_topk))),
            "label_pool_max_candidates": int(max(0, int(label_pool_max_candidates))),
            "label_pool_candidate_count_before_cap_total": 0,
            "label_pool_candidate_count_after_cap_total": 0,
            "label_pool_selected_mse_roi": _stats(np.asarray([], dtype=np.float64)),
            "label_pool_tiebreaker": "min_global_index",
            "label_pool_tie_count": 0,
        }

    if req_mode not in ("any", "cross_gtindex", "cross_gtindex_farthest", "cross_chip_pool", "cross_chip_pool_farthest"):
        return _fallback(LS_REASON_NO_CANDIDATE_AFTER_FILTER, f"unsupported label_shuffle_mode={req_mode}")

    rng = np.random.default_rng(int(shuffle_seed))
    src_global = np.zeros((n_eval,), dtype=np.int64)
    src_pool = np.full((n_eval,), -1, dtype=np.int64)
    source_kind = "self"
    strategy = "none"
    pool_sample_strategy = "none"
    farthest_payload: Optional[Dict[str, Any]] = None
    candidate_total = 0
    candidate_used_set = set()
    candidate_before_cap_total = 0
    candidate_after_cap_total = 0
    tie_count = 0
    selected_mse_values: List[float] = []
    topk_used = int(max(1, int(label_pool_topk)))
    max_candidates_used = int(max(0, int(label_pool_max_candidates)))

    gt_arr = np.asarray(trace_gt_index_all, dtype=object) if (has_trace_gt_index and trace_gt_index_all is not None) else None
    chip_arr = np.asarray(trace_chip_id_all, dtype=object) if (has_trace_chip_id and trace_chip_id_all is not None) else None

    if req_mode == "any":
        strategy = "batch_perm"
        bs = int(max(1, batch_size))
        map_local = local_idx.copy()
        used_dataset_swap = False
        for s in range(0, n_eval, bs):
            e = min(n_eval, s + bs)
            block = np.arange(s, e, dtype=np.int64)
            m = int(block.shape[0])
            if m <= 0:
                continue
            if m > 1:
                perm = rng.permutation(m)
                mapped = block[perm]
                if np.any(mapped == block):
                    mapped = np.roll(block, -1)
                map_local[block] = mapped
            else:
                i = int(block[0])
                if n_eval > 1:
                    pick = int(rng.integers(0, n_eval - 1))
                    if pick >= i:
                        pick += 1
                    map_local[i] = pick
                    used_dataset_swap = True
        src_global = eval_indices[map_local]
        strategy = "dataset_swap" if used_dataset_swap and n_eval <= 1 else "batch_perm"

    elif req_mode == "cross_gtindex":
        if gt_arr is None:
            return _fallback(LS_REASON_MISSING_TRACE_GT_INDEX, "trace_gt_index is required for cross_gtindex")
        eval_gt = gt_arr[eval_indices].astype(str)
        uniq = sorted(set(eval_gt.tolist()))
        if len(uniq) <= 1:
            return _fallback(LS_REASON_ONLY_ONE_GT_CLASS, "need >=2 gt classes for cross_gtindex")
        strategy = "dataset_swap"
        gt_all_str = gt_arr.astype(str)
        for i in range(n_eval):
            g = str(eval_gt[i])
            cand = np.where(gt_all_str != g)[0].astype(np.int64)
            candidate_total += int(cand.size)
            if cand.size <= 0:
                return _fallback(LS_REASON_NO_CANDIDATE_AFTER_FILTER, "no candidate with different gt_index")
            pick = int(cand[int(rng.integers(0, cand.size))])
            src_global[i] = pick
            candidate_used_set.add(pick)

    elif req_mode == "cross_gtindex_farthest":
        if gt_arr is None:
            return _fallback(LS_REASON_MISSING_TRACE_GT_INDEX, "trace_gt_index is required for cross_gtindex_farthest")
        gt_all_str = gt_arr.astype(str)
        try:
            farthest_payload = _build_farthest_map(
                labels_all=labels_all,
                trace_gt_index_all=gt_all_str,
                roi_mask_bool=roi_mask_bool,
            )
        except LabelShuffleBuildError as e:
            return _fallback(e.reason, str(e))
        if farthest_payload is None:
            return _fallback(LS_REASON_NO_CANDIDATE_AFTER_FILTER, "failed to build farthest payload")
        farthest_payload["roi_radius_used"] = int(roi_radius)
        eval_gt = gt_all_str[eval_indices]
        fmap = {str(k): str(v) for k, v in (farthest_payload.get("farthest_map", {}) or {}).items()}
        strategy = "dataset_swap"
        for i in range(n_eval):
            g = str(eval_gt[i])
            if g not in fmap:
                return _fallback(LS_REASON_NO_CANDIDATE_AFTER_FILTER, f"gt_index {g} not in farthest_map")
            tgt_g = str(fmap[g])
            cand = np.where(gt_all_str == tgt_g)[0].astype(np.int64)
            candidate_total += int(cand.size)
            if cand.size <= 0:
                return _fallback(LS_REASON_NO_CANDIDATE_AFTER_FILTER, f"no candidate for farthest gt_index={tgt_g}")
            pick = int(cand[int(rng.integers(0, cand.size))])
            src_global[i] = pick
            candidate_used_set.add(pick)

    elif req_mode in ("cross_chip_pool", "cross_chip_pool_farthest"):
        if chip_arr is None:
            return _fallback(LS_REASON_MISSING_TRACE_CHIP_ID, "trace_chip_id is required for cross_chip_pool(_farthest)")
        if not bool(label_pool.get("required_fields_ok", False)):
            return _fallback(LS_REASON_POOL_MISSING_REQUIRED_FIELDS, "label pool missing labels/trace_chip_id")
        pool_labels = label_pool.get("labels", None)
        pool_chips = label_pool.get("trace_chip_id", None)
        if pool_labels is None or pool_chips is None or int(label_pool.get("n_rows", 0)) <= 0:
            return _fallback(LS_REASON_POOL_EMPTY, "label pool empty")
        pool_labels = np.asarray(pool_labels, dtype=np.float32)
        pool_chips = np.asarray(pool_chips, dtype=object)
        source_kind = "pool"
        strategy = "dataset_swap"
        if req_mode == "cross_chip_pool_farthest":
            pool_sample_strategy = "farthest"
        else:
            pool_sample_strategy = str(label_pool_sample).strip().lower()
        if pool_sample_strategy not in ("random", "farthest", "topk_farthest"):
            return _fallback(LS_REASON_NO_CANDIDATE_AFTER_FILTER, f"unsupported label_pool_sample={pool_sample_strategy}")
        for i in range(n_eval):
            c = str(chip_arr[int(eval_indices[i])])
            if bool(label_pool_allow_same_chip):
                cand = np.arange(pool_labels.shape[0], dtype=np.int64)
            else:
                cand = np.where(pool_chips.astype(str) != c)[0].astype(np.int64)
            candidate_before_cap_total += int(cand.size)
            if max_candidates_used > 0 and cand.size > max_candidates_used:
                cand = np.sort(cand)[:max_candidates_used]
            candidate_after_cap_total += int(cand.size)
            candidate_total += int(cand.size)
            if cand.size <= 0:
                return _fallback(LS_REASON_NO_CANDIDATE_AFTER_FILTER, f"no pool candidate after chip filter for chip={c}")
            cur_gt = labels_all[int(eval_indices[i])]
            if pool_sample_strategy == "random":
                pick = int(cand[int(rng.integers(0, cand.size))])
                selected_mse_values.append(float(_roi_mse_np(cur_gt, pool_labels[int(pick)], roi_mask_bool)))
            else:
                mse_vals = np.asarray([_roi_mse_np(cur_gt, pool_labels[int(ci)], roi_mask_bool) for ci in cand], dtype=np.float64)
                if pool_sample_strategy == "farthest":
                    max_val = float(np.max(mse_vals))
                    tie_local = np.where(np.isclose(mse_vals, max_val, rtol=0.0, atol=1e-12))[0]
                    tie_globals = np.sort(cand[tie_local])
                    if tie_globals.size > 1:
                        tie_count += 1
                    pick = int(tie_globals[0])
                    selected_mse_values.append(max_val)
                else:
                    order = np.argsort(-mse_vals, kind="mergesort")
                    topk_idx = order[: min(len(order), topk_used)]
                    chosen_local = int(topk_idx[int(rng.integers(0, len(topk_idx)))])
                    pick = int(cand[chosen_local])
                    selected_mse_values.append(float(mse_vals[chosen_local]))
            src_pool[i] = pick
            candidate_used_set.add(pick)

    if source_kind == "self":
        labels_sel = labels_all[src_global].copy()
        encoded = src_global.copy()
        applied_mask = (src_global != eval_indices)
    else:
        pool_labels = np.asarray(label_pool.get("labels"), dtype=np.float32)
        labels_sel = pool_labels[src_pool].copy()
        encoded = -1 - src_pool
        applied_mask = np.ones((n_eval,), dtype=bool)

    applied_count = int(np.sum(applied_mask))
    applied_fraction = float(applied_count / max(1, n_eval))
    applied = bool(applied_count > 0 and applied_fraction >= 0.999999)

    gt_change_fraction = float("nan")
    if has_trace_gt_index and gt_arr is not None:
        gt_eval = gt_arr[eval_indices].astype(str)
        if source_kind == "self":
            gt_src = gt_arr[src_global].astype(str)
            gt_change_fraction = float(np.mean((gt_src != gt_eval).astype(np.float32))) if n_eval > 0 else 0.0
        else:
            pool_gt = label_pool.get("trace_gt_index", None)
            if pool_gt is not None:
                gt_src = np.asarray(pool_gt, dtype=object)[src_pool].astype(str)
                gt_change_fraction = float(np.mean((gt_src != gt_eval).astype(np.float32))) if n_eval > 0 else 0.0

    checksum = hashlib.sha1(encoded.tobytes()).hexdigest() if n_eval > 0 else None
    return {
        "label_source_global_index": src_global,
        "label_source_pool_index": src_pool,
        "label_source_kind": source_kind,
        "label_source_encoded": encoded,
        "label_source_labels": labels_sel,
        "label_shuffle_requested": True,
        "label_shuffle_requested_mode": req_mode,
        "label_shuffle_executed_mode": req_mode,
        "label_shuffle_executed_mode_reason": LS_REASON_OK,
        "label_shuffle_strategy": strategy,
        "label_shuffle_applied": bool(applied),
        "label_shuffle_applied_count": int(applied_count),
        "label_shuffle_total_count": int(n_eval),
        "label_shuffle_applied_fraction": float(applied_fraction),
        "label_shuffle_gtindex_change_fraction": gt_change_fraction,
        "label_shuffle_perm_checksum": checksum,
        "label_shuffle_warnings": warnings,
        "label_shuffle_farthest": farthest_payload,
        "label_pool_used": bool(source_kind == "pool"),
        "label_pool_path": (None if not label_pool.get("paths") else ",".join(label_pool.get("paths", []))),
        "label_pool_n_rows": int(label_pool.get("n_rows", 0)),
        "label_pool_unique_chip_count": int(label_pool.get("unique_chip_count", 0)),
        "label_pool_unique_gt_count": int(label_pool.get("unique_gt_count", 0)),
        "label_pool_candidate_count_total": int(candidate_total),
        "label_pool_candidate_count_used": int(len(candidate_used_set)),
        "label_pool_allow_same_chip": bool(label_pool_allow_same_chip),
        "label_pool_sample_strategy": str(pool_sample_strategy if source_kind == "pool" else "none"),
        "label_pool_topk": int(topk_used),
        "label_pool_max_candidates": int(max_candidates_used),
        "label_pool_candidate_count_before_cap_total": int(candidate_before_cap_total),
        "label_pool_candidate_count_after_cap_total": int(candidate_after_cap_total),
        "label_pool_selected_mse_roi": _stats(np.asarray(selected_mse_values, dtype=np.float64)),
        "label_pool_tiebreaker": "min_global_index",
        "label_pool_tie_count": int(tie_count),
    }


def _compute_gt_retrieval(
    *,
    pred_eval: np.ndarray,
    eval_global_indices_used: np.ndarray,
    labels_all: np.ndarray,
    trace_gt_index_all: Optional[np.ndarray],
    has_trace_gt_index: bool,
    roi_mask_bool: np.ndarray,
) -> Dict[str, Any]:
    if not has_trace_gt_index or trace_gt_index_all is None:
        return {
            "enabled": False,
            "disabled_reason": LS_REASON_MISSING_TRACE_GT_INDEX,
            "template_count": 0,
            "template_gt_indices": [],
            "template_source_indices": {},
            "n_eval_samples_used": int(pred_eval.shape[0]),
        }

    gt_all = np.asarray(trace_gt_index_all, dtype=object).astype(str)
    uniq = sorted(set(gt_all.tolist()))
    if len(uniq) <= 0:
        return {
            "enabled": False,
            "disabled_reason": LS_REASON_ONLY_ONE_GT_CLASS,
            "template_count": 0,
            "template_gt_indices": [],
            "template_source_indices": {},
            "n_eval_samples_used": int(pred_eval.shape[0]),
        }

    template_source_indices: Dict[str, int] = {}
    for g in uniq:
        cand = np.where(gt_all == str(g))[0].astype(np.int64)
        if cand.size > 0:
            template_source_indices[str(g)] = int(np.min(cand))

    tpl_keys = sorted(template_source_indices.keys())
    tpl_labels = np.stack([labels_all[int(template_source_indices[g])] for g in tpl_keys], axis=0)

    n_eval = int(pred_eval.shape[0])
    if n_eval <= 0:
        return {
            "enabled": True,
            "disabled_reason": LS_REASON_OK,
            "template_count": int(len(tpl_keys)),
            "template_gt_indices": tpl_keys,
            "template_source_indices": template_source_indices,
            "n_eval_samples_used": 0,
            "top1_acc": float("nan"),
            "top2_acc": float("nan"),
            "margin_p50": float("nan"),
            "margin_p95": float("nan"),
            "top1_gt_frequency": float("nan"),
            "top1_gt_hist": {},
            "confusion_matrix": {"labels": tpl_keys, "matrix": []},
        }

    true_gt = gt_all[np.asarray(eval_global_indices_used, dtype=np.int64)]
    m = int(len(tpl_keys))
    mse_mat = np.zeros((n_eval, m), dtype=np.float64)
    for i in range(n_eval):
        p = pred_eval[i]
        for j in range(m):
            mse_mat[i, j] = _roi_mse_np(p, tpl_labels[j], roi_mask_bool)

    best_idx = np.argmin(mse_mat, axis=1)
    if m > 1:
        sort_idx = np.argsort(mse_mat, axis=1)
        second_idx = sort_idx[:, 1]
        margins = mse_mat[np.arange(n_eval), second_idx] - mse_mat[np.arange(n_eval), best_idx]
    else:
        second_idx = best_idx.copy()
        margins = np.zeros((n_eval,), dtype=np.float64)

    pred_gt = np.asarray([tpl_keys[int(j)] for j in best_idx], dtype=object)

    top1 = float(np.mean((pred_gt == true_gt).astype(np.float32))) if n_eval > 0 else float("nan")
    if m > 1:
        top2_hit = []
        for i in range(n_eval):
            candidates = {tpl_keys[int(best_idx[i])], tpl_keys[int(second_idx[i])]}
            top2_hit.append(str(true_gt[i]) in candidates)
        top2 = float(np.mean(np.asarray(top2_hit, dtype=np.float32))) if n_eval > 0 else float("nan")
    else:
        top2 = top1

    hist: Dict[str, int] = {}
    for g in pred_gt.tolist():
        gs = str(g)
        hist[gs] = int(hist.get(gs, 0) + 1)
    top1_freq = (max(hist.values()) / float(n_eval)) if (n_eval > 0 and hist) else float("nan")

    # confusion: rows=true, cols=pred over tpl order
    label_to_pos = {g: i for i, g in enumerate(tpl_keys)}
    conf = np.zeros((m, m), dtype=np.int64)
    for i in range(n_eval):
        t = str(true_gt[i])
        p = str(pred_gt[i])
        if t in label_to_pos and p in label_to_pos:
            conf[label_to_pos[t], label_to_pos[p]] += 1

    return {
        "enabled": True,
        "disabled_reason": LS_REASON_OK,
        "template_count": int(len(tpl_keys)),
        "template_gt_indices": tpl_keys,
        "template_source_indices": template_source_indices,
        "n_eval_samples_used": int(n_eval),
        "top1_acc": float(top1),
        "top2_acc": float(top2),
        "margin_p50": float(np.percentile(margins, 50)) if margins.size > 0 else float("nan"),
        "margin_p95": float(np.percentile(margins, 95)) if margins.size > 0 else float("nan"),
        "top1_gt_frequency": float(top1_freq),
        "top1_gt_hist": {str(k): int(v) for k, v in sorted(hist.items(), key=lambda x: str(x[0]))},
        "confusion_matrix": {
            "labels": tpl_keys,
            "matrix": conf.tolist(),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Stage2 with ROI metrics and RG-ratio diagnostics.")
    parser.add_argument("--npz", type=Path, required=True, help="Evaluation NPZ (e.g., val_real.npz)")
    parser.add_argument("--weights", type=Path, required=False, default=None, help="Model weights path (required when --inference-mode=model)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--device", type=str, default="cuda", help="cuda/cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--roi-radius", type=int, default=20)
    parser.add_argument("--with-ssim", action="store_true", help="Compute optional ROI-SSIM proxy")
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--rg-min-g", type=float, default=0.02, help="Only compute RG rel_err when G_mean_gt >= rg_min_g")
    parser.add_argument("--r-channel-idx", type=int, default=0, help="Channel index used as R for RG metrics.")
    parser.add_argument("--g-channel-idx", type=int, default=1, help="Channel index used as G for RG metrics.")
    parser.add_argument(
        "--rg-denom-floor",
        type=float,
        default=0.0,
        help="Analysis-only floor for RG denominator: G_safe=max(G, rg_denom_floor).",
    )
    parser.add_argument("--ratio-eps", type=float, default=1e-4, help="Ratio-loss epsilon for forensic diagnostics.")
    parser.add_argument("--ratio-valid-min-g", type=float, default=0.02, help="Ratio valid gate threshold for forensic diagnostics.")
    parser.add_argument(
        "--ratio-mode",
        type=str,
        default="pixel",
        choices=["pixel", "roi_mean"],
        help="Forensic ratio loss mode used in ratio_debug and per-sample ratio_loss_value_eval.",
    )
    parser.add_argument(
        "--ratio-mask",
        type=str,
        default="auto",
        choices=["auto", "full", "roi", "brightness"],
        help="Forensic ratio mask mode. auto resolves by use_roi_mask.",
    )
    parser.add_argument("--ratio-brightness-g-min", type=float, default=0.02, help="Brightness mask threshold for ratio diagnostics.")
    parser.add_argument("--ratio-denom-min", type=float, default=None, help="Optional pseudo-ratio denominator floor for diagnostics.")
    parser.add_argument("--rgmean-form", type=str, default="log", choices=["log", "l2"], help="ROI-mean ratio form.")
    parser.add_argument("--use-roi-mask", action="store_true", help="Whether ratio_mask=auto resolves to roi.")
    parser.add_argument("--no-use-roi-mask", dest="use_roi_mask", action="store_false")
    parser.add_argument("--ratio-debug-zero-error", action="store_true", help="Run pred=gt zero-error sanity for ratio diagnostics.")
    parser.add_argument("--no-ratio-debug-zero-error", dest="ratio_debug_zero_error", action="store_false")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap for quick smoke eval")
    parser.add_argument(
        "--ref-mode",
        type=str,
        default="normal",
        choices=["normal", "zero", "shuffle_same_chip", "shuffle_cross_chip"],
        help="Reference ablation mode.",
    )
    parser.add_argument(
        "--signal-mode",
        type=str,
        default="normal",
        choices=["normal", "zero"],
        help="Signal ablation mode.",
    )
    parser.add_argument("--ref-scale", type=float, default=1.0, help="Scale ref_in by factor before model input.")
    parser.add_argument("--label-shuffle", action="store_true", help="Shuffle labels globally for sanity check.")
    parser.add_argument("--no-label-shuffle", dest="label_shuffle", action="store_false")
    parser.add_argument(
        "--label-shuffle-mode",
        type=str,
        default="none",
        choices=["none", "any", "cross_gtindex", "cross_gtindex_farthest", "cross_chip_pool", "cross_chip_pool_farthest"],
        help="Label shuffle mode.",
    )
    parser.add_argument("--label-pool-npz", type=Path, default=None, help="Optional NPZ as label pool for cross_chip_pool.")
    parser.add_argument("--label-pool-dir", type=Path, default=None, help="Optional directory of NPZ files as label pool.")
    parser.add_argument(
        "--label-pool-sample",
        type=str,
        default="random",
        choices=["random", "farthest", "topk_farthest"],
        help="Sampling strategy for cross_chip_pool.",
    )
    parser.add_argument("--label-pool-topk", type=int, default=8, help="Top-K for topk_farthest pool sampling.")
    parser.add_argument("--label-pool-max-candidates", type=int, default=0, help="Max candidates per sample after chip filter (0=unlimited).")
    parser.add_argument("--label-pool-allow-same-chip", action="store_true", help="Allow same-chip labels from pool.")
    parser.add_argument("--no-label-pool-allow-same-chip", dest="label_pool_allow_same_chip", action="store_false")
    parser.add_argument("--exact-match-eps", type=float, default=1e-12, help="Exact-match epsilon for shuffled label == original label.")
    parser.add_argument("--strict-label-shuffle", action="store_true", help="Fail when requested label shuffle mode cannot be applied.")
    parser.add_argument("--no-strict-label-shuffle", dest="strict_label_shuffle", action="store_false")
    parser.add_argument("--shuffle-seed", type=int, default=42, help="Seed for ref/label shuffling.")
    parser.add_argument("--max-batches", type=int, default=0, help="Eval at most N batches (0=all)")
    parser.add_argument("--model-family", type=str, default="ref_unet", choices=["ref_unet", "ccm_affine_v1", "ccm_smallres_v1", "ccm_smallres_v2"], help="Model family")
    parser.add_argument("--ccm-sm-scale", type=float, default=0.1, help="CCM matrix delta scale")
    parser.add_argument("--ccm-sb-scale", type=float, default=0.05, help="CCM bias delta scale")
    parser.add_argument("--delta-small-scale", type=float, default=0.10, help="ccm_smallres_v1 residual amplitude scale")
    parser.add_argument("--g-guardrail-floor", type=float, default=0.02, help="ccm_smallres_v2 G-channel guardrail floor")
    parser.add_argument("--g-guardrail-drop-max", type=float, default=0.05, help="ccm_smallres_v2 max allowed G drop vs pred_ccm")
    parser.add_argument("--g-guardrail-enabled", action="store_true", help="Enable ccm_smallres_v2 G guardrail")
    parser.add_argument("--no-g-guardrail-enabled", dest="g_guardrail_enabled", action="store_false")
    parser.add_argument("--model-output-mode", type=str, default="direct", choices=["direct", "residual"], help="Model output decode mode.")
    parser.add_argument(
        "--inference-mode",
        type=str,
        default="model",
        choices=["model", "no_correction"],
        help="Inference path: model=normal forward; no_correction=pred=target_in.",
    )
    parser.add_argument("--ref-pool-npz", type=Path, default=None, help="Optional NPZ as ref pool for cross-chip shuffle.")
    parser.add_argument("--ref-pool-dir", type=Path, default=None, help="Optional directory of NPZ files as ref pool.")
    parser.add_argument("--strict-ref-mode", action="store_true", help="Fail if requested ref mode cannot be satisfied.")
    parser.add_argument("--no-strict-ref-mode", dest="strict_ref_mode", action="store_false")
    parser.set_defaults(strict_ref_mode=False)
    parser.set_defaults(label_shuffle=False)
    parser.set_defaults(strict_label_shuffle=False)
    parser.set_defaults(label_pool_allow_same_chip=False)
    parser.set_defaults(use_roi_mask=True)
    parser.set_defaults(ratio_debug_zero_error=True)
    parser.set_defaults(g_guardrail_enabled=True)
    args = parser.parse_args()
    try:
        ratio_mask_effective = resolve_ratio_mask_effective(
            ratio_mask_effective=str(args.ratio_mask),
            use_roi_mask=bool(args.use_roi_mask),
        )
    except ValueError as e:
        raise RuntimeError(str(e)) from e
    if args.ratio_denom_min is not None and float(args.ratio_denom_min) <= 0.0:
        raise RuntimeError("--ratio-denom-min must be > 0 when specified.")
    model_family = str(args.model_family).strip().lower()
    if model_family not in ("ref_unet", "ccm_affine_v1", "ccm_smallres_v1", "ccm_smallres_v2"):
        raise RuntimeError(f"Unsupported --model-family={args.model_family}")
    if float(args.ccm_sm_scale) <= 0.0 or float(args.ccm_sb_scale) <= 0.0:
        raise RuntimeError("--ccm-sm-scale/--ccm-sb-scale must be > 0")
    if float(args.delta_small_scale) <= 0.0:
        raise RuntimeError("--delta-small-scale must be > 0")
    if float(args.g_guardrail_floor) < 0.0:
        raise RuntimeError("--g-guardrail-floor must be >= 0")
    if float(args.g_guardrail_drop_max) < 0.0:
        raise RuntimeError("--g-guardrail-drop-max must be >= 0")
    r_channel_idx = int(args.r_channel_idx)
    g_channel_idx = int(args.g_channel_idx)
    if r_channel_idx not in (0, 1, 2):
        raise RuntimeError("--r-channel-idx must be one of {0,1,2}")
    if g_channel_idx not in (0, 1, 2):
        raise RuntimeError("--g-channel-idx must be one of {0,1,2}")
    if r_channel_idx == g_channel_idx:
        raise RuntimeError("--r-channel-idx and --g-channel-idx must be different")
    rg_denom_floor = float(args.rg_denom_floor)
    if rg_denom_floor < 0.0:
        raise RuntimeError("--rg-denom-floor must be >= 0")
    inference_mode = str(args.inference_mode).strip().lower()
    if inference_mode not in ("model", "no_correction"):
        raise RuntimeError(f"Unsupported --inference-mode={args.inference_mode}")

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.npz.resolve(), allow_pickle=True)
    for k in ["target_in", "ref_in", "labels"]:
        if k not in data.files:
            raise RuntimeError(f"Missing key in NPZ: {k}")

    # NPZ stores cv2-native BGR channels; eval normalizes all tensors to RGB.
    signal_all = _bgr3_to_rgb3_batch(_normalize_float01(data["target_in"]))
    ref_all = _bgr9_to_rgb9_stack_batch(_normalize_float01(data["ref_in"]))
    gt_all = _bgr3_to_rgb3_batch(_normalize_float01(data["labels"]))

    if signal_all.ndim != 4 or gt_all.ndim != 4 or ref_all.ndim != 4:
        raise RuntimeError(f"Invalid dims: signal={signal_all.shape}, ref={ref_all.shape}, gt={gt_all.shape}")
    if not (signal_all.shape[0] == ref_all.shape[0] == gt_all.shape[0]):
        raise RuntimeError(f"N mismatch: signal={signal_all.shape}, ref={ref_all.shape}, gt={gt_all.shape}")
    if not (signal_all.shape[1:3] == ref_all.shape[1:3] == gt_all.shape[1:3]):
        raise RuntimeError(f"H/W mismatch: signal={signal_all.shape}, ref={ref_all.shape}, gt={gt_all.shape}")
    if signal_all.shape[3] != 3 or gt_all.shape[3] != 3:
        raise RuntimeError(f"signal/gt channels must be 3: {signal_all.shape}, {gt_all.shape}")
    if ref_all.shape[3] != 9:
        raise RuntimeError(f"ref channels must be 9, got {ref_all.shape}")

    n_all = int(signal_all.shape[0])
    trace_chip_all, has_trace_chip = _extract_trace_array(data, "trace_chip_id", n_all)
    trace_gt_all, has_trace_gt = _extract_trace_array(data, "trace_gt_index", n_all)

    if not has_trace_chip or trace_chip_all is None:
        trace_chip_all = np.asarray([""] * n_all, dtype=object)
    if not has_trace_gt or trace_gt_all is None:
        trace_gt_all = np.asarray([""] * n_all, dtype=object)

    eval_indices = np.arange(n_all, dtype=np.int64)
    if int(args.max_samples) > 0:
        keep = int(min(n_all, max(1, int(args.max_samples))))
        eval_indices = eval_indices[:keep]

    signal_raw = signal_all[eval_indices]
    ref_raw = ref_all[eval_indices]
    gt_raw = gt_all[eval_indices]
    chip_eval = np.asarray(trace_chip_all[eval_indices], dtype=object)

    n_eval = int(signal_raw.shape[0])
    h, w = int(signal_raw.shape[1]), int(signal_raw.shape[2])

    ref_pool = _load_ref_pool(
        ref_pool_npz=args.ref_pool_npz,
        ref_pool_dir=args.ref_pool_dir,
        h=h,
        w=w,
    )
    label_pool = _load_label_pool(
        label_pool_npz=args.label_pool_npz,
        label_pool_dir=args.label_pool_dir,
        h=h,
        w=w,
    )

    ref_sel = _select_ref_batch(
        ref_mode=str(args.ref_mode),
        ref_raw=ref_raw,
        chip_ids=chip_eval,
        seed=int(args.shuffle_seed),
        ref_pool=ref_pool,
        strict_ref_mode=bool(args.strict_ref_mode),
    )
    ref_source_index = np.asarray(ref_sel["source_index"], dtype=np.int64)

    roi_mask_np = build_circular_roi_mask_np(
        height=h,
        width=w,
        radius=int(args.roi_radius),
        dtype=np.float32,
    ).astype(bool)
    ratio_debug = _compute_ratio_debug(
        gt_eval=gt_raw,
        roi_mask_bool=roi_mask_np,
        ratio_eps=float(args.ratio_eps),
        ratio_denom_min=args.ratio_denom_min,
        ratio_valid_min_g=float(args.ratio_valid_min_g),
        ratio_mode=str(args.ratio_mode).strip().lower(),
        ratio_mask_effective=str(ratio_mask_effective),
        ratio_brightness_g_min=float(args.ratio_brightness_g_min),
        rgmean_form=str(args.rgmean_form).strip().lower(),
        roi_radius=int(args.roi_radius),
        ratio_debug_zero_error=bool(args.ratio_debug_zero_error),
    )

    label_shuffle_requested = bool(args.label_shuffle or str(args.label_shuffle_mode).strip().lower() != "none")
    try:
        label_sel = _build_label_source_assignment(
            labels_all=gt_all,
            eval_indices=eval_indices,
            batch_size=int(args.batch_size),
            label_shuffle_requested=label_shuffle_requested,
            label_shuffle_mode=str(args.label_shuffle_mode),
            shuffle_seed=int(args.shuffle_seed),
            strict_label_shuffle=bool(args.strict_label_shuffle),
            trace_gt_index_all=trace_gt_all,
            has_trace_gt_index=bool(has_trace_gt),
            trace_chip_id_all=trace_chip_all,
            has_trace_chip_id=bool(has_trace_chip),
            roi_mask_bool=roi_mask_np,
            roi_radius=int(args.roi_radius),
            label_pool=label_pool,
            label_pool_allow_same_chip=bool(args.label_pool_allow_same_chip),
            label_pool_sample=str(args.label_pool_sample),
            label_pool_topk=int(args.label_pool_topk),
            label_pool_max_candidates=int(args.label_pool_max_candidates),
        )
    except LabelShuffleBuildError as e:
        minimal = {
            "npz": str(args.npz.resolve()),
            "weights": str(args.weights.resolve()),
            "label_shuffle_requested": bool(label_shuffle_requested),
            "label_shuffle_requested_mode": str(args.label_shuffle_mode).strip().lower(),
            "label_shuffle_executed_mode": "none",
            "label_shuffle_executed_mode_reason": str(e.reason),
            "strict_label_shuffle": bool(args.strict_label_shuffle),
            "error": str(e),
            "gt_retrieval": {
                "enabled": False,
                "disabled_reason": str(e.reason),
                "template_count": 0,
                "template_gt_indices": [],
                "template_source_indices": {},
                "n_eval_samples_used": 0,
            },
        }
        _write_json(out_dir / "roi_metrics_summary.json", minimal)
        raise

    signal = signal_raw.copy()
    if str(args.signal_mode).lower() == "zero":
        signal.fill(0.0)
    signal_before = signal_raw.copy()

    if str(args.ref_mode).lower() == "zero":
        ref = np.zeros_like(ref_raw, dtype=np.float32)
    else:
        ref = np.asarray(ref_sel["ref"], dtype=np.float32).copy()
    if not np.isclose(float(args.ref_scale), 1.0):
        ref = np.clip(ref * float(args.ref_scale), 0.0, 1.0).astype(np.float32, copy=False)

    gt_eval_selected = np.asarray(label_sel["label_source_labels"], dtype=np.float32)
    gt = np.clip(gt_eval_selected, 0.0, 1.0)

    # exact match vs original eval labels
    exact_eps = float(max(0.0, args.exact_match_eps))
    exact_max_abs = np.max(np.abs(gt - gt_raw), axis=(1, 2, 3)) if n_eval > 0 else np.asarray([], dtype=np.float32)
    exact_mask = (exact_max_abs <= exact_eps) if n_eval > 0 else np.asarray([], dtype=bool)
    exact_count = int(np.sum(exact_mask))
    exact_total = int(n_eval)
    exact_fraction = float(exact_count / max(1, exact_total)) if exact_total > 0 else 0.0

    # Enforce eval consistency: float32 [0,1], BCHW, no augmentation.
    x_t = torch.from_numpy(signal).permute(0, 3, 1, 2).contiguous().float()
    x_before_t = torch.from_numpy(signal_before).permute(0, 3, 1, 2).contiguous().float()
    r_t = torch.from_numpy(ref).permute(0, 3, 1, 2).contiguous().float()
    y_t = torch.from_numpy(gt).permute(0, 3, 1, 2).contiguous().float()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA unavailable, fallback to CPU.")
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    model: Optional[torch.nn.Module] = None
    if inference_mode == "model":
        if args.weights is None:
            raise RuntimeError("--weights is required when --inference-mode=model")
        if not args.weights.exists():
            raise FileNotFoundError(f"Weights not found: {args.weights}")
        if model_family == "ref_unet":
            model = RefGuidedUNet(
                signal_channels=3,
                ref_channels=9,
                out_channels=3,
                features=[64, 128, 256, 512],
            ).to(device)
        elif model_family == "ccm_affine_v1":
            model = CCMAffineV1(
                signal_channels=3,
                ref_channels=9,
                out_channels=3,
                sm_scale=float(args.ccm_sm_scale),
                sb_scale=float(args.ccm_sb_scale),
            ).to(device)
        elif model_family == "ccm_smallres_v1":
            model = CCMSmallResV1(
                signal_channels=3,
                ref_channels=9,
                out_channels=3,
                sm_scale=float(args.ccm_sm_scale),
                sb_scale=float(args.ccm_sb_scale),
                delta_small_scale=float(args.delta_small_scale),
            ).to(device)
        else:
            model = CCMSmallResV2(
                signal_channels=3,
                ref_channels=9,
                out_channels=3,
                sm_scale=float(args.ccm_sm_scale),
                sb_scale=float(args.ccm_sb_scale),
                delta_small_scale=float(args.delta_small_scale),
                g_guardrail_floor=float(args.g_guardrail_floor),
                g_guardrail_drop_max=float(args.g_guardrail_drop_max),
                g_guardrail_enabled=bool(args.g_guardrail_enabled),
            ).to(device)
        model.load_state_dict(torch.load(args.weights, map_location=device))
        model.eval()

    roi_mask_t = build_circular_roi_mask_torch(
        height=h,
        width=w,
        radius=int(args.roi_radius),
        device=device,
        dtype=torch.float32,
    )

    rows: List[Dict[str, Any]] = []
    all_psnr_full: List[float] = []
    all_psnr_roi_before: List[float] = []
    all_psnr_roi: List[float] = []
    all_psnr_roi_delta: List[float] = []
    all_mse_roi_before: List[float] = []
    all_mse_roi: List[float] = []
    all_mse_roi_delta: List[float] = []
    all_delta_abs_mean_roi: List[float] = []
    all_delta_l2_mean_roi: List[float] = []
    all_changed_pixel_frac_roi_t001: List[float] = []
    all_delta_small_abs_mean_roi: List[float] = []
    all_delta_small_l2_mean_roi: List[float] = []
    all_ssim_roi: List[float] = []
    all_rg_abs: List[float] = []
    all_rg_abs_valid: List[float] = []
    all_rg_abs_ccm_only: List[float] = []
    all_rg_abs_ccm_only_valid: List[float] = []
    all_rg_signed: List[float] = []
    all_rg_rel: List[float] = []
    all_psnr_roi_ccm_only: List[float] = []
    all_psnr_roi_gain_final_minus_ccm_only: List[float] = []
    all_rg_abs_err_gain_final_minus_ccm_only: List[float] = []
    all_g_mean_gt: List[float] = []
    all_g_mean_pred: List[float] = []
    all_r_mean_err: List[float] = []
    all_r_mean_abs_err: List[float] = []
    all_g_mean_err: List[float] = []
    all_g_mean_abs_err: List[float] = []
    all_ratio_loss_eval: List[float] = []
    all_ccm_m_dist_fro: List[float] = []
    all_ccm_b_norm: List[float] = []
    all_g_guardrail_applied_frac: List[float] = []
    all_g_guardrail_applied_count: List[float] = []
    pred_eval_used: List[np.ndarray] = []
    used_local_indices: List[int] = []
    first_raw_range: Optional[Dict[str, float]] = None

    with torch.no_grad():
        n = int(x_t.shape[0])
        bs = int(max(1, args.batch_size))
        n_batches = 0
        for s in range(0, n, bs):
            if int(args.max_batches) > 0 and n_batches >= int(args.max_batches):
                break
            e = min(n, s + bs)
            xb = x_t[s:e].to(device)
            xb_before = x_before_t[s:e].to(device)
            rb = r_t[s:e].to(device)
            yb = y_t[s:e].to(device)

            ccm_aux_batch: Optional[Dict[str, torch.Tensor]] = None
            pred_ccm_batch: Optional[torch.Tensor] = None
            delta_small_batch: Optional[torch.Tensor] = None
            if inference_mode == "no_correction":
                pred = torch.clamp(xb, 0.0, 1.0)
                delta_tmp = pred - xb
                decode_dbg = {
                    "raw": {
                        "min": float(pred.min().item()),
                        "max": float(pred.max().item()),
                    },
                    "delta_abs_mean": float(torch.mean(torch.abs(delta_tmp)).item()),
                    "delta_l2_mean": float(torch.mean(delta_tmp * delta_tmp).item()),
                }
            else:
                if model is None:
                    raise RuntimeError("Internal error: model is None under inference_mode=model")
                model_out = model(xb, rb)
                if model_family in ("ccm_affine_v1", "ccm_smallres_v1", "ccm_smallres_v2"):
                    if not isinstance(model_out, tuple) or len(model_out) < 1:
                        raise RuntimeError(f"{model_family} must return (pred, aux)")
                    pred = torch.clamp(model_out[0], 0.0, 1.0)
                    ccm_aux_batch = model_out[1] if len(model_out) >= 2 and isinstance(model_out[1], dict) else None
                    if ccm_aux_batch is not None:
                        if isinstance(ccm_aux_batch.get("pred_ccm"), torch.Tensor):
                            pred_ccm_batch = torch.clamp(ccm_aux_batch["pred_ccm"], 0.0, 1.0)
                        if isinstance(ccm_aux_batch.get("delta_small"), torch.Tensor):
                            delta_small_batch = ccm_aux_batch["delta_small"]
                    delta_tmp = pred - xb
                    decode_dbg = {
                        "raw": {
                            "min": float(pred.min().item()),
                            "max": float(pred.max().item()),
                        },
                        "delta_abs_mean": float(torch.mean(torch.abs(delta_tmp)).item()),
                        "delta_l2_mean": float(torch.mean(delta_tmp * delta_tmp).item()),
                    }
                else:
                    pred, _, decode_dbg = decode_stage2_output(
                        raw_out=model_out,
                        signal_in=xb,
                        mode=str(args.model_output_mode).strip().lower(),
                        check_sigmoid=True,
                        context="eval_stage2_roi_metrics",
                    )
            if first_raw_range is None:
                first_raw_range = {
                    "min": float(decode_dbg["raw"]["min"]),
                    "max": float(decode_dbg["raw"]["max"]),
                }
                print(
                    "[INFO] output decode "
                    f"inference_mode={inference_mode} "
                    f"decode_mode={str(args.model_output_mode).strip().lower()} "
                    f"raw[min,max]=[{first_raw_range['min']:.6f}, {first_raw_range['max']:.6f}]"
                )
            yb = torch.clamp(yb, 0.0, 1.0)

            mse_full = torch.mean((pred - yb) ** 2, dim=(1, 2, 3))
            psnr_full = psnr_from_mse_torch(mse_full, max_val=1.0, eps=1e-12)
            xb_before = torch.clamp(xb_before, 0.0, 1.0)
            mse_roi_before = masked_mse_torch(pred=xb_before, target=yb, mask_1x1hw=roi_mask_t, eps=1e-12)
            psnr_roi_before = psnr_from_mse_torch(mse=mse_roi_before, max_val=1.0, eps=1e-12)
            mse_roi = masked_mse_torch(pred=pred, target=yb, mask_1x1hw=roi_mask_t, eps=1e-12)
            psnr_roi = psnr_from_mse_torch(mse=mse_roi, max_val=1.0, eps=1e-12)
            psnr_roi_ccm_only_batch: Optional[torch.Tensor] = None
            if pred_ccm_batch is not None:
                mse_roi_ccm = masked_mse_torch(pred=pred_ccm_batch, target=yb, mask_1x1hw=roi_mask_t, eps=1e-12)
                psnr_roi_ccm_only_batch = psnr_from_mse_torch(mse=mse_roi_ccm, max_val=1.0, eps=1e-12)

            pred_np = pred.detach().cpu().permute(0, 2, 3, 1).numpy()
            gt_np = yb.detach().cpu().permute(0, 2, 3, 1).numpy()
            xb_before_np_batch = xb_before.detach().cpu().permute(0, 2, 3, 1).numpy()
            pred_ccm_np_batch = (
                pred_ccm_batch.detach().cpu().permute(0, 2, 3, 1).numpy()
                if pred_ccm_batch is not None
                else None
            )
            delta_small_np_batch = (
                delta_small_batch.detach().cpu().permute(0, 2, 3, 1).numpy()
                if delta_small_batch is not None
                else None
            )
            ccm_m_dist_batch = None
            ccm_b_norm_batch = None
            g_guardrail_frac_batch = None
            g_guardrail_count_batch = None
            if ccm_aux_batch is not None:
                if isinstance(ccm_aux_batch.get("ccm_m_dist_fro"), torch.Tensor):
                    ccm_m_dist_batch = ccm_aux_batch["ccm_m_dist_fro"].detach().cpu().numpy()
                if isinstance(ccm_aux_batch.get("ccm_b_norm"), torch.Tensor):
                    ccm_b_norm_batch = ccm_aux_batch["ccm_b_norm"].detach().cpu().numpy()
                if isinstance(ccm_aux_batch.get("g_guardrail_applied_frac"), torch.Tensor):
                    g_guardrail_frac_batch = ccm_aux_batch["g_guardrail_applied_frac"].detach().cpu().numpy()
                if isinstance(ccm_aux_batch.get("g_guardrail_applied_count"), torch.Tensor):
                    g_guardrail_count_batch = ccm_aux_batch["g_guardrail_applied_count"].detach().cpu().numpy()

            for i in range(e - s):
                idx_local = int(s + i)
                idx_global = int(eval_indices[idx_local])
                p = pred_np[i]
                g = gt_np[i]
                x_before_np = xb_before_np_batch[i]
                p_ccm_only = (pred_ccm_np_batch[i] if pred_ccm_np_batch is not None else None)
                d_small = (delta_small_np_batch[i] if delta_small_np_batch is not None else None)

                pred_eval_used.append(p)
                used_local_indices.append(idx_local)

                p_ch = roi_channel_means_np(p, roi_mask_np)
                g_ch = roi_channel_means_np(g, roi_mask_np)
                r_mean_pred = float(p_ch[r_channel_idx])
                g_mean_pred = float(p_ch[g_channel_idx])
                r_mean_gt = float(g_ch[r_channel_idx])
                g_mean_gt = float(g_ch[g_channel_idx])

                rg_pred = _safe_rg_ratio(
                    r_mean_pred,
                    g_mean_pred,
                    eps=float(args.eps),
                    denom_floor=rg_denom_floor,
                )
                rg_gt = _safe_rg_ratio(
                    r_mean_gt,
                    g_mean_gt,
                    eps=float(args.eps),
                    denom_floor=rg_denom_floor,
                )
                r_err = float(r_mean_pred - r_mean_gt)
                g_err = float(g_mean_pred - g_mean_gt)
                rg_signed = float(rg_pred - rg_gt)
                rg_abs = float(abs(rg_pred - rg_gt))

                # Keep RG valid-mask definition identical for before/after comparisons:
                # valid iff G_mean_gt >= rg_min_g.
                if float(g_mean_gt) >= float(args.rg_min_g):
                    rg_rel = float(rg_abs / (abs(rg_gt) + float(args.eps)))
                    all_rg_rel.append(rg_rel)
                    all_rg_abs_valid.append(rg_abs)
                    rg_abs_valid = rg_abs
                    rg_rel_valid = rg_rel
                else:
                    rg_rel = float("nan")
                    rg_abs_valid = float("nan")
                    rg_rel_valid = float("nan")

                rg_abs_ccm_only = float("nan")
                rg_abs_ccm_only_valid = float("nan")
                psnr_roi_ccm_only_i = float("nan")
                psnr_roi_gain_final_minus_ccm_only_i = float("nan")
                rg_abs_err_gain_final_minus_ccm_only_i = float("nan")
                if p_ccm_only is not None:
                    pccm_ch = roi_channel_means_np(p_ccm_only, roi_mask_np)
                    rg_pred_ccm = _safe_rg_ratio(
                        float(pccm_ch[r_channel_idx]),
                        float(pccm_ch[g_channel_idx]),
                        eps=float(args.eps),
                        denom_floor=rg_denom_floor,
                    )
                    rg_abs_ccm_only = float(abs(rg_pred_ccm - rg_gt))
                    if float(g_mean_gt) >= float(args.rg_min_g):
                        rg_abs_ccm_only_valid = rg_abs_ccm_only
                    if psnr_roi_ccm_only_batch is not None:
                        psnr_roi_ccm_only_i = float(psnr_roi_ccm_only_batch[i].item())
                        psnr_roi_gain_final_minus_ccm_only_i = float(psnr_roi[i].item() - psnr_roi_ccm_only_i)
                    if np.isfinite(rg_abs_ccm_only):
                        # Positive means final has lower RG absolute error than ccm_only.
                        rg_abs_err_gain_final_minus_ccm_only_i = float(rg_abs_ccm_only - rg_abs)

                ratio_loss_value_eval = _ratio_loss_value_np(
                    pred_img=p,
                    gt_img=g,
                    ratio_mode=str(args.ratio_mode).strip().lower(),
                    ratio_eps=float(args.ratio_eps),
                    ratio_denom_min=args.ratio_denom_min,
                    ratio_valid_min_g=float(args.ratio_valid_min_g),
                    ratio_mask_effective=str(ratio_mask_effective),
                    ratio_brightness_g_min=float(args.ratio_brightness_g_min),
                    rgmean_form=str(args.rgmean_form).strip().lower(),
                    roi_mask_bool=roi_mask_np,
                )

                ssim_roi = float("nan")
                if bool(args.with_ssim):
                    ssim_roi = _ssim_global_from_vectors(p[roi_mask_np], g[roi_mask_np])
                    all_ssim_roi.append(ssim_roi)

                rec = {
                    "index": idx_local,
                    "global_index": idx_global,
                    "ref_source_index": int(ref_source_index[idx_local]),
                    "label_source_index": int(label_sel["label_source_encoded"][idx_local]),
                    "label_source_kind": str(label_sel.get("label_source_kind", "self")),
                    "requested_ref_mode": str(ref_sel["requested_ref_mode"]),
                    "executed_ref_mode": str(ref_sel["executed_ref_mode"]),
                    "label_shuffle_requested_mode": str(label_sel.get("label_shuffle_requested_mode", "none")),
                    "label_shuffle_executed_mode": str(label_sel.get("label_shuffle_executed_mode", "none")),
                    "label_shuffle_executed_mode_reason": str(label_sel.get("label_shuffle_executed_mode_reason", LS_REASON_OK)),
                    "psnr_full": float(psnr_full[i].item()),
                    # Keep before/after exactly same ROI/dtype/clamp/eps path for comparability.
                    "psnr_roi_before": float(psnr_roi_before[i].item()),
                    "psnr_roi_after": float(psnr_roi[i].item()),
                    "psnr_roi_delta": float(psnr_roi[i].item() - psnr_roi_before[i].item()),
                    "mse_roi_before": float(mse_roi_before[i].item()),
                    "mse_roi_after": float(mse_roi[i].item()),
                    "mse_roi_delta": float(mse_roi[i].item() - mse_roi_before[i].item()),
                    # Backward-compatible aliases
                    "roi_psnr_before": float(psnr_roi_before[i].item()),
                    "roi_psnr_after": float(psnr_roi[i].item()),
                    "roi_mse_before": float(mse_roi_before[i].item()),
                    "roi_mse_after": float(mse_roi[i].item()),
                    "psnr_roi": float(psnr_roi[i].item()),
                    "mse_roi": float(mse_roi[i].item()),
                    "ssim_roi": ssim_roi,
                    "r_mean_pred": r_mean_pred,
                    "g_mean_pred": g_mean_pred,
                    "r_mean_gt": r_mean_gt,
                    "g_mean_gt": g_mean_gt,
                    "r_mean_err": r_err,
                    "g_mean_err": g_err,
                    "r_mean_abs_err": float(abs(r_err)),
                    "g_mean_abs_err": float(abs(g_err)),
                    "rg_ratio_pred": rg_pred,
                    "rg_ratio_gt": rg_gt,
                    "rg_ratio_err": rg_signed,
                    "rg_ratio_abs_err": rg_abs,
                    "rg_ratio_rel_err": rg_rel,
                    "r_channel_idx": r_channel_idx,
                    "g_channel_idx": g_channel_idx,
                    "rg_denom_floor": rg_denom_floor,
                    "rg_rel_valid": int(float(g_mean_gt) >= float(args.rg_min_g)),
                    "RG_abs_err_valid": rg_abs_valid,
                    "RG_rel_err_valid": rg_rel_valid,
                    "G_mean_gt": g_mean_gt,
                    "ratio_loss_value_eval": float(ratio_loss_value_eval),
                }
                ccm_m_dist_i = float("nan")
                ccm_b_norm_i = float("nan")
                g_guardrail_applied_frac_i = float("nan")
                g_guardrail_applied_count_i = float("nan")
                if ccm_m_dist_batch is not None and i < len(ccm_m_dist_batch):
                    ccm_m_dist_i = float(ccm_m_dist_batch[i])
                if ccm_b_norm_batch is not None and i < len(ccm_b_norm_batch):
                    ccm_b_norm_i = float(ccm_b_norm_batch[i])
                if g_guardrail_frac_batch is not None and i < len(g_guardrail_frac_batch):
                    g_guardrail_applied_frac_i = float(g_guardrail_frac_batch[i])
                if g_guardrail_count_batch is not None and i < len(g_guardrail_count_batch):
                    g_guardrail_applied_count_i = float(g_guardrail_count_batch[i])
                rec["ccm_m_dist_fro"] = ccm_m_dist_i
                rec["ccm_b_norm"] = ccm_b_norm_i
                rec["g_guardrail_applied_frac"] = g_guardrail_applied_frac_i
                rec["g_guardrail_applied_count"] = g_guardrail_applied_count_i
                delta_img = (p - x_before_np)
                delta_roi = delta_img[roi_mask_np]
                delta_abs_mean_roi = float(np.mean(np.abs(delta_roi))) if delta_roi.size > 0 else float("nan")
                delta_l2_mean_roi = float(np.mean(delta_roi * delta_roi)) if delta_roi.size > 0 else float("nan")
                if roi_mask_np.any():
                    changed = np.max(np.abs(delta_img), axis=2) > 0.01
                    changed_pixel_frac = float(np.mean(changed[roi_mask_np]))
                else:
                    changed_pixel_frac = float("nan")
                rec["delta_abs_mean_roi"] = delta_abs_mean_roi
                rec["delta_l2_mean_roi"] = delta_l2_mean_roi
                rec["changed_pixel_frac_roi_t001"] = changed_pixel_frac
                rec["psnr_roi_ccm_only"] = psnr_roi_ccm_only_i
                rec["psnr_roi_gain_final_minus_ccm_only"] = psnr_roi_gain_final_minus_ccm_only_i
                rec["rg_abs_err_ccm_only"] = rg_abs_ccm_only
                rec["rg_abs_err_ccm_only_valid"] = rg_abs_ccm_only_valid
                rec["rg_abs_err_gain_final_minus_ccm_only"] = rg_abs_err_gain_final_minus_ccm_only_i
                delta_small_abs_mean_roi = float("nan")
                delta_small_l2_mean_roi = float("nan")
                if d_small is not None:
                    d_small_roi = d_small[roi_mask_np]
                    if d_small_roi.size > 0:
                        delta_small_abs_mean_roi = float(np.mean(np.abs(d_small_roi)))
                        delta_small_l2_mean_roi = float(np.mean(d_small_roi * d_small_roi))
                rec["delta_small_abs_mean_roi"] = delta_small_abs_mean_roi
                rec["delta_small_l2_mean_roi"] = delta_small_l2_mean_roi
                rows.append(rec)

                all_psnr_full.append(float(psnr_full[i].item()))
                all_psnr_roi_before.append(float(psnr_roi_before[i].item()))
                all_psnr_roi.append(float(psnr_roi[i].item()))
                all_psnr_roi_delta.append(float(psnr_roi[i].item() - psnr_roi_before[i].item()))
                all_mse_roi_before.append(float(mse_roi_before[i].item()))
                all_mse_roi.append(float(mse_roi[i].item()))
                all_mse_roi_delta.append(float(mse_roi[i].item() - mse_roi_before[i].item()))
                all_delta_abs_mean_roi.append(delta_abs_mean_roi)
                all_delta_l2_mean_roi.append(delta_l2_mean_roi)
                all_changed_pixel_frac_roi_t001.append(changed_pixel_frac)
                if np.isfinite(delta_small_abs_mean_roi):
                    all_delta_small_abs_mean_roi.append(delta_small_abs_mean_roi)
                if np.isfinite(delta_small_l2_mean_roi):
                    all_delta_small_l2_mean_roi.append(delta_small_l2_mean_roi)
                all_r_mean_err.append(r_err)
                all_r_mean_abs_err.append(abs(r_err))
                all_g_mean_err.append(g_err)
                all_g_mean_abs_err.append(abs(g_err))
                all_rg_signed.append(rg_signed)
                all_rg_abs.append(rg_abs)
                if np.isfinite(rg_abs_ccm_only):
                    all_rg_abs_ccm_only.append(rg_abs_ccm_only)
                if np.isfinite(rg_abs_ccm_only_valid):
                    all_rg_abs_ccm_only_valid.append(rg_abs_ccm_only_valid)
                if np.isfinite(psnr_roi_ccm_only_i):
                    all_psnr_roi_ccm_only.append(psnr_roi_ccm_only_i)
                if np.isfinite(psnr_roi_gain_final_minus_ccm_only_i):
                    all_psnr_roi_gain_final_minus_ccm_only.append(psnr_roi_gain_final_minus_ccm_only_i)
                if np.isfinite(rg_abs_err_gain_final_minus_ccm_only_i):
                    all_rg_abs_err_gain_final_minus_ccm_only.append(rg_abs_err_gain_final_minus_ccm_only_i)
                all_g_mean_gt.append(g_mean_gt)
                all_g_mean_pred.append(g_mean_pred)
                all_ratio_loss_eval.append(float(ratio_loss_value_eval))
                if np.isfinite(ccm_m_dist_i):
                    all_ccm_m_dist_fro.append(ccm_m_dist_i)
                if np.isfinite(ccm_b_norm_i):
                    all_ccm_b_norm.append(ccm_b_norm_i)
                if np.isfinite(g_guardrail_applied_frac_i):
                    all_g_guardrail_applied_frac.append(g_guardrail_applied_frac_i)
                if np.isfinite(g_guardrail_applied_count_i):
                    all_g_guardrail_applied_count.append(g_guardrail_applied_count_i)
            n_batches += 1

    pred_eval_arr = np.asarray(pred_eval_used, dtype=np.float32)
    used_local_arr = np.asarray(used_local_indices, dtype=np.int64)
    used_global_arr = eval_indices[used_local_arr] if used_local_arr.size > 0 else np.asarray([], dtype=np.int64)

    gt_retrieval = _compute_gt_retrieval(
        pred_eval=pred_eval_arr,
        eval_global_indices_used=used_global_arr,
        labels_all=gt_all,
        trace_gt_index_all=(trace_gt_all if has_trace_gt else None),
        has_trace_gt_index=bool(has_trace_gt),
        roi_mask_bool=roi_mask_np,
    )

    psnr_delta_arr = np.asarray(all_psnr_roi_delta, dtype=np.float64)
    psnr_delta_arr = psnr_delta_arr[np.isfinite(psnr_delta_arr)]

    summary_model_family = "no_correction" if inference_mode == "no_correction" else str(model_family)
    summary = {
        "npz": str(args.npz.resolve()),
        "weights": (None if args.weights is None else str(args.weights.resolve())),
        "device_used": str(device),
        "dtype_layout_range_enforced": True,
        "augment_disabled": True,
        "model_eval_mode": True,
        "no_grad": True,
        "n_samples": int(len(rows)),
        "n_eval_total": int(n_eval),
        "roi_radius": int(args.roi_radius),
        "eps": float(args.eps),
        "rg_min_g": float(args.rg_min_g),
        "ratio_mode": str(args.ratio_mode).strip().lower(),
        "ratio_mask_input": str(args.ratio_mask).strip().lower(),
        "ratio_mask_effective": str(ratio_mask_effective),
        "ratio_eps": float(args.ratio_eps),
        "ratio_denom_min": (None if args.ratio_denom_min is None else float(args.ratio_denom_min)),
        "ratio_valid_min_g": float(args.ratio_valid_min_g),
        "ratio_brightness_g_min": float(args.ratio_brightness_g_min),
        "rgmean_form": str(args.rgmean_form).strip().lower(),
        "use_roi_mask": bool(args.use_roi_mask),
        "roi_mask_source": "microfluidics_chip.stage2_correction.roi_utils.build_circular_roi_mask_np",
        "ref_mode": str(args.ref_mode),
        "requested_ref_mode": str(ref_sel["requested_ref_mode"]),
        "executed_ref_mode": str(ref_sel["executed_ref_mode"]),
        "audit_flags": [str(x) for x in ref_sel.get("audit_flags", [])] + [str(x) for x in label_sel.get("label_shuffle_warnings", [])],
        "crosschip_unavailable": bool(ref_sel.get("crosschip_unavailable", False)),
        "signal_mode": str(args.signal_mode),
        "ref_scale": float(args.ref_scale),
        "label_shuffle": bool(args.label_shuffle),
        "label_shuffle_mode": str(args.label_shuffle_mode).strip().lower(),
        "shuffle_seed": int(args.shuffle_seed),
        "strict_label_shuffle": bool(args.strict_label_shuffle),
        "label_shuffle_requested": bool(label_sel.get("label_shuffle_requested", False)),
        "label_shuffle_requested_mode": str(label_sel.get("label_shuffle_requested_mode", "none")),
        "label_shuffle_executed_mode": str(label_sel.get("label_shuffle_executed_mode", "none")),
        "label_shuffle_executed_mode_reason": str(label_sel.get("label_shuffle_executed_mode_reason", LS_REASON_OK)),
        "label_shuffle_applied": bool(label_sel.get("label_shuffle_applied", False)),
        "label_shuffle_strategy": str(label_sel.get("label_shuffle_strategy", "none")),
        "label_shuffle_perm_checksum": label_sel.get("label_shuffle_perm_checksum"),
        "label_shuffle_applied_count": int(label_sel.get("label_shuffle_applied_count", 0)),
        "label_shuffle_total_count": int(label_sel.get("label_shuffle_total_count", len(rows))),
        "label_shuffle_applied_fraction": float(label_sel.get("label_shuffle_applied_fraction", 0.0)),
        "label_shuffle_gtindex_change_fraction": float(label_sel.get("label_shuffle_gtindex_change_fraction", float("nan"))),
        "label_shuffle_exact_match_fraction": float(exact_fraction),
        "label_shuffle_exact_match_count": int(exact_count),
        "label_shuffle_exact_match_total_count": int(exact_total),
        "exact_match_eps_used": float(exact_eps),
        "label_shuffle_farthest": label_sel.get("label_shuffle_farthest"),
        "strict_ref_mode": bool(args.strict_ref_mode),
        "max_batches_used": int(args.max_batches),
        "model_family": str(summary_model_family),
        "inference_mode": str(inference_mode),
        "ccm_sm_scale": float(args.ccm_sm_scale),
        "ccm_sb_scale": float(args.ccm_sb_scale),
        "delta_small_scale": float(args.delta_small_scale),
        "model_output_mode": str(args.model_output_mode).strip().lower(),
        "raw_out_range_first_batch": first_raw_range,
        "ref_pool_path": ref_sel.get("ref_pool_path"),
        "ref_pool_n_rows": int(ref_sel.get("ref_pool_n_rows", 0)),
        "ref_pool_candidate_count_total": int(ref_sel.get("ref_pool_candidate_count_total", 0)),
        "ref_pool_candidate_count_used": int(ref_sel.get("ref_pool_candidate_count_used", 0)),
        "ref_pool_sampling": ref_sel.get("ref_pool_sampling"),
        "ref_shuffle_requested": bool(ref_sel.get("ref_shuffle_requested", False)),
        "ref_shuffle_executed": bool(ref_sel.get("ref_shuffle_executed", False)),
        "ref_shuffle_strategy": str(ref_sel.get("ref_shuffle_strategy", "none")),
        "ref_shuffle_applied_count": int(ref_sel.get("ref_shuffle_applied_count", 0)),
        "ref_shuffle_total_count": int(ref_sel.get("ref_shuffle_total_count", n_eval)),
        "ref_shuffle_applied_fraction": float(ref_sel.get("ref_shuffle_applied_fraction", 0.0)),
        "ref_shuffle_reason": str(ref_sel.get("ref_shuffle_reason", LS_REASON_OK)),
        "label_pool_used": bool(label_sel.get("label_pool_used", False)),
        "label_pool_path": label_sel.get("label_pool_path"),
        "label_pool_n_rows": int(label_sel.get("label_pool_n_rows", 0)),
        "label_pool_unique_chip_count": int(label_sel.get("label_pool_unique_chip_count", 0)),
        "label_pool_unique_gt_count": int(label_sel.get("label_pool_unique_gt_count", 0)),
        "label_pool_candidate_count_total": int(label_sel.get("label_pool_candidate_count_total", 0)),
        "label_pool_candidate_count_used": int(label_sel.get("label_pool_candidate_count_used", 0)),
        "label_pool_allow_same_chip": bool(label_sel.get("label_pool_allow_same_chip", False)),
        "label_pool_sample_strategy": str(label_sel.get("label_pool_sample_strategy", "none")),
        "label_pool_topk": int(label_sel.get("label_pool_topk", int(args.label_pool_topk))),
        "label_pool_max_candidates": int(label_sel.get("label_pool_max_candidates", int(args.label_pool_max_candidates))),
        "label_pool_candidate_count_before_cap_total": int(label_sel.get("label_pool_candidate_count_before_cap_total", 0)),
        "label_pool_candidate_count_after_cap_total": int(label_sel.get("label_pool_candidate_count_after_cap_total", 0)),
        "label_pool_selected_mse_roi": label_sel.get("label_pool_selected_mse_roi", _stats(np.asarray([], dtype=np.float64))),
        "label_pool_tiebreaker": str(label_sel.get("label_pool_tiebreaker", "min_global_index")),
        "label_pool_tie_count": int(label_sel.get("label_pool_tie_count", 0)),
        "channel_mapping": {
            "r_channel_idx": r_channel_idx,
            "g_channel_idx": g_channel_idx,
            "mapping_desc": f"R=ch{r_channel_idx},G=ch{g_channel_idx}",
        },
        "rg_gate_and_floor": {
            "rg_min_g": float(args.rg_min_g),
            "rg_denom_floor": float(rg_denom_floor),
        },
        "metrics": {
            "psnr_full": _stats(np.asarray(all_psnr_full, dtype=np.float64)),
            "psnr_roi_before": _stats(np.asarray(all_psnr_roi_before, dtype=np.float64)),
            "psnr_roi": _stats(np.asarray(all_psnr_roi, dtype=np.float64)),
            "psnr_roi_delta": _stats(np.asarray(all_psnr_roi_delta, dtype=np.float64), include_min=True),
            "mse_roi_before": _stats(np.asarray(all_mse_roi_before, dtype=np.float64)),
            "mse_roi": _stats(np.asarray(all_mse_roi, dtype=np.float64)),
            "mse_roi_delta": _stats(np.asarray(all_mse_roi_delta, dtype=np.float64), include_min=True),
            "psnr_roi_after": _stats(np.asarray(all_psnr_roi, dtype=np.float64)),
            "mse_roi_after": _stats(np.asarray(all_mse_roi, dtype=np.float64)),
            "ssim_roi": _stats(np.asarray(all_ssim_roi, dtype=np.float64)) if bool(args.with_ssim) else None,
        },
        "do_no_harm": {
            "frac_psnr_delta_lt_0": float(np.mean(psnr_delta_arr < 0.0)) if psnr_delta_arr.size > 0 else float("nan"),
            "frac_psnr_delta_lt_3": float(np.mean(psnr_delta_arr < 3.0)) if psnr_delta_arr.size > 0 else float("nan"),
            "frac_psnr_delta_lt_5": float(np.mean(psnr_delta_arr < 5.0)) if psnr_delta_arr.size > 0 else float("nan"),
            "frac_psnr_delta_gt_0": float(np.mean(psnr_delta_arr > 0.0)) if psnr_delta_arr.size > 0 else float("nan"),
            "psnr_delta_min": float(np.min(psnr_delta_arr)) if psnr_delta_arr.size > 0 else float("nan"),
            "psnr_delta_p5": float(np.percentile(psnr_delta_arr, 5)) if psnr_delta_arr.size > 0 else float("nan"),
            "psnr_delta_median": float(np.percentile(psnr_delta_arr, 50)) if psnr_delta_arr.size > 0 else float("nan"),
            "delta_abs_mean_roi": _stats(np.asarray(all_delta_abs_mean_roi, dtype=np.float64)),
            "delta_l2_mean_roi": _stats(np.asarray(all_delta_l2_mean_roi, dtype=np.float64)),
            "delta_small_abs_mean_roi": _stats(np.asarray(all_delta_small_abs_mean_roi, dtype=np.float64)),
            "delta_small_l2_mean_roi": _stats(np.asarray(all_delta_small_l2_mean_roi, dtype=np.float64)),
            "changed_pixel_frac_roi_t001": _stats(np.asarray(all_changed_pixel_frac_roi_t001, dtype=np.float64)),
        },
        "roi_before_after_focus": {
            "ROI_MSE_before": _stats(np.asarray(all_mse_roi_before, dtype=np.float64)),
            "ROI_MSE_after": _stats(np.asarray(all_mse_roi, dtype=np.float64)),
            "ROI_PSNR_before": _stats(np.asarray(all_psnr_roi_before, dtype=np.float64)),
            "ROI_PSNR_after": _stats(np.asarray(all_psnr_roi, dtype=np.float64)),
            "ROI_PSNR_delta": _stats(np.asarray(all_psnr_roi_delta, dtype=np.float64), include_min=True),
            "ROI_MSE_delta": _stats(np.asarray(all_mse_roi_delta, dtype=np.float64), include_min=True),
            "delta_abs_mean_roi": _stats(np.asarray(all_delta_abs_mean_roi, dtype=np.float64)),
            "delta_l2_mean_roi": _stats(np.asarray(all_delta_l2_mean_roi, dtype=np.float64)),
            "delta_small_abs_mean_roi": _stats(np.asarray(all_delta_small_abs_mean_roi, dtype=np.float64)),
            "delta_small_l2_mean_roi": _stats(np.asarray(all_delta_small_l2_mean_roi, dtype=np.float64)),
        },
        "roi_color_error": {
            "R_mean_err": _stats(np.asarray(all_r_mean_err, dtype=np.float64)),
            "R_mean_abs_err": _stats(np.asarray(all_r_mean_abs_err, dtype=np.float64)),
            "G_mean_err": _stats(np.asarray(all_g_mean_err, dtype=np.float64)),
            "G_mean_abs_err": _stats(np.asarray(all_g_mean_abs_err, dtype=np.float64)),
            "RG_err": _stats(np.asarray(all_rg_signed, dtype=np.float64)),
            "RG_abs_err": _stats(np.asarray(all_rg_abs, dtype=np.float64)),
        },
        "rg_ratio": {
            "abs_err": _stats(np.asarray(all_rg_abs, dtype=np.float64)),
            "signed_err": _stats(np.asarray(all_rg_signed, dtype=np.float64)),
            "rel_err": _stats(np.asarray(all_rg_rel, dtype=np.float64)),
            "rel_err_valid_count": int(len(all_rg_rel)),
            "rel_err_total_count": int(len(rows)),
            "g_mean_gt_stats": _stats(np.asarray(all_g_mean_gt, dtype=np.float64), include_min=True),
        },
        "rg_focus_metrics": {
            "G_mean_gt_min": _stats(np.asarray(all_g_mean_gt, dtype=np.float64), include_min=True)["min"],
            "G_mean_gt_p50": _stats(np.asarray(all_g_mean_gt, dtype=np.float64), include_min=True)["p50"],
            "G_mean_gt_p95": _stats(np.asarray(all_g_mean_gt, dtype=np.float64), include_min=True)["p95"],
            "G_mean_pred_min": _stats(np.asarray(all_g_mean_pred, dtype=np.float64), include_min=True)["min"],
            "G_mean_pred_p50": _stats(np.asarray(all_g_mean_pred, dtype=np.float64), include_min=True)["p50"],
            "G_mean_pred_p95": _stats(np.asarray(all_g_mean_pred, dtype=np.float64), include_min=True)["p95"],
            "rg_valid_fraction": float(len(all_rg_rel) / max(1, len(rows))),
            "RG_abs_err_mean_valid": _stats(np.asarray(all_rg_abs_valid, dtype=np.float64))["mean"],
            "RG_abs_err_p50_valid": _stats(np.asarray(all_rg_abs_valid, dtype=np.float64))["p50"],
            "RG_abs_err_p95_valid": _stats(np.asarray(all_rg_abs_valid, dtype=np.float64))["p95"],
            "g_pred_lt_0p02_count": int(np.sum(np.asarray(all_g_mean_pred, dtype=np.float64) < 0.02)),
            "g_pred_lt_0p02_fraction": float(np.mean(np.asarray(all_g_mean_pred, dtype=np.float64) < 0.02)) if len(all_g_mean_pred) > 0 else float("nan"),
            "g_pred_lt_0p01_count": int(np.sum(np.asarray(all_g_mean_pred, dtype=np.float64) < 0.01)),
            "g_pred_lt_0p01_fraction": float(np.mean(np.asarray(all_g_mean_pred, dtype=np.float64) < 0.01)) if len(all_g_mean_pred) > 0 else float("nan"),
            "g_pred_lt_0p005_count": int(np.sum(np.asarray(all_g_mean_pred, dtype=np.float64) < 0.005)),
            "g_pred_lt_0p005_fraction": float(np.mean(np.asarray(all_g_mean_pred, dtype=np.float64) < 0.005)) if len(all_g_mean_pred) > 0 else float("nan"),
        },
        "ratio_debug": ratio_debug,
        "ratio_loss_value_eval": _quantile_stats(np.asarray(all_ratio_loss_eval, dtype=np.float64)),
        "ccm_stats": {
            "m_dist_fro": _stats(np.asarray(all_ccm_m_dist_fro, dtype=np.float64)),
            "b_norm": _stats(np.asarray(all_ccm_b_norm, dtype=np.float64)),
        },
        "ccm_branch_effectiveness": {
            "enabled": bool(len(all_psnr_roi_ccm_only) > 0),
            "psnr_roi_ccm_only": _stats(np.asarray(all_psnr_roi_ccm_only, dtype=np.float64)),
            "psnr_roi_final": _stats(np.asarray(all_psnr_roi, dtype=np.float64)),
            "psnr_roi_gain_final_minus_ccm_only": _stats(np.asarray(all_psnr_roi_gain_final_minus_ccm_only, dtype=np.float64)),
            "rg_abs_err_ccm_only": _stats(np.asarray(all_rg_abs_ccm_only, dtype=np.float64)),
            "rg_abs_err_p50_ccm_only": _stats(np.asarray(all_rg_abs_ccm_only_valid, dtype=np.float64)).get("p50", float("nan")),
            "rg_abs_err_p95_ccm_only": _stats(np.asarray(all_rg_abs_ccm_only_valid, dtype=np.float64)).get("p95", float("nan")),
            "rg_abs_err_p50_final": _stats(np.asarray(all_rg_abs_valid, dtype=np.float64)).get("p50", float("nan")),
            "rg_abs_err_p95_final": _stats(np.asarray(all_rg_abs_valid, dtype=np.float64)).get("p95", float("nan")),
            # Positive means final has lower RG abs error than ccm_only.
            "rg_abs_err_p95_gain_final_minus_ccm_only": float(
                _stats(np.asarray(all_rg_abs_ccm_only_valid, dtype=np.float64)).get("p95", float("nan"))
                - _stats(np.asarray(all_rg_abs_valid, dtype=np.float64)).get("p95", float("nan"))
            ),
            "rg_abs_err_gain_final_minus_ccm_only": _stats(np.asarray(all_rg_abs_err_gain_final_minus_ccm_only, dtype=np.float64)),
            "gain_sign_note": "Positive gain means final improves over ccm_only.",
        },
        "ccm_guardrail": {
            "enabled_in_model": bool(model_family == "ccm_smallres_v2"),
            "g_guardrail_floor": float(args.g_guardrail_floor),
            "g_guardrail_drop_max": float(args.g_guardrail_drop_max),
            "g_guardrail_enabled_flag": bool(args.g_guardrail_enabled),
            "g_guardrail_applied_frac": _stats(np.asarray(all_g_guardrail_applied_frac, dtype=np.float64)),
            "g_guardrail_applied_count": _stats(np.asarray(all_g_guardrail_applied_count, dtype=np.float64)),
        },
        "gt_retrieval": gt_retrieval,
    }
    if isinstance(summary["ratio_debug"], dict) and isinstance(summary["ratio_debug"].get("zero_error_sanity"), dict):
        summary["ratio_debug"]["zero_error_sanity"]["roi_mask_source"] = summary["roi_mask_source"]
    # Top-level aliases for quick parsing in downstream scripts.
    summary["frac_psnr_delta_lt_0"] = summary["do_no_harm"]["frac_psnr_delta_lt_0"]
    summary["frac_psnr_delta_lt_3"] = summary["do_no_harm"]["frac_psnr_delta_lt_3"]
    summary["frac_psnr_delta_lt_5"] = summary["do_no_harm"]["frac_psnr_delta_lt_5"]
    summary["frac_psnr_delta_gt_0"] = summary["do_no_harm"]["frac_psnr_delta_gt_0"]
    summary["psnr_delta_min"] = summary["do_no_harm"]["psnr_delta_min"]
    summary["psnr_delta_p5"] = summary["do_no_harm"]["psnr_delta_p5"]
    summary["psnr_delta_median"] = summary["do_no_harm"]["psnr_delta_median"]
    summary["delta_abs_mean_roi"] = summary["do_no_harm"]["delta_abs_mean_roi"]
    summary["delta_l2_mean_roi"] = summary["do_no_harm"]["delta_l2_mean_roi"]
    summary["delta_small_abs_mean_roi"] = summary["do_no_harm"]["delta_small_abs_mean_roi"]
    summary["delta_small_l2_mean_roi"] = summary["do_no_harm"]["delta_small_l2_mean_roi"]

    summary_path = out_dir / "roi_metrics_summary.json"
    rows_path = out_dir / "roi_metrics_per_sample.csv"
    _write_json(summary_path, summary)
    _write_csv(rows_path, rows)

    print(f"[INFO] Eval samples: {len(rows)}")
    print(
        "[INFO] ROI before/after: "
        f"MSE {summary['roi_before_after_focus']['ROI_MSE_before']['mean']:.6f} -> {summary['roi_before_after_focus']['ROI_MSE_after']['mean']:.6f}, "
        f"PSNR {summary['roi_before_after_focus']['ROI_PSNR_before']['mean']:.4f} -> {summary['roi_before_after_focus']['ROI_PSNR_after']['mean']:.4f} dB"
    )
    print(
        "[INFO] Do-No-Harm: "
        f"frac(psnr_delta<0)={summary['do_no_harm']['frac_psnr_delta_lt_0']:.4f}, "
        f"frac(psnr_delta>0)={summary['do_no_harm']['frac_psnr_delta_gt_0']:.4f}, "
        f"psnr_delta_p5={summary['do_no_harm']['psnr_delta_p5']:.4f}"
    )
    print(
        "[INFO] RG abs/rel p95: "
        f"{summary['rg_ratio']['abs_err']['p95']:.6f} / {summary['rg_ratio']['rel_err']['p95']:.6f}"
    )
    print(f"[INFO] Summary: {summary_path}")
    print(f"[INFO] Per-sample CSV: {rows_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
