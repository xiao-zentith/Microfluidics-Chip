"""
Stage2 reference selection utilities.

This module provides geometry-driven reference selection and lightweight
geometry gating using BLANK chamber as anchor. It is template-agnostic and
works with detection-order slices as long as centers/blank index are aligned
with slice order.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
import json

import numpy as np


class ReferenceSelectionError(RuntimeError):
    """Raised when geometry-driven reference selection fails."""


def _to_points_array(centers: Sequence[Sequence[float]], n_expected: int) -> np.ndarray:
    pts = np.asarray(centers, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < n_expected:
        raise ReferenceSelectionError(
            f"Invalid centers shape: expected (>={n_expected},2), got {pts.shape}"
        )
    return pts[:n_expected]


def _trim_by_percentile(
    values: np.ndarray,
    low_q: float = 10.0,
    high_q: float = 90.0,
    min_keep: int = 3,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size <= min_keep:
        return arr
    lo = float(np.percentile(arr, low_q))
    hi = float(np.percentile(arr, high_q))
    kept = arr[(arr >= lo) & (arr <= hi)]
    if kept.size < min_keep:
        return arr
    return kept


def _estimate_pitch_from_centers(centers: np.ndarray) -> float:
    """Estimate chamber spacing by robust nearest-neighbor median distance."""
    if centers.shape[0] < 2:
        return float("nan")
    dmat = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    np.fill_diagonal(dmat, np.inf)
    nn = np.min(dmat, axis=1)
    nn = nn[np.isfinite(nn)]
    if nn.size == 0:
        return float("nan")
    nn = _trim_by_percentile(nn, low_q=10.0, high_q=90.0, min_keep=4)
    if nn.size == 0:
        return float("nan")
    return float(np.median(nn))


def _robust_chip_center(
    centers: np.ndarray,
    center_mode: str = "median",
    trim_outliers: int = 2,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    pts = np.asarray(centers, dtype=np.float32)
    med = np.median(pts, axis=0)
    mode = str(center_mode).strip().lower()
    if mode == "trimmed_mean":
        dist = np.linalg.norm(pts - med[None, :], axis=1)
        keep = max(3, int(pts.shape[0]) - int(max(0, trim_outliers)))
        order = np.argsort(dist)[:keep]
        c = np.mean(pts[order], axis=0)
        return c.astype(np.float32), {
            "center_method": "trimmed_mean",
            "trim_outliers": int(max(0, trim_outliers)),
            "chip_center_px": [float(c[0]), float(c[1])],
        }
    c = med.astype(np.float32)
    return c, {
        "center_method": "median",
        "trim_outliers": 0,
        "chip_center_px": [float(c[0]), float(c[1])],
    }


def _kmeans_1d(values: np.ndarray, k: int = 3, iters: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size < k:
        raise ReferenceSelectionError(f"kmeans_1d requires >= {k} values, got {arr.size}")
    init_q = np.linspace(0.15, 0.85, k)
    centroids = np.asarray([np.quantile(arr, q) for q in init_q], dtype=np.float32)

    labels = np.zeros_like(arr, dtype=np.int32)
    for _ in range(max(1, int(iters))):
        d = np.abs(arr[:, None] - centroids[None, :])
        labels = np.argmin(d, axis=1).astype(np.int32)
        new_centroids = centroids.copy()
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                new_centroids[j] = float(np.mean(arr[mask]))
        if np.allclose(new_centroids, centroids, rtol=1e-4, atol=1e-4):
            centroids = new_centroids
            break
        centroids = new_centroids

    return labels, centroids


def geometry_gate_no_template(
    centers: Sequence[Sequence[float]],
    pitch_px: Optional[float] = None,
    outlier_k_mad: float = 5.0,
    max_radius_ratio: float = 2.5,
    radial_cluster_balance_tol: int = 2,
    min_cluster_sep_ratio: float = 0.12,
) -> Dict[str, Any]:
    """
    Lightweight geometry gate without template ordering.

    Returns:
      {
        "gate_pass": bool,
        "gate_reason": str,
        "gate_reasons": list[str],
        ...
      }
    """
    pts = _to_points_array(centers, n_expected=12)
    c, cdbg = _robust_chip_center(pts, center_mode="median", trim_outliers=2)
    r = np.linalg.norm(pts - c[None, :], axis=1)

    r_med = float(np.median(r))
    r_mad = float(np.median(np.abs(r - r_med)))
    if r_mad < 1e-6:
        r_mad = 1e-6
    outlier_thr = float(max(1e-6, float(outlier_k_mad) * r_mad))
    outlier_mask = np.abs(r - r_med) > outlier_thr
    outlier_indices = np.where(outlier_mask)[0].astype(int).tolist()

    ratio = float(np.max(r) / max(r_med, 1e-6))
    pitch = (
        float(pitch_px)
        if (pitch_px is not None and np.isfinite(float(pitch_px)) and float(pitch_px) > 0)
        else _estimate_pitch_from_centers(pts)
    )
    if not np.isfinite(pitch) or pitch <= 0:
        pitch = 1.0

    reasons: list[str] = []
    if len(outlier_indices) > 0:
        reasons.append("outlier_centers")
    if ratio > float(max_radius_ratio):
        reasons.append("radius_ratio_exceeds")

    try:
        labels, centroids = _kmeans_1d(r, k=3, iters=24)
        order = np.argsort(centroids)
        remap = {int(old): int(new) for new, old in enumerate(order.tolist())}
        labels_sorted = np.asarray([remap[int(x)] for x in labels], dtype=np.int32)
        centers_sorted = centroids[order]
        counts = [int(np.sum(labels_sorted == i)) for i in range(3)]
        if any(abs(int(cnt) - 4) > int(max(0, radial_cluster_balance_tol)) for cnt in counts):
            reasons.append("radial_clusters_bad")

        sep = np.diff(centers_sorted)
        sep_thr = max(float(min_cluster_sep_ratio) * max(r_med, 1e-6), 0.25 * float(pitch))
        if np.any(sep < sep_thr):
            reasons.append("radial_cluster_separation_low")
    except Exception:
        counts = []
        centers_sorted = np.asarray([], dtype=np.float32)
        sep = np.asarray([], dtype=np.float32)
        sep_thr = float("nan")
        reasons.append("radial_clusters_unresolved")

    gate_pass = len(reasons) == 0
    gate_reason = "ok" if gate_pass else "+".join(sorted(set(reasons)))
    return {
        "gate_pass": bool(gate_pass),
        "gate_reason": str(gate_reason),
        "gate_reasons": list(sorted(set(reasons))),
        "chip_center_px": cdbg["chip_center_px"],
        "radius_median_px": float(r_med),
        "radius_mad_px": float(r_mad),
        "radius_outlier_thr_px": float(outlier_thr),
        "radius_max_ratio": float(ratio),
        "outlier_indices": [int(i) for i in outlier_indices],
        "radial_cluster_counts": [int(x) for x in counts],
        "radial_cluster_centers_px": [float(x) for x in centers_sorted.tolist()],
        "radial_cluster_separation_px": [float(x) for x in sep.tolist()],
        "radial_cluster_sep_thr_px": float(sep_thr),
        "pitch_px": float(pitch),
    }


def _ring_mean_intensity(
    image: np.ndarray,
    inner_ratio: float = 0.25,
    outer_ratio: float = 0.48,
) -> float:
    """Mean grayscale intensity in a ring ROI."""
    if image.ndim != 3 or image.shape[2] < 3:
        raise ReferenceSelectionError(f"Invalid slice shape for intensity check: {image.shape}")

    img = image.astype(np.float32)
    if img.max() > 1.5:
        img = img / 255.0

    gray = img.mean(axis=2)
    h, w = gray.shape
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r_max = min(h, w) * 0.5

    inner = max(0.0, float(inner_ratio)) * r_max
    outer = max(inner + 1.0, float(outer_ratio) * r_max)

    mask = (rr >= inner) & (rr <= outer)
    if not np.any(mask):
        return float(np.mean(gray))
    return float(np.mean(gray[mask]))


def select_reference_indices_geometry(
    centers: Sequence[Sequence[float]],
    blank_index: int,
    pitch_px: Optional[float] = None,
    perp_thr_ratio: float = 0.35,
    center_mode: str = "median",
    center_trim_outliers: int = 2,
) -> Dict[str, Any]:
    """
    Geometry-driven selection of two inner references on BLANK arm.

    Returns:
      {
        "reference_indices": [blank, ref_near_blank, ref_near_center],
        "blank_index": int,
        "pitch_px": float,
        "perp_thr_px": float,
        "candidate_count": int,
        "reason": str,
        "candidate_debug": list[dict],
        "chip_center_px": [cx, cy],
      }
    """
    pts = _to_points_array(centers, n_expected=12)

    blank = int(blank_index)
    if not (0 <= blank < 12):
        raise ReferenceSelectionError(f"blank_index out of range: {blank}")

    center, cdbg = _robust_chip_center(
        pts,
        center_mode=str(center_mode),
        trim_outliers=int(max(0, center_trim_outliers)),
    )
    p_blank = pts[blank]

    vec = center - p_blank
    vec_norm = float(np.linalg.norm(vec))
    if vec_norm < 1e-6:
        raise ReferenceSelectionError("Degenerate geometry: blank->center vector too small")
    v = vec / vec_norm

    pitch = (
        float(pitch_px)
        if (pitch_px is not None and np.isfinite(float(pitch_px)) and float(pitch_px) > 0)
        else _estimate_pitch_from_centers(pts)
    )
    if not np.isfinite(pitch) or pitch <= 0:
        pitch = 1.0

    perp_thr = float(perp_thr_ratio) * float(pitch)

    candidates: list[Tuple[float, float, int]] = []
    candidate_debug: list[dict[str, float | int]] = []

    for i in range(12):
        if i == blank:
            continue
        delta = pts[i] - p_blank
        d_para = float(np.dot(delta, v))
        orth = delta - d_para * v
        d_perp = float(np.linalg.norm(orth))

        candidate_debug.append({
            "index": int(i),
            "d_para": d_para,
            "d_perp": d_perp,
        })

        if d_para > 0.0 and d_perp < perp_thr:
            candidates.append((d_para, d_perp, int(i)))

    if len(candidates) >= 2:
        candidates.sort(key=lambda t: (t[0], t[1]))
        ref_near_blank = int(candidates[0][2])
        ref_near_center = int(candidates[1][2])
        reason = "ok"
        confidence_level = "confident"
    else:
        reason = "insufficient_axis_candidates"
        ref_near_blank = blank
        ref_near_center = blank
        confidence_level = "fallback"

    return {
        "reference_indices": [int(blank), int(ref_near_blank), int(ref_near_center)],
        "blank_index": int(blank),
        "pitch_px": float(pitch),
        "perp_thr_px": float(perp_thr),
        "candidate_count": int(len(candidates)),
        "reason": reason,
        "candidate_debug": candidate_debug,
        "chip_center_px": [float(center[0]), float(center[1])],
        "center_method": str(cdbg.get("center_method", "median")),
        "reference_confidence_level": str(confidence_level),
        "reference_confident": bool(confidence_level == "confident"),
    }


def build_ref_stack_9ch(
    chamber_slices: np.ndarray,
    reference_indices: Sequence[int],
) -> np.ndarray:
    """Build ref_in stack: concat([blank, ref2, ref1]) -> (H,W,9), float32 [0,1]."""
    if chamber_slices.ndim != 4 or chamber_slices.shape[0] < 12 or chamber_slices.shape[-1] != 3:
        raise ReferenceSelectionError(f"Invalid chamber_slices shape: {chamber_slices.shape}")

    if len(reference_indices) != 3:
        raise ReferenceSelectionError(f"reference_indices must have len=3, got {reference_indices}")

    b, r2, r1 = [int(x) for x in reference_indices]
    for idx in (b, r2, r1):
        if not (0 <= idx < chamber_slices.shape[0]):
            raise ReferenceSelectionError(f"reference index out of range: {idx}")

    blank = chamber_slices[b].astype(np.float32)
    ref2 = chamber_slices[r2].astype(np.float32)
    ref1 = chamber_slices[r1].astype(np.float32)

    if blank.max() > 1.5 or ref2.max() > 1.5 or ref1.max() > 1.5:
        blank = blank / 255.0
        ref2 = ref2 / 255.0
        ref1 = ref1 / 255.0

    return np.concatenate([blank, ref2, ref1], axis=2).astype(np.float32)


def apply_reference_sanity_check(
    chamber_slices: np.ndarray,
    selection: Dict[str, Any],
    ring_inner_ratio: float = 0.25,
    ring_outer_ratio: float = 0.48,
    intensity_margin: float = 0.0,
    weak_delta_tol: float = 0.03,
    fallback_on_fail: bool = False,
) -> Dict[str, Any]:
    """
    Brightness sanity check with confidence levels.

    - confident: both refs >= blank + margin
    - weak: not confident but within weak tolerance
    - fallback: only when fallback_on_fail=True and weak
    """
    ref_indices = [int(x) for x in selection["reference_indices"]]
    blank, ref2, ref1 = ref_indices

    blank_mu = _ring_mean_intensity(chamber_slices[blank], ring_inner_ratio, ring_outer_ratio)
    ref2_mu = _ring_mean_intensity(chamber_slices[ref2], ring_inner_ratio, ring_outer_ratio)
    ref1_mu = _ring_mean_intensity(chamber_slices[ref1], ring_inner_ratio, ring_outer_ratio)
    d2 = float(ref2_mu - blank_mu)
    d1 = float(ref1_mu - blank_mu)
    min_delta = float(min(d2, d1))

    margin = float(intensity_margin)
    weak_tol = float(max(0.0, weak_delta_tol))
    if min_delta >= margin:
        level = "confident"
        sanity_reason = "sanity_ok"
    elif min_delta >= -weak_tol:
        level = "weak"
        sanity_reason = "sanity_weak"
    else:
        level = "weak"
        sanity_reason = "sanity_weak_low_contrast"

    selection = dict(selection)
    base_reason = str(selection.get("reason", "ok"))
    if level != "confident":
        selection["reason"] = sanity_reason if base_reason in {"", "ok"} else f"{base_reason}|{sanity_reason}"

    if bool(fallback_on_fail) and level == "weak":
        selection["reference_indices"] = [blank, blank, blank]
        selection["reason"] = f"{selection.get('reason', 'sanity_weak')}|sanity_fallback_blank_only"
        level = "fallback"

    selection["reference_confidence_level"] = str(level)
    selection["reference_confident"] = bool(level == "confident")
    selection["intensity_stats"] = {
        "blank": float(blank_mu),
        "ref_near_blank": float(ref2_mu),
        "ref_near_center": float(ref1_mu),
        "delta_ref_near_blank": float(d2),
        "delta_ref_near_center": float(d1),
        "margin": float(margin),
        "weak_delta_tol": float(weak_tol),
    }
    return selection


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _extract_blank_index_from_metadata(stage1_meta: Dict[str, Any]) -> Optional[int]:
    # New contract field (preferred)
    if stage1_meta.get("blank_index") is not None:
        val = int(stage1_meta["blank_index"])
        if 0 <= val < 12:
            return val

    # Existing fields
    for key in ("blank_id_pred", "blank_idx"):
        if stage1_meta.get(key) is not None:
            val = int(stage1_meta[key])
            if 0 <= val < 12:
                return val

    qm = stage1_meta.get("quality_metrics", {}) if isinstance(stage1_meta.get("quality_metrics"), dict) else {}
    for key in ("blank_index", "blank_id_pred", "blank_idx", "blank_selected_index"):
        if qm.get(key) is not None:
            val = int(qm[key])
            if 0 <= val < 12:
                return val

    return None


def _extract_centers_from_metadata(stage1_meta: Dict[str, Any]) -> Optional[np.ndarray]:
    if isinstance(stage1_meta.get("slice_centers_px"), list) and len(stage1_meta["slice_centers_px"]) >= 12:
        try:
            return _to_points_array(stage1_meta["slice_centers_px"], n_expected=12)
        except Exception:
            pass

    qm = stage1_meta.get("quality_metrics", {}) if isinstance(stage1_meta.get("quality_metrics"), dict) else {}
    for key in ("slice_centers_px", "slice_centers_aligned", "canonical_points", "projected_raw_points", "fitted_points_raw"):
        if isinstance(qm.get(key), list) and len(qm[key]) >= 12:
            try:
                return _to_points_array(qm[key], n_expected=12)
            except Exception:
                pass

    return None


def _fallback_centers_from_index(n: int = 12) -> np.ndarray:
    """Simple cross-like synthetic centers by index groups (3 per arm)."""
    dirs = np.asarray(
        [
            [0.0, -1.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
        ],
        dtype=np.float32,
    )

    pts = []
    for i in range(n):
        arm = i // 3
        radial = (i % 3) + 1
        if arm >= len(dirs):
            arm = arm % len(dirs)
        pts.append((dirs[arm] * float(radial)).tolist())
    return np.asarray(pts, dtype=np.float32)


def resolve_centers_and_blank(
    stage1_run_dir: Path,
    stage1_meta: Dict[str, Any],
) -> Tuple[np.ndarray, int, Dict[str, Any]]:
    """
    Resolve centers and blank index for Stage2 inference.

    Priority:
      1) stage1_metadata new fields (slice_centers_px, blank_index)
      2) stage1_metadata legacy fields
      3) debug_geometry_alignment.json
    """
    debug: Dict[str, Any] = {}

    centers = _extract_centers_from_metadata(stage1_meta)
    if centers is not None:
        debug["centers_source"] = "stage1_metadata"

    blank_idx = _extract_blank_index_from_metadata(stage1_meta)
    if blank_idx is not None:
        debug["blank_source"] = "stage1_metadata"

    dbg_geo = _read_json(Path(stage1_run_dir) / "debug_geometry_alignment.json")
    if centers is None:
        for key in ("slice_centers_px", "fitted_points_raw", "projected_raw_points", "canonical_points"):
            if isinstance(dbg_geo.get(key), list) and len(dbg_geo[key]) >= 12:
                centers = _to_points_array(dbg_geo[key], n_expected=12)
                debug["centers_source"] = f"debug_geometry_alignment:{key}"
                break

    if blank_idx is None and dbg_geo.get("blank_idx") is not None:
        val = int(dbg_geo["blank_idx"])
        if 0 <= val < 12:
            blank_idx = val
            debug["blank_source"] = "debug_geometry_alignment"

    if centers is None:
        raise ReferenceSelectionError(
            "Cannot resolve slice_centers_px from stage1 metadata/debug outputs. "
            "Stage1 must provide slice_centers_px aligned with chamber_slices."
        )

    if blank_idx is None:
        raise ReferenceSelectionError(
            "Cannot resolve blank_index from stage1 metadata/debug outputs. "
            "Stage1 must provide blank_index in metadata."
        )

    return centers, int(blank_idx), debug
