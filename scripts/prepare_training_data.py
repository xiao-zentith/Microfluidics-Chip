"""
Stage2 training data preparation (Stage1-lite only).

Mainline:
  YOLO -> hard gate (4 arms x 3) -> BLANK-up rigid rotation -> bbox crop slices
  GT and dirty are processed independently (no bbox transfer).
  Pairing is solved in normalized coordinates (Hungarian on (p-c)/pitch).

Outputs:
  1) training.npz with keys: target_in, ref_in, labels
  2) debug audit figures under runs/stage1_lite_debug/<chip_id>/
  3) dataset_summary.json and per-sample CSV
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Fix OpenMP runtime conflict (OMP: Error #15)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
from tqdm import tqdm
import sys

# Add project root for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from microfluidics_chip.core.config import get_default_config
from microfluidics_chip.core.logger import get_logger, setup_logger
from microfluidics_chip.stage1_detection.detector import ChamberDetector
from microfluidics_chip.stage2_correction.augmentations import apply_isp_degradation
from microfluidics_chip.stage2_correction.reference_selection import (
    apply_reference_sanity_check,
    build_ref_stack_9ch,
    select_reference_indices_geometry,
)

logger = get_logger("prepare_training_data")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_CLUSTER_COLORS_BGR: List[Tuple[int, int, int]] = [
    (56, 104, 255),   # orange-red
    (56, 191, 89),    # green
    (236, 149, 37),   # blue-ish orange
    (172, 89, 255),   # purple
]


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


@dataclass
class LiteDetection:
    """Internal detection record used by stage1-lite extractor."""

    center: np.ndarray  # (2,)
    bbox_xyxy: np.ndarray  # (4,) float
    class_id: int
    confidence: float
    raw_index: int


def _safe_float(v: Any, default: float = float("nan")) -> float:
    try:
        x = float(v)
    except Exception:
        return default
    if not np.isfinite(x):
        return default
    return x


def _safe_int(v: Any, default: int = -1) -> int:
    try:
        return int(v)
    except Exception:
        return int(default)


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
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
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _circular_distance(a: float, b: float) -> float:
    return float(abs(math.atan2(math.sin(a - b), math.cos(a - b))))


def _detections_to_lite(detections: Sequence[Any]) -> List[LiteDetection]:
    out: List[LiteDetection] = []
    for i, det in enumerate(detections):
        try:
            cx = float(det.center[0])
            cy = float(det.center[1])
            x = float(det.bbox[0])
            y = float(det.bbox[1])
            w = max(1.0, float(det.bbox[2]))
            h = max(1.0, float(det.bbox[3]))
            cls_id = int(det.class_id)
            conf = float(det.confidence)
        except Exception:
            continue

        out.append(
            LiteDetection(
                center=np.asarray([cx, cy], dtype=np.float32),
                bbox_xyxy=np.asarray([x, y, x + w, y + h], dtype=np.float32),
                class_id=cls_id,
                confidence=conf,
                raw_index=int(i),
            )
        )
    return out


def _estimate_pitch_from_centers(
    centers: np.ndarray,
    trim_low_ratio: float = 0.20,
) -> Tuple[float, Dict[str, Any]]:
    """
    Robust pitch from nearest-neighbor distances.

    Rule:
      1) nn_i for each point
      2) sort nn
      3) drop smallest floor(trim_low_ratio * N)
      4) median of the remainder
    """
    pts = np.asarray(centers, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] != 2:
        return float("nan"), {
            "method": "nn_trim_low_median",
            "trim_low_ratio": float(trim_low_ratio),
            "status": "invalid_centers",
        }

    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(dmat, np.inf)
    nn = np.min(dmat, axis=1)
    nn = nn[np.isfinite(nn)]
    if nn.size == 0:
        return float("nan"), {
            "method": "nn_trim_low_median",
            "trim_low_ratio": float(trim_low_ratio),
            "status": "empty_nn",
        }

    nn_sorted = np.sort(nn.astype(np.float32))
    n = int(nn_sorted.size)
    drop_n = int(math.floor(float(max(0.0, min(0.8, trim_low_ratio))) * float(n)))
    min_keep = 4
    if n - drop_n < min_keep:
        drop_n = max(0, n - min_keep)

    trimmed = nn_sorted[drop_n:]
    if trimmed.size == 0:
        trimmed = nn_sorted
        drop_n = 0

    pitch = float(np.median(trimmed))
    if not np.isfinite(pitch) or pitch <= 1e-6:
        pitch = float("nan")

    debug = {
        "method": "nn_trim_low_median",
        "trim_low_ratio": float(trim_low_ratio),
        "drop_n": int(drop_n),
        "nn_count": int(n),
        "nn_min": float(np.min(nn_sorted)),
        "nn_median": float(np.median(nn_sorted)),
        "nn_max": float(np.max(nn_sorted)),
        "pitch_est": float(pitch) if np.isfinite(pitch) else None,
    }
    return float(pitch), debug


def _dedup_by_center(
    detections: Sequence[LiteDetection],
    pitch_init: float,
    merge_ratio: float = 0.35,
) -> Tuple[List[LiteDetection], Dict[str, Any]]:
    if len(detections) <= 1:
        return list(detections), {
            "n_raw": int(len(detections)),
            "n_after": int(len(detections)),
            "d_merge_px": 0.0,
            "removed_raw_indices": [],
        }

    if not np.isfinite(pitch_init) or pitch_init <= 0:
        return list(detections), {
            "n_raw": int(len(detections)),
            "n_after": int(len(detections)),
            "d_merge_px": None,
            "removed_raw_indices": [],
            "status": "pitch_invalid_skip_dedup",
        }

    d_merge = float(max(0.0, merge_ratio) * float(pitch_init))
    order = sorted(
        list(detections),
        key=lambda d: (-float(d.confidence), int(d.raw_index)),
    )

    kept: List[LiteDetection] = []
    removed_raw: List[int] = []

    for det in order:
        is_dup = False
        for k in kept:
            if float(np.linalg.norm(det.center - k.center)) < d_merge:
                is_dup = True
                break
        if is_dup:
            removed_raw.append(int(det.raw_index))
        else:
            kept.append(det)

    return kept, {
        "n_raw": int(len(detections)),
        "n_after": int(len(kept)),
        "d_merge_px": float(d_merge),
        "removed_raw_indices": [int(i) for i in sorted(removed_raw)],
    }


def _order_detections(detections: Sequence[LiteDetection], order_policy: str) -> List[LiteDetection]:
    policy = str(order_policy).strip().lower()
    if policy == "confidence_desc":
        return sorted(
            list(detections),
            key=lambda d: (-float(d.confidence), int(d.raw_index)),
        )
    if policy == "model_order":
        return sorted(list(detections), key=lambda d: int(d.raw_index))
    raise ValueError(f"Unsupported detection_order_policy: {order_policy}")


def _kmeans_arm_split(
    centers: np.ndarray,
    robust_center: np.ndarray,
    random_state: int,
    n_init: int,
) -> Dict[str, Any]:
    vec = centers - robust_center[None, :]
    theta = np.arctan2(vec[:, 1], vec[:, 0]).astype(np.float32)
    feats = np.stack([np.cos(theta), np.sin(theta)], axis=1).astype(np.float32)

    cv2.setRNGSeed(int(random_state))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 120, 1e-4)

    compactness, labels_cv, _ = cv2.kmeans(
        feats,
        4,
        None,
        criteria,
        int(max(1, n_init)),
        cv2.KMEANS_PP_CENTERS,
    )

    labels = labels_cv.reshape(-1).astype(np.int32)

    cluster_angles: Dict[int, float] = {}
    for cid in range(4):
        idx = np.where(labels == cid)[0]
        if idx.size == 0:
            cluster_angles[cid] = float("nan")
            continue
        vv = feats[idx]
        mean_v = np.mean(vv, axis=0)
        cluster_angles[cid] = float(math.atan2(float(mean_v[1]), float(mean_v[0])))

    if any(not np.isfinite(cluster_angles[c]) for c in range(4)):
        return {
            "ok": False,
            "reason": "gate_cluster_empty",
            "labels": labels,
            "theta": theta,
            "compactness": float(compactness),
        }

    order = sorted(range(4), key=lambda c: float(cluster_angles[c]))
    remap = {int(old): int(new) for new, old in enumerate(order)}
    labels_ordered = np.asarray([remap[int(lb)] for lb in labels], dtype=np.int32)
    ordered_angles = [float(cluster_angles[int(old)]) for old in order]
    counts = [int(np.sum(labels_ordered == i)) for i in range(4)]

    return {
        "ok": True,
        "reason": "ok",
        "labels": labels_ordered,
        "theta": theta,
        "counts": counts,
        "cluster_angles": ordered_angles,
        "compactness": float(compactness),
        "features": feats,
    }


def _validate_cluster_radial_structure(
    radii: np.ndarray,
    labels: np.ndarray,
    pitch_px: float,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    reasons: List[str] = []
    details: Dict[str, Any] = {"clusters": []}

    if not np.isfinite(pitch_px) or pitch_px <= 0:
        reasons.append("pitch_invalid")
        return False, reasons, details

    min_gap = float(0.08 * pitch_px)
    max_gap = float(1.80 * pitch_px)
    max_ratio = 4.0

    for cid in range(4):
        idx = np.where(labels == cid)[0].astype(int)
        if idx.size != 3:
            reasons.append("arm_count_not_3")
            details["clusters"].append(
                {
                    "cluster_id": int(cid),
                    "count": int(idx.size),
                }
            )
            continue

        rr = np.sort(radii[idx])[::-1]  # outer -> inner
        d_outer_mid = float(rr[0] - rr[1])
        d_mid_inner = float(rr[1] - rr[2])
        ratio = float(max(d_outer_mid, d_mid_inner) / max(1e-6, min(d_outer_mid, d_mid_inner)))

        cluster_ok = True
        if d_outer_mid <= min_gap or d_mid_inner <= min_gap:
            reasons.append("arm_radial_gap_too_small")
            cluster_ok = False
        if d_outer_mid >= max_gap or d_mid_inner >= max_gap:
            reasons.append("arm_radial_gap_too_large")
            cluster_ok = False
        if ratio > max_ratio:
            reasons.append("arm_radial_gap_ratio_bad")
            cluster_ok = False

        details["clusters"].append(
            {
                "cluster_id": int(cid),
                "count": int(idx.size),
                "radii_outer_mid_inner": [float(rr[0]), float(rr[1]), float(rr[2])],
                "d_outer_mid": float(d_outer_mid),
                "d_mid_inner": float(d_mid_inner),
                "gap_ratio": float(ratio),
                "ok": bool(cluster_ok),
            }
        )

    ok = len(reasons) == 0
    details["thresholds"] = {
        "min_gap_px": float(min_gap),
        "max_gap_px": float(max_gap),
        "max_gap_ratio": float(max_ratio),
    }
    return bool(ok), sorted(set(reasons)), details


def _attempt_reassign_4233(
    labels: np.ndarray,
    theta: np.ndarray,
    raw_indices: Sequence[int],
    cluster_angles: Sequence[float],
    radii: np.ndarray,
    pitch_px: float,
) -> Tuple[np.ndarray, bool, Dict[str, Any]]:
    """Allow one deterministic reassignment for 4-2-3-3 to 3-3-3-3."""
    labels = np.asarray(labels, dtype=np.int32).copy()
    counts = [int(np.sum(labels == cid)) for cid in range(4)]

    debug: Dict[str, Any] = {
        "triggered": False,
        "applied": False,
        "reason": "not_4233",
        "counts_before": counts,
    }

    if sorted(counts) != [2, 3, 3, 4]:
        return labels, False, debug

    donor = int(np.where(np.asarray(counts, dtype=np.int32) == 4)[0][0])
    receiver = int(np.where(np.asarray(counts, dtype=np.int32) == 2)[0][0])

    debug["triggered"] = True
    debug["donor_cluster"] = int(donor)
    debug["receiver_cluster"] = int(receiver)

    # In angle-sorted cluster IDs 0..3, adjacency is +/-1 on circle.
    diff = abs(donor - receiver)
    adjacent = bool(diff == 1 or diff == 3)
    if not adjacent:
        debug["reason"] = "cluster_nonadjacent_4233"
        return labels, False, debug

    donor_mu = float(cluster_angles[donor])
    recv_mu = float(cluster_angles[receiver])

    donor_idx = np.where(labels == donor)[0].astype(int).tolist()
    if len(donor_idx) != 4:
        debug["reason"] = "donor_count_unexpected"
        return labels, False, debug

    # transfer_cost = dist(to receiver) - dist(to donor), lower is better.
    candidates: List[Tuple[float, int, int]] = []
    for i in donor_idx:
        cost = _circular_distance(float(theta[i]), recv_mu) - _circular_distance(float(theta[i]), donor_mu)
        candidates.append((float(cost), int(raw_indices[i]), int(i)))

    candidates.sort(key=lambda x: (x[0], x[1]))
    pick = int(candidates[0][2])

    reassigned = labels.copy()
    reassigned[pick] = int(receiver)
    counts_after = [int(np.sum(reassigned == cid)) for cid in range(4)]

    if any(c != 3 for c in counts_after):
        debug["reason"] = "counts_not_3333_after_reassign"
        debug["counts_after"] = counts_after
        return labels, False, debug

    # Post-check: radial structure must pass.
    ok_structure, reasons, structure_dbg = _validate_cluster_radial_structure(
        radii=radii,
        labels=reassigned,
        pitch_px=float(pitch_px),
    )
    debug["counts_after"] = counts_after
    debug["moved_point_local_index"] = int(pick)
    debug["moved_point_raw_index"] = int(raw_indices[pick])
    debug["structure_reasons_after"] = reasons

    if not ok_structure:
        debug["reason"] = "cluster_reassign_failed"
        debug["structure_after"] = structure_dbg
        return labels, False, debug

    debug["reason"] = "reassign_once_ok"
    debug["applied"] = True
    debug["structure_after"] = structure_dbg
    return reassigned, True, debug


def _select_blank_index(
    detections: Sequence[LiteDetection],
    robust_center: np.ndarray,
    blank_class_id: int,
) -> Optional[int]:
    if len(detections) == 0:
        return None

    centers = np.asarray([d.center for d in detections], dtype=np.float32)
    radii = np.linalg.norm(centers - robust_center[None, :], axis=1)
    max_r = float(np.max(radii)) if radii.size > 0 else 1.0
    if max_r <= 1e-6:
        max_r = 1.0

    candidates: List[Tuple[float, float, float, int]] = []
    for i, d in enumerate(detections):
        if int(d.class_id) != int(blank_class_id):
            continue
        conf = float(d.confidence)
        r_norm = float(radii[i] / max_r)
        score = conf + 0.05 * r_norm
        candidates.append((score, conf, r_norm, int(i)))

    if not candidates:
        return None

    candidates.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    return int(candidates[0][3])


def _rotate_points(pts: np.ndarray, affine_2x3: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float32).reshape(1, -1, 2)
    out = cv2.transform(p, affine_2x3).reshape(-1, 2)
    return out.astype(np.float32)


def _rotate_bbox_xyxy(bbox_xyxy: Sequence[float], affine_2x3: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    corners = np.asarray(
        [
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2],
        ],
        dtype=np.float32,
    ).reshape(1, 4, 2)
    rc = cv2.transform(corners, affine_2x3).reshape(4, 2)
    xx1 = float(np.min(rc[:, 0]))
    yy1 = float(np.min(rc[:, 1]))
    xx2 = float(np.max(rc[:, 0]))
    yy2 = float(np.max(rc[:, 1]))
    return np.asarray([xx1, yy1, xx2, yy2], dtype=np.float32)


def _crop_with_reflect_pad_and_resize(
    image: np.ndarray,
    bbox_xyxy: Sequence[float],
    out_hw: Tuple[int, int],
) -> Tuple[np.ndarray, List[int]]:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]

    ix1 = int(math.floor(x1))
    iy1 = int(math.floor(y1))
    ix2 = int(math.ceil(x2))
    iy2 = int(math.ceil(y2))

    if ix2 <= ix1:
        ix2 = ix1 + 1
    if iy2 <= iy1:
        iy2 = iy1 + 1

    pad_l = max(0, -ix1)
    pad_t = max(0, -iy1)
    pad_r = max(0, ix2 - w)
    pad_b = max(0, iy2 - h)

    if pad_l or pad_t or pad_r or pad_b:
        src = cv2.copyMakeBorder(
            image,
            pad_t,
            pad_b,
            pad_l,
            pad_r,
            borderType=cv2.BORDER_REFLECT_101,
        )
    else:
        src = image

    xx1 = ix1 + pad_l
    yy1 = iy1 + pad_t
    xx2 = ix2 + pad_l
    yy2 = iy2 + pad_t

    patch = src[yy1:yy2, xx1:xx2]
    if patch.size == 0:
        patch = np.zeros((1, 1, 3), dtype=np.uint8)

    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    if patch.shape[0] != out_h or patch.shape[1] != out_w:
        patch = cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_AREA)

    # For metadata/debug overlay, keep clipped bbox in this image coordinates.
    clip_x1 = int(max(0, min(w - 1, ix1)))
    clip_y1 = int(max(0, min(h - 1, iy1)))
    clip_x2 = int(max(clip_x1 + 1, min(w, ix2)))
    clip_y2 = int(max(clip_y1 + 1, min(h, iy2)))

    return patch.astype(np.uint8), [clip_x1, clip_y1, clip_x2, clip_y2]


def _bbox_coverage_in_square(
    bbox_xyxy: Sequence[float],
    square_xyxy: Sequence[float],
) -> float:
    bx1, by1, bx2, by2 = [float(v) for v in bbox_xyxy]
    sx1, sy1, sx2, sy2 = [float(v) for v in square_xyxy]

    iw = max(0.0, min(bx2, sx2) - max(bx1, sx1))
    ih = max(0.0, min(by2, sy2) - max(by1, sy1))
    inter = iw * ih
    area_bbox = max(1e-6, max(0.0, bx2 - bx1) * max(0.0, by2 - by1))
    return float(inter / area_bbox)


def _linear_sum_assignment_fallback(cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n_rows, n_cols = cost.shape
    pairs: List[Tuple[float, int, int]] = []
    for r in range(n_rows):
        for c in range(n_cols):
            pairs.append((float(cost[r, c]), int(r), int(c)))
    pairs.sort(key=lambda x: x[0])

    used_r = set()
    used_c = set()
    rows: List[int] = []
    cols: List[int] = []
    for _, r, c in pairs:
        if r in used_r or c in used_c:
            continue
        used_r.add(r)
        used_c.add(c)
        rows.append(r)
        cols.append(c)
        if len(rows) >= min(n_rows, n_cols):
            break

    return np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)


def _linear_sum_assign(cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore

        rows, cols = linear_sum_assignment(cost)
        return np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32), "scipy"
    except Exception:
        rows, cols = _linear_sum_assignment_fallback(cost)
        return rows, cols, "greedy_fallback"


def _build_slice_grid(
    slices: np.ndarray,
    title: str,
    highlight_indices: Optional[Sequence[int]] = None,
    pitch_px: float = float("nan"),
    crop_side_min_px: float = float("nan"),
    crop_side_max_px: float = float("nan"),
    crop_side_bbox_px: Optional[Sequence[float]] = None,
    crop_side_final_px: Optional[Sequence[float]] = None,
    crop_clipped_by_max: Optional[Sequence[bool]] = None,
    crop_bbox_coverage: Optional[Sequence[float]] = None,
) -> np.ndarray:
    if slices.ndim != 4 or slices.shape[0] < 1:
        canvas = np.zeros((128, 512, 3), dtype=np.uint8)
        cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(canvas, "no slices", (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
        return canvas

    n = min(12, int(slices.shape[0]))
    h, w = int(slices.shape[1]), int(slices.shape[2])

    cols = 4
    rows = int(math.ceil(n / float(cols)))
    gap = 8
    head_h = 36

    canvas_h = head_h + rows * h + (rows + 1) * gap
    canvas_w = cols * w + (cols + 1) * gap
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    cv2.putText(canvas, title, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"pitch={pitch_px:.2f}px side_min={crop_side_min_px:.1f} side_max={crop_side_max_px:.1f}",
        (10, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    hi = set(int(i) for i in (highlight_indices or []))

    for i in range(n):
        r = i // cols
        c = i % cols
        x0 = gap + c * (w + gap)
        y0 = head_h + gap + r * (h + gap)
        tile = slices[i]
        canvas[y0:y0 + h, x0:x0 + w] = tile

        box_color = (180, 180, 180)
        if i in hi:
            box_color = (60, 220, 60)
        cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), box_color, 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"idx {i}",
            (x0 + 4, y0 + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            box_color,
            1,
            cv2.LINE_AA,
        )
        sb = float(crop_side_bbox_px[i]) if (crop_side_bbox_px is not None and i < len(crop_side_bbox_px)) else float("nan")
        sf = float(crop_side_final_px[i]) if (crop_side_final_px is not None and i < len(crop_side_final_px)) else float("nan")
        cov = float(crop_bbox_coverage[i]) if (crop_bbox_coverage is not None and i < len(crop_bbox_coverage)) else float("nan")
        clip_max = bool(crop_clipped_by_max[i]) if (crop_clipped_by_max is not None and i < len(crop_clipped_by_max)) else False
        tag = " clip_max" if clip_max else ""
        cv2.putText(
            canvas,
            f"sb={sb:.1f} sf={sf:.1f} cov={cov:.2f}{tag}",
            (x0 + 4, y0 + h - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

    return canvas


def _draw_overlay(
    image: np.ndarray,
    centers: np.ndarray,
    bboxes: np.ndarray,
    blank_index: int,
    labels_4arm: Optional[np.ndarray],
    title: str,
    pitch_px: float,
    rotation_deg_final: float = float("nan"),
    blank_above_center: Optional[bool] = None,
    blank_y_rank: Optional[int] = None,
    reassign_info: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    vis = image.copy()

    n = int(min(12, centers.shape[0], bboxes.shape[0]))
    for i in range(n):
        if labels_4arm is not None and i < labels_4arm.shape[0]:
            cid = int(labels_4arm[i])
            col = _CLUSTER_COLORS_BGR[cid % len(_CLUSTER_COLORS_BGR)]
        else:
            cid = -1
            col = (0, 255, 255)

        x1, y1, x2, y2 = [int(round(float(v))) for v in bboxes[i].tolist()]
        cx, cy = [int(round(float(v))) for v in centers[i].tolist()]

        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), 3, col, -1, cv2.LINE_AA)

        text = f"{i} c{cid}" if cid >= 0 else f"{i}"
        cv2.putText(vis, text, (cx + 4, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        if int(i) == int(blank_index):
            cv2.drawMarker(
                vis,
                (cx, cy),
                (0, 255, 255),
                markerType=cv2.MARKER_STAR,
                markerSize=16,
                thickness=2,
                line_type=cv2.LINE_AA,
            )
            cv2.putText(vis, "BLANK", (cx + 8, cy + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 1, cv2.LINE_AA)

    if reassign_info and bool(reassign_info.get("applied", False)):
        moved = _safe_int(reassign_info.get("moved_point_local_index"), -1)
        if 0 <= moved < n:
            mx, my = [int(round(float(v))) for v in centers[moved].tolist()]
            cv2.circle(vis, (mx, my), 10, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, "reassign once", (mx + 10, my + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    y = 20
    cv2.putText(vis, title, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    y += 20
    cv2.putText(vis, f"pitch_final={pitch_px:.2f}px", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 220, 220), 1, cv2.LINE_AA)
    y += 20
    cv2.putText(
        vis,
        f"rotation_deg_final={rotation_deg_final:.2f} blank_above_center={blank_above_center} blank_y_rank={blank_y_rank}",
        (10, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    y += 20
    cv2.putText(vis, "Legend:", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    y += 18
    cv2.putText(vis, "Colored box/dot = 4 arm clusters (kmeans cos/sin)", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 210, 210), 1, cv2.LINE_AA)
    y += 18
    cv2.putText(vis, "Yellow star = BLANK chamber", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1, cv2.LINE_AA)

    return vis


def _draw_fail_overlay(base_image: np.ndarray, title: str, reason: str) -> np.ndarray:
    vis = base_image.copy() if base_image is not None else np.zeros((480, 800, 3), dtype=np.uint8)
    cv2.putText(vis, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, f"SKIP: {reason}", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (70, 70, 255), 2, cv2.LINE_AA)
    return vis


def _draw_pairing(
    dirty_img: np.ndarray,
    dirty_centers: np.ndarray,
    gt_img: np.ndarray,
    gt_centers: np.ndarray,
    mapping_dirty_to_gt: Sequence[int],
    errors_norm: Sequence[float],
    thr_norm: float,
    title: str,
    dirty_blank_idx: Optional[int] = None,
    gt_blank_idx: Optional[int] = None,
    blank_anchor_error_norm: float = float("nan"),
) -> np.ndarray:
    h = int(max(dirty_img.shape[0], gt_img.shape[0]))
    w1 = int(dirty_img.shape[1])
    w2 = int(gt_img.shape[1])
    gap = 40

    canvas = np.zeros((h, w1 + gap + w2, 3), dtype=np.uint8)
    canvas[: dirty_img.shape[0], :w1] = dirty_img
    canvas[: gt_img.shape[0], w1 + gap:w1 + gap + w2] = gt_img

    # headers
    cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "left=dirty(rotated) right=gt(rotated)", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 220, 220), 1, cv2.LINE_AA)

    for i in range(min(12, dirty_centers.shape[0])):
        dx = int(round(float(dirty_centers[i, 0])))
        dy = int(round(float(dirty_centers[i, 1])))
        gi = int(mapping_dirty_to_gt[i]) if i < len(mapping_dirty_to_gt) else -1
        if gi < 0 or gi >= gt_centers.shape[0]:
            continue
        gx = int(round(float(gt_centers[gi, 0]))) + w1 + gap
        gy = int(round(float(gt_centers[gi, 1])))

        err = float(errors_norm[i]) if i < len(errors_norm) else float("nan")
        good = bool(np.isfinite(err) and err <= thr_norm)
        is_blank_anchor = bool(i == _safe_int(dirty_blank_idx, -1) and gi == _safe_int(gt_blank_idx, -1))
        if is_blank_anchor:
            col = (0, 255, 255)
        else:
            col = (80, 220, 80) if good else (80, 80, 255)

        cv2.circle(canvas, (dx, dy), 3, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, (gx, gy), 3, col, -1, cv2.LINE_AA)
        cv2.line(canvas, (dx, dy), (gx, gy), col, 2 if is_blank_anchor else 1, cv2.LINE_AA)

        cv2.putText(canvas, f"d{i}", (dx + 3, dy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"g{gi}", (gx + 3, gy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
        if np.isfinite(err):
            midx = int((dx + gx) / 2)
            midy = int((dy + gy) / 2)
            cv2.putText(canvas, f"{err:.2f}", (midx + 2, midy - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)

    valid = [float(e) for e in errors_norm if np.isfinite(float(e))]
    if valid:
        mean_v = float(np.mean(valid))
        p95_v = float(np.percentile(valid, 95))
        max_v = float(np.max(valid))
    else:
        mean_v = float("nan")
        p95_v = float("nan")
        max_v = float("nan")

    y = 68
    cv2.putText(canvas, f"thr_norm={thr_norm:.2f}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
    y += 18
    cv2.putText(canvas, f"norm_err mean/p95/max = {mean_v:.2f}/{p95_v:.2f}/{max_v:.2f}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
    y += 18
    cv2.putText(
        canvas,
        f"blank anchor: d{_safe_int(dirty_blank_idx, -1)}->g{_safe_int(gt_blank_idx, -1)} err={blank_anchor_error_norm:.2f}",
        (10, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    y += 18
    cv2.putText(canvas, "line color: yellow=blank anchor, green=<=thr, red=>thr", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1, cv2.LINE_AA)

    return canvas


def _build_pair_compare_grid(
    dirty_slices: np.ndarray,
    gt_slices: np.ndarray,
    mapping_dirty_to_gt: Sequence[int],
) -> np.ndarray:
    if dirty_slices.ndim != 4 or gt_slices.ndim != 4:
        return np.zeros((120, 480, 3), dtype=np.uint8)

    n = min(12, dirty_slices.shape[0])
    h, w = int(dirty_slices.shape[1]), int(dirty_slices.shape[2])

    cols = 3
    rows = int(math.ceil(n / float(cols)))
    gap = 8
    top_h = 30

    cell_w = 3 * w + 4 * gap
    cell_h = h + 30

    canvas_h = top_h + rows * cell_h + gap
    canvas_w = cols * cell_w + gap
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    cv2.putText(canvas, "dirty -> gt mapped slice compare (dirty | gt | absdiff)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)

    for i in range(n):
        r = i // cols
        c = i % cols
        x0 = gap + c * cell_w
        y0 = top_h + r * cell_h

        gi = int(mapping_dirty_to_gt[i]) if i < len(mapping_dirty_to_gt) else -1
        if gi < 0 or gi >= gt_slices.shape[0]:
            continue

        dirty = dirty_slices[i]
        gt = gt_slices[gi]
        diff = cv2.absdiff(dirty, gt)

        canvas[y0 + 24:y0 + 24 + h, x0 + gap:x0 + gap + w] = dirty
        canvas[y0 + 24:y0 + 24 + h, x0 + 2 * gap + w:x0 + 2 * gap + 2 * w] = gt
        canvas[y0 + 24:y0 + 24 + h, x0 + 3 * gap + 2 * w:x0 + 3 * gap + 3 * w] = diff

        cv2.putText(canvas, f"d{i} -> g{gi}", (x0 + gap, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 220, 220), 1, cv2.LINE_AA)

    return canvas


def _normalize_points(centers: np.ndarray, robust_center: np.ndarray, pitch_px: float) -> np.ndarray:
    p = float(max(1e-6, pitch_px))
    return (centers - robust_center[None, :]) / p


def _match_dirty_to_gt_normalized(
    dirty_centers: np.ndarray,
    dirty_center_ref: np.ndarray,
    dirty_pitch: float,
    gt_centers: np.ndarray,
    gt_center_ref: np.ndarray,
    gt_pitch: float,
    thr_norm: float,
    dirty_blank_idx: Optional[int] = None,
    gt_blank_idx: Optional[int] = None,
    enforce_blank_anchor: bool = True,
) -> Dict[str, Any]:
    d_norm = _normalize_points(dirty_centers, dirty_center_ref, dirty_pitch)
    g_norm = _normalize_points(gt_centers, gt_center_ref, gt_pitch)

    mapping = [-1] * int(dirty_centers.shape[0])
    errs = [float("nan")] * int(dirty_centers.shape[0])
    blank_anchor_error = float("nan")
    blank_anchor_ok = False

    n = int(dirty_centers.shape[0])
    if n != int(gt_centers.shape[0]):
        return {
            "ok": False,
            "reason": "matching_incomplete",
            "mapping_dirty_to_gt": mapping,
            "errors_norm": errs,
            "matching_solver": "none",
            "blank_anchor_error_norm": float(blank_anchor_error),
            "blank_to_blank_anchor_ok": bool(blank_anchor_ok),
            "matching_error_norm_mean": float("nan"),
            "matching_error_norm_p95": float("nan"),
            "matching_error_norm_max": float("nan"),
            "matching_thr_norm_used": float(thr_norm),
        }

    if bool(enforce_blank_anchor):
        db = _safe_int(dirty_blank_idx, -1)
        gb = _safe_int(gt_blank_idx, -1)
        if not (0 <= db < n and 0 <= gb < n):
            return {
                "ok": False,
                "reason": "blank_anchor_invalid",
                "mapping_dirty_to_gt": mapping,
                "errors_norm": errs,
                "matching_solver": "none",
                "blank_anchor_error_norm": float(blank_anchor_error),
                "blank_to_blank_anchor_ok": bool(blank_anchor_ok),
                "matching_error_norm_mean": float("nan"),
                "matching_error_norm_p95": float("nan"),
                "matching_error_norm_max": float("nan"),
                "matching_thr_norm_used": float(thr_norm),
            }

        blank_anchor_error = float(np.linalg.norm(d_norm[db] - g_norm[gb]))
        if blank_anchor_error > float(thr_norm):
            mapping[db] = gb
            errs[db] = float(blank_anchor_error)
            return {
                "ok": False,
                "reason": "blank_anchor_exceed_thr",
                "mapping_dirty_to_gt": mapping,
                "errors_norm": errs,
                "matching_solver": "blank_anchor_only",
                "blank_anchor_error_norm": float(blank_anchor_error),
                "blank_to_blank_anchor_ok": False,
                "matching_error_norm_mean": float(blank_anchor_error),
                "matching_error_norm_p95": float(blank_anchor_error),
                "matching_error_norm_max": float(blank_anchor_error),
                "matching_thr_norm_used": float(thr_norm),
            }

        # Fix BLANK->BLANK, solve Hungarian on remaining 11x11.
        dirty_idx = [i for i in range(n) if i != db]
        gt_idx = [j for j in range(n) if j != gb]
        cost_sub = np.linalg.norm(d_norm[np.asarray(dirty_idx)[:, None], :] - g_norm[np.asarray(gt_idx)[None, :], :], axis=2)
        rows, cols, solver_sub = _linear_sum_assign(cost_sub)

        mapping[db] = gb
        errs[db] = float(blank_anchor_error)
        for r, c in zip(rows.tolist(), cols.tolist()):
            di = int(dirty_idx[int(r)])
            gj = int(gt_idx[int(c)])
            mapping[di] = gj
            errs[di] = float(cost_sub[int(r), int(c)])
        solver = f"blank_anchor+{solver_sub}"
        blank_anchor_ok = True
    else:
        cost = np.linalg.norm(d_norm[:, None, :] - g_norm[None, :, :], axis=2)
        rows, cols, solver = _linear_sum_assign(cost)
        for r, c in zip(rows.tolist(), cols.tolist()):
            mapping[int(r)] = int(c)
            errs[int(r)] = float(cost[int(r), int(c)])
        if (
            dirty_blank_idx is not None
            and gt_blank_idx is not None
            and 0 <= _safe_int(dirty_blank_idx, -1) < n
            and 0 <= _safe_int(gt_blank_idx, -1) < n
        ):
            db = int(dirty_blank_idx)
            gb = int(gt_blank_idx)
            blank_anchor_error = float(np.linalg.norm(d_norm[db] - g_norm[gb]))
            blank_anchor_ok = bool(mapping[db] == gb)

    # Require full 1:1 mapping for 12 points.
    if any(m < 0 for m in mapping):
        return {
            "ok": False,
            "reason": "matching_incomplete",
            "mapping_dirty_to_gt": mapping,
            "errors_norm": errs,
            "matching_solver": solver,
            "blank_anchor_error_norm": float(blank_anchor_error),
            "blank_to_blank_anchor_ok": bool(blank_anchor_ok),
            "matching_error_norm_mean": float("nan"),
            "matching_error_norm_p95": float("nan"),
            "matching_error_norm_max": float("nan"),
            "matching_thr_norm_used": float(thr_norm),
        }

    arr = np.asarray([float(e) for e in errs], dtype=np.float32)
    mean_v = float(np.mean(arr))
    p95_v = float(np.percentile(arr, 95))
    max_v = float(np.max(arr))

    if max_v > float(thr_norm):
        return {
            "ok": False,
            "reason": "norm_cost_exceed_thr",
            "mapping_dirty_to_gt": mapping,
            "errors_norm": errs,
            "matching_solver": solver,
            "blank_anchor_error_norm": float(blank_anchor_error),
            "blank_to_blank_anchor_ok": bool(blank_anchor_ok),
            "matching_error_norm_mean": float(mean_v),
            "matching_error_norm_p95": float(p95_v),
            "matching_error_norm_max": float(max_v),
            "matching_thr_norm_used": float(thr_norm),
        }

    return {
        "ok": True,
        "reason": "ok",
        "mapping_dirty_to_gt": mapping,
        "errors_norm": errs,
        "matching_solver": solver,
        "blank_anchor_error_norm": float(blank_anchor_error),
        "blank_to_blank_anchor_ok": bool(blank_anchor_ok),
        "matching_error_norm_mean": float(mean_v),
        "matching_error_norm_p95": float(p95_v),
        "matching_error_norm_max": float(max_v),
        "matching_thr_norm_used": float(thr_norm),
    }


def stage1_lite_extract(
    raw_img: np.ndarray,
    yolo_detector: ChamberDetector,
    cfg: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """
    Stage1-lite extraction used by prepare_training_data.py.

    Returns None only for catastrophic unreadable input. Most failures return dict
    with gate_pass=False and fail reason in gate_reason / stage1_status.
    """
    if raw_img is None or raw_img.size == 0:
        return {
            "stage1_status": "skip",
            "gate_pass": False,
            "gate_reason": "image_unreadable",
        }

    det_raw = yolo_detector.detect(raw_img)
    det_raw = [d for d in det_raw if float(d.confidence) >= float(cfg["conf_threshold"])]
    n_det_raw = int(len(det_raw))
    dets = _detections_to_lite(det_raw)

    if len(dets) < 12:
        return {
            "stage1_status": "skip",
            "gate_pass": False,
            "gate_reason": f"n_det_lt_12:{len(dets)}",
            "n_det_raw": n_det_raw,
            "n_det_after_dedup": int(len(dets)),
        }

    centers_raw = np.asarray([d.center for d in dets], dtype=np.float32)
    pitch_init, pitch_init_dbg = _estimate_pitch_from_centers(
        centers_raw,
        trim_low_ratio=float(cfg["pitch_trim_low_ratio"]),
    )
    if not np.isfinite(pitch_init) or pitch_init <= 0:
        return {
            "stage1_status": "skip",
            "gate_pass": False,
            "gate_reason": "pitch_init_invalid",
            "n_det_raw": n_det_raw,
            "n_det_after_dedup": int(len(dets)),
            "pitch_init": None,
            "pitch_init_debug": pitch_init_dbg,
        }

    dedup_dets, dedup_dbg = _dedup_by_center(
        dets,
        pitch_init=float(pitch_init),
        merge_ratio=float(cfg["dedup_merge_ratio"]),
    )

    if len(dedup_dets) != 12:
        return {
            "stage1_status": "skip",
            "gate_pass": False,
            "gate_reason": f"n_det_not_12_after_dedup:{len(dedup_dets)}",
            "n_det_raw": n_det_raw,
            "n_det_after_dedup": int(len(dedup_dets)),
            "pitch_init": float(pitch_init),
            "pitch_init_debug": pitch_init_dbg,
            "dedup_debug": dedup_dbg,
        }

    ordered = _order_detections(dedup_dets, order_policy=str(cfg["detection_order_policy"]))

    # Recompute pitch on final 12 points as required.
    centers12 = np.asarray([d.center for d in ordered], dtype=np.float32)
    pitch_final, pitch_final_dbg = _estimate_pitch_from_centers(
        centers12,
        trim_low_ratio=float(cfg["pitch_trim_low_ratio"]),
    )
    if not np.isfinite(pitch_final) or pitch_final <= 0:
        return {
            "stage1_status": "skip",
            "gate_pass": False,
            "gate_reason": "pitch_final_invalid",
            "n_det_raw": n_det_raw,
            "n_det_after_dedup": 12,
            "pitch_init": float(pitch_init),
            "pitch_final": None,
            "pitch_init_debug": pitch_init_dbg,
            "pitch_final_debug": pitch_final_dbg,
            "dedup_debug": dedup_dbg,
        }

    robust_center = np.median(centers12, axis=0).astype(np.float32)
    polar_vec = centers12 - robust_center[None, :]
    radii = np.linalg.norm(polar_vec, axis=1)

    split = _kmeans_arm_split(
        centers=centers12,
        robust_center=robust_center,
        random_state=int(cfg["kmeans_random_state"]),
        n_init=int(cfg["kmeans_n_init"]),
    )
    if not bool(split.get("ok", False)):
        return {
            "stage1_status": "skip",
            "gate_pass": False,
            "gate_reason": str(split.get("reason", "gate_cluster_fail")),
            "n_det_raw": n_det_raw,
            "n_det_after_dedup": 12,
            "pitch_init": float(pitch_init),
            "pitch_final": float(pitch_final),
            "pitch_init_debug": pitch_init_dbg,
            "pitch_final_debug": pitch_final_dbg,
            "dedup_debug": dedup_dbg,
        }

    labels = np.asarray(split["labels"], dtype=np.int32)
    theta = np.asarray(split["theta"], dtype=np.float32)
    counts = [int(c) for c in split["counts"]]

    kmeans_reassign_applied = False
    reassign_debug: Dict[str, Any] = {}

    if any(c != 3 for c in counts):
        labels_new, applied, reassign_debug = _attempt_reassign_4233(
            labels=labels,
            theta=theta,
            raw_indices=[int(d.raw_index) for d in ordered],
            cluster_angles=[float(x) for x in split.get("cluster_angles", [0, 0, 0, 0])],
            radii=radii,
            pitch_px=float(pitch_final),
        )
        if not applied:
            gate_reason = str(reassign_debug.get("reason", "gate_cluster_count_bad"))
            if gate_reason in {"not_4233", "counts_not_3333_after_reassign", "donor_count_unexpected"}:
                gate_reason = f"gate_cluster_count_bad:{counts}"
            return {
                "stage1_status": "skip",
                "gate_pass": False,
                "gate_reason": gate_reason,
                "n_det_raw": n_det_raw,
                "n_det_after_dedup": 12,
                "pitch_init": float(pitch_init),
                "pitch_final": float(pitch_final),
                "pitch_init_debug": pitch_init_dbg,
                "pitch_final_debug": pitch_final_dbg,
                "dedup_debug": dedup_dbg,
                "kmeans_debug": {
                    "counts": counts,
                    "cluster_angles": split.get("cluster_angles", []),
                    "compactness": split.get("compactness"),
                },
                "kmeans_reassign_debug": reassign_debug,
                "kmeans_reassign_applied": False,
            }

        labels = np.asarray(labels_new, dtype=np.int32)
        counts = [int(np.sum(labels == cid)) for cid in range(4)]
        kmeans_reassign_applied = True

    # Final structure check.
    structure_ok, structure_reasons, structure_debug = _validate_cluster_radial_structure(
        radii=radii,
        labels=labels,
        pitch_px=float(pitch_final),
    )
    if not structure_ok:
        return {
            "stage1_status": "skip",
            "gate_pass": False,
            "gate_reason": "+".join(structure_reasons) if structure_reasons else "gate_radial_structure_fail",
            "n_det_raw": n_det_raw,
            "n_det_after_dedup": 12,
            "pitch_init": float(pitch_init),
            "pitch_final": float(pitch_final),
            "pitch_init_debug": pitch_init_dbg,
            "pitch_final_debug": pitch_final_dbg,
            "dedup_debug": dedup_dbg,
            "kmeans_debug": {
                "counts": counts,
                "cluster_angles": split.get("cluster_angles", []),
                "compactness": split.get("compactness"),
            },
            "kmeans_reassign_applied": bool(kmeans_reassign_applied),
            "kmeans_reassign_debug": reassign_debug,
            "structure_debug": structure_debug,
        }

    blank_index = _select_blank_index(
        detections=ordered,
        robust_center=robust_center,
        blank_class_id=int(cfg["blank_class_id"]),
    )
    if blank_index is None:
        return {
            "stage1_status": "skip",
            "gate_pass": False,
            "gate_reason": "blank_missing_or_uncertain",
            "n_det_raw": n_det_raw,
            "n_det_after_dedup": 12,
            "pitch_init": float(pitch_init),
            "pitch_final": float(pitch_final),
            "pitch_init_debug": pitch_init_dbg,
            "pitch_final_debug": pitch_final_dbg,
            "dedup_debug": dedup_dbg,
            "kmeans_debug": {
                "counts": counts,
                "cluster_angles": split.get("cluster_angles", []),
                "compactness": split.get("compactness"),
            },
            "kmeans_reassign_applied": bool(kmeans_reassign_applied),
            "kmeans_reassign_debug": reassign_debug,
            "structure_debug": structure_debug,
        }

    # BLANK-up rigid rotation with hard self-check.
    p_blank = centers12[int(blank_index)]
    v = p_blank - robust_center
    norm_v = float(np.linalg.norm(v))
    if norm_v <= 1e-6:
        return {
            "stage1_status": "skip",
            "gate_pass": False,
            "gate_reason": "blank_center_vector_degenerate",
            "n_det_raw": n_det_raw,
            "n_det_after_dedup": 12,
            "pitch_init": float(pitch_init),
            "pitch_final": float(pitch_final),
        }

    h, w = raw_img.shape[:2]
    theta_blank = float(math.atan2(float(v[1]), float(v[0])))
    target_theta = -0.5 * math.pi
    rot_deg_initial = float(math.degrees(target_theta - theta_blank))

    bboxes12 = np.asarray([d.bbox_xyxy for d in ordered], dtype=np.float32)

    def _apply_rotation(rot_deg_used: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m = cv2.getRotationMatrix2D(
            (float(robust_center[0]), float(robust_center[1])),
            float(rot_deg_used),
            1.0,
        ).astype(np.float32)
        img_rot = cv2.warpAffine(
            raw_img,
            m,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        centers_rot = _rotate_points(centers12, m)
        bboxes_rot = np.asarray([_rotate_bbox_xyxy(b, m) for b in bboxes12], dtype=np.float32)
        return m, img_rot, centers_rot, bboxes_rot

    M, rot_img, rot_centers, rot_bboxes_det = _apply_rotation(rot_deg_initial)
    blank_above_center = bool(float(rot_centers[int(blank_index), 1]) < float(robust_center[1]))
    rot_deg_final = float(rot_deg_initial)
    if not blank_above_center:
        rot_deg_final = float(rot_deg_initial + 180.0)
        M, rot_img, rot_centers, rot_bboxes_det = _apply_rotation(rot_deg_final)
        blank_above_center = bool(float(rot_centers[int(blank_index), 1]) < float(robust_center[1]))

    y_order = np.argsort(rot_centers[:, 1])
    blank_y_rank_after_rotation = int(np.where(y_order == int(blank_index))[0][0])

    # Crop from rotated image by stabilized square window.
    out_h = int(cfg["slice_h"])
    out_w = int(cfg["slice_w"])
    margin_scale = float(cfg.get("crop_margin_scale", cfg.get("crop_expand_scale", 1.0)))
    side_min_ratio = float(cfg.get("crop_side_min_ratio", 0.55))
    side_max_ratio = float(cfg.get("crop_side_max_ratio", 1.35))

    side_min_px = float(max(1.0, side_min_ratio * float(pitch_final)))
    side_max_px = float(max(side_min_px, side_max_ratio * float(pitch_final)))

    slices: List[np.ndarray] = []
    slice_bboxes_xyxy: List[List[int]] = []
    crop_side_bbox_px: List[float] = []
    crop_side_final_px: List[float] = []
    crop_clipped_by_max: List[bool] = []
    crop_bbox_coverage: List[float] = []

    for i in range(12):
        x1, y1, x2, y2 = [float(vv) for vv in rot_bboxes_det[i].tolist()]
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)

        ew = max(1.0, bw * margin_scale)
        eh = max(1.0, bh * margin_scale)
        side_bbox = float(max(ew, eh))
        final_side = float(np.clip(side_bbox, side_min_px, side_max_px))

        ex1 = cx - 0.5 * final_side
        ey1 = cy - 0.5 * final_side
        ex2 = cx + 0.5 * final_side
        ey2 = cy + 0.5 * final_side

        patch, clip_box = _crop_with_reflect_pad_and_resize(
            image=rot_img,
            bbox_xyxy=[ex1, ey1, ex2, ey2],
            out_hw=(out_h, out_w),
        )
        slices.append(patch)
        slice_bboxes_xyxy.append([int(vv) for vv in clip_box])
        crop_side_bbox_px.append(float(side_bbox))
        crop_side_final_px.append(float(final_side))
        crop_clipped_by_max.append(bool(side_bbox > side_max_px + 1e-6))
        cov = _bbox_coverage_in_square(
            bbox_xyxy=[x1, y1, x2, y2],
            square_xyxy=[ex1, ey1, ex2, ey2],
        )
        crop_bbox_coverage.append(float(cov))

    slices_uint8 = np.asarray(slices, dtype=np.uint8)
    cov_arr = np.asarray(crop_bbox_coverage, dtype=np.float32)
    clip_arr = np.asarray(crop_clipped_by_max, dtype=np.uint8)

    return {
        "stage1_status": "pass",
        "gate_pass": True,
        "gate_reason": "ok",
        "slice_order": "detection_order",
        "slices_uint8": slices_uint8,
        "centers_px": rot_centers.astype(np.float32),
        "bboxes_px": np.asarray(slice_bboxes_xyxy, dtype=np.int32),
        "det_bboxes_px": rot_bboxes_det.astype(np.float32),
        "blank_index": int(blank_index),
        "pitch_init": float(pitch_init),
        "pitch_final": float(pitch_final),
        "pitch_px": float(pitch_final),
        "rotation_deg": float(rot_deg_final),
        "rotation_deg_initial": float(rot_deg_initial),
        "rotation_deg_final": float(rot_deg_final),
        "rotation_matrix": M.astype(np.float32),
        "blank_above_center": bool(blank_above_center),
        "blank_y_rank_after_rotation": int(blank_y_rank_after_rotation),
        "chip_center_px": robust_center.astype(np.float32),
        "kmeans_labels": labels.astype(np.int32),
        "kmeans_counts": counts,
        "kmeans_cluster_angles": [float(x) for x in split.get("cluster_angles", [])],
        "kmeans_compactness": float(split.get("compactness", float("nan"))),
        "kmeans_reassign_applied": bool(kmeans_reassign_applied),
        "kmeans_reassign_debug": reassign_debug,
        "structure_debug": structure_debug,
        "n_det_raw": int(n_det_raw),
        "n_det_after_dedup": 12,
        "detections": [
            {
                "raw_index": int(d.raw_index),
                "center": [float(d.center[0]), float(d.center[1])],
                "bbox_xyxy": [float(d.bbox_xyxy[0]), float(d.bbox_xyxy[1]), float(d.bbox_xyxy[2]), float(d.bbox_xyxy[3])],
                "class_id": int(d.class_id),
                "confidence": float(d.confidence),
            }
            for d in ordered
        ],
        "pitch_estimation_method": "nn_trim_low20_median",
        "pitch_init_debug": pitch_init_dbg,
        "pitch_final_debug": pitch_final_dbg,
        "dedup_debug": dedup_dbg,
        "crop_margin_scale": float(margin_scale),
        "crop_side_min_ratio": float(side_min_ratio),
        "crop_side_max_ratio": float(side_max_ratio),
        "crop_side_min_px": float(side_min_px),
        "crop_side_max_px": float(side_max_px),
        "crop_side_bbox_px": [float(x) for x in crop_side_bbox_px],
        "crop_side_final_px": [float(x) for x in crop_side_final_px],
        "crop_clipped_by_max": [bool(x) for x in crop_clipped_by_max],
        "crop_clipped_by_max_count": int(np.sum(clip_arr)),
        "crop_bbox_coverage": [float(x) for x in crop_bbox_coverage],
        "crop_bbox_coverage_min": float(np.min(cov_arr)) if cov_arr.size else float("nan"),
        "crop_bbox_coverage_mean": float(np.mean(cov_arr)) if cov_arr.size else float("nan"),
        "rotated_image": rot_img,
    }


def _default_dirty_globs() -> List[str]:
    return [
        "dirty_*",
        "noisy_*",
    ]


def _collect_dirty_paths(
    chip_dir: Path,
    dirty_globs: Optional[Sequence[str]] = None,
    allow_any_nongt: bool = False,
) -> List[Path]:
    patterns = [str(x).strip() for x in (dirty_globs or _default_dirty_globs()) if str(x).strip()]
    paths: List[Path] = []
    seen: set[Path] = set()

    for pat in patterns:
        for p in sorted(chip_dir.glob(pat)):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            if p in seen:
                continue
            seen.add(p)
            paths.append(p)

    if paths or (not bool(allow_any_nongt)):
        return paths

    # Compatibility fallback only when explicitly enabled.
    for p in sorted(chip_dir.glob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        stem = p.stem.lower()
        if stem.startswith("gt"):
            continue
        if p in seen:
            continue
        seen.add(p)
        paths.append(p)
    return paths


def _save_stage1_debug_bundle(
    out_dir: Path,
    prefix: str,
    stage1: Dict[str, Any],
    is_gt: bool,
    save_overlay: bool,
    save_slices_grid: bool,
) -> None:
    if not bool(stage1.get("gate_pass", False)):
        if save_overlay:
            img = stage1.get("rotated_image")
            if not isinstance(img, np.ndarray):
                img = np.zeros((480, 800, 3), dtype=np.uint8)
            vis = _draw_fail_overlay(
                base_image=img,
                title=("GT" if is_gt else "DIRTY") + " stage1-lite failed",
                reason=str(stage1.get("gate_reason", "unknown")),
            )
            cv2.imwrite(str(out_dir / f"debug_fail_{prefix}.png"), vis)
        return

    if save_overlay:
        vis = _draw_overlay(
            image=stage1["rotated_image"],
            centers=np.asarray(stage1["centers_px"], dtype=np.float32),
            bboxes=np.asarray(stage1["bboxes_px"], dtype=np.float32),
            blank_index=int(stage1["blank_index"]),
            labels_4arm=np.asarray(stage1.get("kmeans_labels", []), dtype=np.int32),
            title=("GT" if is_gt else "DIRTY") + " rotated overlay",
            pitch_px=float(stage1.get("pitch_final", float("nan"))),
            rotation_deg_final=float(stage1.get("rotation_deg_final", stage1.get("rotation_deg", float("nan")))),
            blank_above_center=bool(stage1.get("blank_above_center", False)),
            blank_y_rank=_safe_int(stage1.get("blank_y_rank_after_rotation"), -1),
            reassign_info=stage1.get("kmeans_reassign_debug"),
        )
        overlay_name = "debug_gt_overlay.png" if is_gt else f"debug_dirty_overlay_{prefix}.png"
        cv2.imwrite(str(out_dir / overlay_name), vis)

    if save_slices_grid:
        grid = _build_slice_grid(
            slices=np.asarray(stage1["slices_uint8"], dtype=np.uint8),
            title=("GT" if is_gt else f"DIRTY({prefix})") + " 12 slices",
            highlight_indices=[int(stage1["blank_index"])],
            pitch_px=float(stage1.get("pitch_final", float("nan"))),
            crop_side_min_px=float(stage1.get("crop_side_min_px", float("nan"))),
            crop_side_max_px=float(stage1.get("crop_side_max_px", float("nan"))),
            crop_side_bbox_px=stage1.get("crop_side_bbox_px"),
            crop_side_final_px=stage1.get("crop_side_final_px"),
            crop_clipped_by_max=stage1.get("crop_clipped_by_max"),
            crop_bbox_coverage=stage1.get("crop_bbox_coverage"),
        )
        grid_name = "debug_slices_grid_gt.png" if is_gt else f"debug_slices_grid_dirty_{prefix}.png"
        cv2.imwrite(str(out_dir / grid_name), grid)


def _save_pairing_debug(
    out_dir: Path,
    sample_name: str,
    gt_stage1: Dict[str, Any],
    dirty_stage1: Dict[str, Any],
    match: Dict[str, Any],
) -> None:
    pair_img = _draw_pairing(
        dirty_img=np.asarray(dirty_stage1["rotated_image"], dtype=np.uint8),
        dirty_centers=np.asarray(dirty_stage1["centers_px"], dtype=np.float32),
        gt_img=np.asarray(gt_stage1["rotated_image"], dtype=np.uint8),
        gt_centers=np.asarray(gt_stage1["centers_px"], dtype=np.float32),
        mapping_dirty_to_gt=[int(x) for x in match["mapping_dirty_to_gt"]],
        errors_norm=[float(x) for x in match["errors_norm"]],
        thr_norm=float(match.get("matching_thr_norm_used", float("nan"))),
        title=f"Pairing: {sample_name}",
        dirty_blank_idx=_safe_int(dirty_stage1.get("blank_index"), -1),
        gt_blank_idx=_safe_int(gt_stage1.get("blank_index"), -1),
        blank_anchor_error_norm=float(match.get("blank_anchor_error_norm", float("nan"))),
    )
    cv2.imwrite(str(out_dir / f"debug_pairing_{sample_name}.png"), pair_img)

    pair_grid = _build_pair_compare_grid(
        dirty_slices=np.asarray(dirty_stage1["slices_uint8"], dtype=np.uint8),
        gt_slices=np.asarray(gt_stage1["slices_uint8"], dtype=np.uint8),
        mapping_dirty_to_gt=[int(x) for x in match["mapping_dirty_to_gt"]],
    )
    cv2.imwrite(str(out_dir / f"debug_pair_grid_{sample_name}.png"), pair_grid)

    rows: List[Dict[str, Any]] = []
    db = _safe_int(dirty_stage1.get("blank_index"), -1)
    gb = _safe_int(gt_stage1.get("blank_index"), -1)
    for i in range(12):
        gi = int(match["mapping_dirty_to_gt"][i])
        err = float(match["errors_norm"][i])
        rows.append(
            {
                "dirty_index": int(i),
                "gt_index": int(gi),
                "norm_error": float(err),
                "is_blank_anchor": int(i == db and gi == gb),
            }
        )
    _write_csv(out_dir / f"debug_pairing_{sample_name}.csv", rows)


def _default_debug_root(output_npz_path: Path) -> Path:
    return output_npz_path.resolve().parent / "stage1_lite_debug"


def _ensure_ref_mode_stack(config: Any) -> None:
    ref_mode = str(getattr(config.stage2, "reference_mode", "stack")).lower()
    if ref_mode != "stack":
        raise ValueError(
            f"Unsupported stage2.reference_mode='{ref_mode}'. Only 'stack' is supported."
        )


def process_chip_directory(
    chip_dir: Path,
    detector: ChamberDetector,
    config: Any,
    *,
    save_debug: bool = True,
    debug_root: Optional[Path] = None,
    augment: bool = False,
    aug_multiplier: int = 0,
    detection_order_policy: str = "confidence_desc",
    dedup_merge_ratio: float = 0.35,
    pitch_trim_low_ratio: float = 0.20,
    kmeans_random_state: int = 42,
    kmeans_n_init: int = 20,
    matching_thr_norm: float = 1.1,
    crop_margin_scale: float = 1.0,
    crop_side_min_ratio: float = 0.55,
    crop_side_max_ratio: float = 1.35,
    crop_min_coverage: float = 0.90,
    enforce_blank_anchor: bool = True,
    strict_reference_confident_only: bool = True,
    dirty_globs: Optional[Sequence[str]] = None,
    allow_any_nongt: bool = False,
    strict_dirty_equals_gt: bool = True,
    debug_fail_limit_per_chip: int = 6,
    return_details: bool = False,
) -> Any:
    """
    Process one chip dir and emit training samples.

    Backward-compatible default return: List[Dict[str, Any]] training samples.
    If return_details=True, returns dict with samples + stats + rows.
    """
    _ensure_ref_mode_stack(config)

    # Locate GT
    gt_candidates = list(chip_dir.glob("gt.*")) + list(chip_dir.glob("GT.*"))
    if not gt_candidates:
        payload = {
            "chip_id": chip_dir.name,
            "samples": [],
            "rows": [],
            "chip_stats": {
                "chip_id": chip_dir.name,
                "n_dirty": 0,
                "n_pass": 0,
                "n_skip": 0,
                "reason_counter": {"missing_gt": 1},
            },
        }
        return payload if return_details else []

    gt_path = gt_candidates[0]
    gt_img = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
    if gt_img is None:
        payload = {
            "chip_id": chip_dir.name,
            "samples": [],
            "rows": [],
            "chip_stats": {
                "chip_id": chip_dir.name,
                "n_dirty": 0,
                "n_pass": 0,
                "n_skip": 0,
                "reason_counter": {"gt_unreadable": 1},
            },
        }
        return payload if return_details else []

    slice_h = int(config.stage1.geometry.slice_size[0])
    slice_w = int(config.stage1.geometry.slice_size[1])
    stage1_cfg = {
        "conf_threshold": float(config.stage1.yolo.confidence_threshold),
        "blank_class_id": int(getattr(config.stage2, "blank_class_id", config.stage1.yolo.class_id_blank)),
        "detection_order_policy": str(detection_order_policy),
        "dedup_merge_ratio": float(dedup_merge_ratio),
        "pitch_trim_low_ratio": float(pitch_trim_low_ratio),
        "kmeans_random_state": int(kmeans_random_state),
        "kmeans_n_init": int(kmeans_n_init),
        "slice_h": int(slice_h),
        "slice_w": int(slice_w),
        "crop_margin_scale": float(crop_margin_scale),
        "crop_side_min_ratio": float(crop_side_min_ratio),
        "crop_side_max_ratio": float(crop_side_max_ratio),
    }

    gt_stage1 = stage1_lite_extract(gt_img, detector, stage1_cfg)
    if gt_stage1 is None:
        gt_stage1 = {"stage1_status": "skip", "gate_pass": False, "gate_reason": "gt_stage1_none"}

    chip_debug_dir = None
    if save_debug and debug_root is not None:
        chip_debug_dir = Path(debug_root) / chip_dir.name
        chip_debug_dir.mkdir(parents=True, exist_ok=True)

    if chip_debug_dir is not None:
        _save_stage1_debug_bundle(
            out_dir=chip_debug_dir,
            prefix="gt",
            stage1=gt_stage1,
            is_gt=True,
            save_overlay=True,
            save_slices_grid=True,
        )

        # save compact GT stage1 metadata for audit
        gt_meta = {
            "chip_id": chip_dir.name,
            "image_path": str(gt_path),
            "stage1_status": str(gt_stage1.get("stage1_status", "skip")),
            "gate_pass": bool(gt_stage1.get("gate_pass", False)),
            "gate_reason": str(gt_stage1.get("gate_reason", "unknown")),
            "n_det_raw": _safe_int(gt_stage1.get("n_det_raw"), -1),
            "n_det_after_dedup": _safe_int(gt_stage1.get("n_det_after_dedup"), -1),
            "blank_index": _safe_int(gt_stage1.get("blank_index"), -1),
            "pitch_init": gt_stage1.get("pitch_init"),
            "pitch_final": gt_stage1.get("pitch_final"),
            "rotation_deg_initial": gt_stage1.get("rotation_deg_initial"),
            "rotation_deg_final": gt_stage1.get("rotation_deg_final"),
            "blank_above_center": gt_stage1.get("blank_above_center"),
            "blank_y_rank_after_rotation": gt_stage1.get("blank_y_rank_after_rotation"),
            "crop_clipped_by_max_count": gt_stage1.get("crop_clipped_by_max_count"),
            "crop_bbox_coverage_min": gt_stage1.get("crop_bbox_coverage_min"),
            "crop_bbox_coverage_mean": gt_stage1.get("crop_bbox_coverage_mean"),
            "kmeans_reassign_applied": bool(gt_stage1.get("kmeans_reassign_applied", False)),
        }
        _write_json(chip_debug_dir / "gt_stage1_lite.json", gt_meta)

    dirty_paths = _collect_dirty_paths(
        chip_dir=chip_dir,
        dirty_globs=dirty_globs,
        allow_any_nongt=bool(allow_any_nongt),
    )

    reason_counter: Counter[str] = Counter()
    ref_level_counter: Counter[str] = Counter()
    dirty_equals_gt_skip_count = 0

    all_samples: List[Dict[str, Any]] = []
    sample_rows: List[Dict[str, Any]] = []

    if not dirty_paths:
        reason_counter["missing_dirty"] += 1

    fail_saved = 0

    for dirty_path in dirty_paths:
        dirty_img = cv2.imread(str(dirty_path), cv2.IMREAD_COLOR)
        if dirty_img is None:
            reason_counter["dirty_unreadable"] += 1
            sample_rows.append(
                {
                    "chip_id": chip_dir.name,
                    "sample_id": dirty_path.stem,
                    "variant_id": 0,
                    "is_augmented": 0,
                    "aug_variant_id": 0,
                    "aug_parent_sample_id": dirty_path.stem,
                    "gate_pass": 0,
                    "gate_reason": "dirty_unreadable",
                    "n_det_raw": 0,
                    "n_det_after_dedup": 0,
                    "pitch_init": None,
                    "pitch_final": None,
                    "blank_index": -1,
                    "matching_error_norm_mean": None,
                    "matching_error_norm_p95": None,
                    "matching_error_norm_max": None,
                    "blank_anchor_error_norm": None,
                    "blank_to_blank_anchor_ok": 0,
                    "matching_fail_reason": "dirty_unreadable",
                    "reference_confidence_level": "unknown",
                    "reference_reason": "not_run",
                    "exported_samples_count": 0,
                    "rotation_deg_final": None,
                    "blank_above_center": 0,
                    "blank_y_rank_after_rotation": -1,
                    "crop_clipped_by_max_count": 0,
                    "crop_clipped_by_max_ratio": None,
                    "crop_bbox_coverage_min": None,
                    "crop_bbox_coverage_mean": None,
                    "dirty_equals_gt_count": 0,
                }
            )
            continue

        variants: List[Tuple[int, np.ndarray, str]] = [(0, dirty_img, dirty_path.stem)]
        if augment and int(aug_multiplier) > 0:
            for aug_idx in range(int(aug_multiplier)):
                v = apply_isp_degradation(dirty_img)
                variants.append((aug_idx + 1, v, f"{dirty_path.stem}__aug{aug_idx + 1:02d}"))

        for variant_id, variant_img, sample_name in variants:
            row: Dict[str, Any] = {
                "chip_id": chip_dir.name,
                "sample_id": dirty_path.stem,
                "variant_id": int(variant_id),
                "is_augmented": 1 if int(variant_id) > 0 else 0,
                "aug_variant_id": int(variant_id),
                "aug_parent_sample_id": dirty_path.stem,
                "sample_name": sample_name,
                "gate_pass": 0,
                "gate_reason": "unknown",
                "n_det_raw": 0,
                "n_det_after_dedup": 0,
                "pitch_init": None,
                "pitch_final": None,
                "blank_index": -1,
                "matching_error_norm_mean": None,
                "matching_error_norm_p95": None,
                "matching_error_norm_max": None,
                "blank_anchor_error_norm": None,
                "blank_to_blank_anchor_ok": 0,
                "matching_fail_reason": "not_run",
                "matching_solver": "",
                "reference_confidence_level": "unknown",
                "reference_reason": "not_run",
                "exported_samples_count": 0,
                "kmeans_reassign_applied": 0,
                "matching_thr_norm_used": float(matching_thr_norm),
                "rotation_deg_final": None,
                "blank_above_center": 0,
                "blank_y_rank_after_rotation": -1,
                "crop_clipped_by_max_count": 0,
                "crop_clipped_by_max_ratio": None,
                "crop_bbox_coverage_min": None,
                "crop_bbox_coverage_mean": None,
                "dirty_equals_gt_count": 0,
            }

            dirty_stage1 = stage1_lite_extract(variant_img, detector, stage1_cfg)
            if dirty_stage1 is None:
                dirty_stage1 = {"stage1_status": "skip", "gate_pass": False, "gate_reason": "dirty_stage1_none"}

            row["gate_pass"] = 1 if bool(dirty_stage1.get("gate_pass", False)) else 0
            row["gate_reason"] = str(dirty_stage1.get("gate_reason", "unknown"))
            row["n_det_raw"] = _safe_int(dirty_stage1.get("n_det_raw"), 0)
            row["n_det_after_dedup"] = _safe_int(dirty_stage1.get("n_det_after_dedup"), 0)
            row["pitch_init"] = dirty_stage1.get("pitch_init")
            row["pitch_final"] = dirty_stage1.get("pitch_final")
            row["blank_index"] = _safe_int(dirty_stage1.get("blank_index"), -1)
            row["kmeans_reassign_applied"] = 1 if bool(dirty_stage1.get("kmeans_reassign_applied", False)) else 0
            row["rotation_deg_final"] = dirty_stage1.get("rotation_deg_final", dirty_stage1.get("rotation_deg"))
            row["blank_above_center"] = 1 if bool(dirty_stage1.get("blank_above_center", False)) else 0
            row["blank_y_rank_after_rotation"] = _safe_int(dirty_stage1.get("blank_y_rank_after_rotation"), -1)
            crop_clip_count = _safe_int(dirty_stage1.get("crop_clipped_by_max_count"), 0)
            row["crop_clipped_by_max_count"] = int(crop_clip_count)
            row["crop_clipped_by_max_ratio"] = float(crop_clip_count / 12.0)
            row["crop_bbox_coverage_min"] = dirty_stage1.get("crop_bbox_coverage_min")
            row["crop_bbox_coverage_mean"] = dirty_stage1.get("crop_bbox_coverage_mean")

            if chip_debug_dir is not None and int(variant_id) == 0:
                _save_stage1_debug_bundle(
                    out_dir=chip_debug_dir,
                    prefix=sample_name,
                    stage1=dirty_stage1,
                    is_gt=False,
                    save_overlay=True,
                    save_slices_grid=True,
                )

                dirty_meta = {
                    "chip_id": chip_dir.name,
                    "sample_name": sample_name,
                    "image_path": str(dirty_path),
                    "stage1_status": str(dirty_stage1.get("stage1_status", "skip")),
                    "gate_pass": bool(dirty_stage1.get("gate_pass", False)),
                    "gate_reason": str(dirty_stage1.get("gate_reason", "unknown")),
                    "n_det_raw": _safe_int(dirty_stage1.get("n_det_raw"), -1),
                    "n_det_after_dedup": _safe_int(dirty_stage1.get("n_det_after_dedup"), -1),
                    "blank_index": _safe_int(dirty_stage1.get("blank_index"), -1),
                    "pitch_init": dirty_stage1.get("pitch_init"),
                    "pitch_final": dirty_stage1.get("pitch_final"),
                    "rotation_deg_initial": dirty_stage1.get("rotation_deg_initial"),
                    "rotation_deg_final": dirty_stage1.get("rotation_deg_final"),
                    "blank_above_center": dirty_stage1.get("blank_above_center"),
                    "blank_y_rank_after_rotation": dirty_stage1.get("blank_y_rank_after_rotation"),
                    "crop_clipped_by_max_count": dirty_stage1.get("crop_clipped_by_max_count"),
                    "crop_bbox_coverage_min": dirty_stage1.get("crop_bbox_coverage_min"),
                    "crop_bbox_coverage_mean": dirty_stage1.get("crop_bbox_coverage_mean"),
                    "kmeans_reassign_applied": bool(dirty_stage1.get("kmeans_reassign_applied", False)),
                }
                _write_json(chip_debug_dir / f"{sample_name}_stage1_lite.json", dirty_meta)

            # GT must pass as well.
            if not bool(gt_stage1.get("gate_pass", False)):
                reason = f"gt_stage1_fail:{gt_stage1.get('gate_reason', 'unknown')}"
                reason_counter[reason] += 1
                row["matching_fail_reason"] = reason
                sample_rows.append(row)
                continue

            if not bool(dirty_stage1.get("gate_pass", False)):
                reason = f"dirty_stage1_fail:{dirty_stage1.get('gate_reason', 'unknown')}"
                reason_counter[reason] += 1
                row["matching_fail_reason"] = reason
                sample_rows.append(row)

                if chip_debug_dir is not None and int(variant_id) == 0 and fail_saved < int(debug_fail_limit_per_chip):
                    vis = _draw_fail_overlay(
                        base_image=np.asarray(variant_img, dtype=np.uint8),
                        title=f"{sample_name}",
                        reason=reason,
                    )
                    cv2.imwrite(str(chip_debug_dir / f"debug_fail_{sample_name}.png"), vis)
                    fail_saved += 1
                continue

            coverage_vals = dirty_stage1.get("crop_bbox_coverage", [])
            cov_arr = np.asarray(coverage_vals, dtype=np.float32) if isinstance(coverage_vals, list) else np.asarray([], dtype=np.float32)
            if cov_arr.size < 12 or float(np.min(cov_arr)) < float(crop_min_coverage):
                reason = "crop_bbox_coverage_lt90"
                reason_counter[reason] += 1
                row["matching_fail_reason"] = reason
                sample_rows.append(row)
                if chip_debug_dir is not None and int(variant_id) == 0 and fail_saved < int(debug_fail_limit_per_chip):
                    vis = _draw_fail_overlay(
                        base_image=np.asarray(dirty_stage1.get("rotated_image", variant_img), dtype=np.uint8),
                        title=f"{sample_name}",
                        reason=f"{reason}: min_cov={float(np.min(cov_arr)) if cov_arr.size else float('nan'):.3f}",
                    )
                    cv2.imwrite(str(chip_debug_dir / f"debug_fail_{sample_name}.png"), vis)
                    fail_saved += 1
                continue

            # Normalized matching in rotated coordinate spaces.
            match = _match_dirty_to_gt_normalized(
                dirty_centers=np.asarray(dirty_stage1["centers_px"], dtype=np.float32),
                dirty_center_ref=np.asarray(dirty_stage1["chip_center_px"], dtype=np.float32),
                dirty_pitch=float(dirty_stage1["pitch_final"]),
                gt_centers=np.asarray(gt_stage1["centers_px"], dtype=np.float32),
                gt_center_ref=np.asarray(gt_stage1["chip_center_px"], dtype=np.float32),
                gt_pitch=float(gt_stage1["pitch_final"]),
                thr_norm=float(matching_thr_norm),
                dirty_blank_idx=int(dirty_stage1["blank_index"]),
                gt_blank_idx=int(gt_stage1["blank_index"]),
                enforce_blank_anchor=bool(enforce_blank_anchor),
            )

            row["matching_error_norm_mean"] = match.get("matching_error_norm_mean")
            row["matching_error_norm_p95"] = match.get("matching_error_norm_p95")
            row["matching_error_norm_max"] = match.get("matching_error_norm_max")
            row["blank_anchor_error_norm"] = match.get("blank_anchor_error_norm")
            row["blank_to_blank_anchor_ok"] = 1 if bool(match.get("blank_to_blank_anchor_ok", False)) else 0
            row["matching_fail_reason"] = str(match.get("reason", "unknown"))
            row["matching_solver"] = str(match.get("matching_solver", ""))

            if not bool(match.get("ok", False)):
                reason = f"matching_fail:{match.get('reason', 'unknown')}"
                reason_counter[reason] += 1
                sample_rows.append(row)

                if chip_debug_dir is not None and int(variant_id) == 0 and fail_saved < int(debug_fail_limit_per_chip):
                    _save_pairing_debug(
                        out_dir=chip_debug_dir,
                        sample_name=f"{sample_name}__fail",
                        gt_stage1=gt_stage1,
                        dirty_stage1=dirty_stage1,
                        match=match,
                    )
                    fail_saved += 1
                continue

            # Reference selection on dirty (rotated coordinates).
            selection = select_reference_indices_geometry(
                centers=np.asarray(dirty_stage1["centers_px"], dtype=np.float32),
                blank_index=int(dirty_stage1["blank_index"]),
                pitch_px=float(dirty_stage1["pitch_final"]),
                perp_thr_ratio=float(getattr(config.stage2, "ref_perp_thr_ratio", 0.35)),
            )

            if str(selection.get("reason", "")) != "ok":
                reason = f"ref_geometry:{selection.get('reason', 'unknown')}"
                reason_counter[reason] += 1
                row["reference_confidence_level"] = "fallback"
                row["reference_reason"] = str(selection.get("reason", "unknown"))
                sample_rows.append(row)
                continue

            dirty_slices = np.asarray(dirty_stage1["slices_uint8"], dtype=np.uint8)
            selection = apply_reference_sanity_check(
                chamber_slices=dirty_slices,
                selection=selection,
                ring_inner_ratio=float(getattr(config.stage2, "ref_ring_inner_ratio", 0.25)),
                ring_outer_ratio=float(getattr(config.stage2, "ref_ring_outer_ratio", 0.48)),
                intensity_margin=float(getattr(config.stage2, "ref_intensity_margin", 0.0)),
                weak_delta_tol=float(getattr(config.stage2, "ref_weak_delta_tol", 0.03)),
                fallback_on_fail=False,
            )

            level = str(selection.get("reference_confidence_level", "fallback"))
            reason_ref = str(selection.get("reason", "unknown"))
            row["reference_confidence_level"] = level
            row["reference_reason"] = reason_ref
            ref_level_counter[level] += 1

            if strict_reference_confident_only and level != "confident":
                reason_counter[f"ref_not_confident:{level}"] += 1
                sample_rows.append(row)
                continue

            ref_stack = build_ref_stack_9ch(
                chamber_slices=dirty_slices,
                reference_indices=selection["reference_indices"],
            )

            gt_slices = np.asarray(gt_stage1["slices_uint8"], dtype=np.uint8)
            mapping = [int(x) for x in match["mapping_dirty_to_gt"]]

            ref_set = set(int(x) for x in selection["reference_indices"])
            exported = 0

            for i in range(12):
                if i in ref_set:
                    continue
                gi = int(mapping[i])
                if not (0 <= gi < 12):
                    continue

                signal = dirty_slices[i].astype(np.float32) / 255.0
                target = gt_slices[gi].astype(np.float32) / 255.0

                # Hard leakage guard: dirty slice equals GT slice.
                max_abs_signal_target = float(np.max(np.abs(signal - target)))
                if max_abs_signal_target < 1e-6:
                    row["dirty_equals_gt_count"] = int(_safe_int(row.get("dirty_equals_gt_count"), 0) + 1)
                    dirty_equals_gt_skip_count += 1
                    reason_counter["dirty_equals_gt"] += 1
                    if bool(strict_dirty_equals_gt):
                        raise RuntimeError(
                            f"[{chip_dir.name}] dirty_equals_gt detected: sample={sample_name} "
                            f"dirty_path={dirty_path} dirty_index={i} gt_index={gi} "
                            f"max_abs={max_abs_signal_target:.3e}"
                        )
                    continue

                all_samples.append(
                    {
                        "signal": signal,
                        "reference": ref_stack.astype(np.float32),
                        "target": target,
                        "chip_id": chip_dir.name,
                        "sample_name": sample_name,
                        "dirty_path": str(dirty_path),
                        "dirty_index": int(i),
                        "gt_index": int(gi),
                        "is_augmented": bool(int(variant_id) > 0),
                        "aug_variant_id": int(variant_id),
                        "aug_parent_sample_id": dirty_path.stem,
                        "blank_index": int(selection["blank_index"]),
                        "reference_indices": [int(x) for x in selection["reference_indices"]],
                        "reference_confidence_level": level,
                        "reference_reason": reason_ref,
                        "gate_pass": True,
                        "gate_reason": "ok",
                        "chip_center_px": [float(x) for x in selection.get("chip_center_px", dirty_stage1["chip_center_px"])],
                        "perp_thr_used": float(selection.get("perp_thr_px", float("nan"))),
                        "pitch_init": float(dirty_stage1.get("pitch_init", float("nan"))),
                        "pitch_final": float(dirty_stage1.get("pitch_final", float("nan"))),
                        "kmeans_reassign_applied": bool(dirty_stage1.get("kmeans_reassign_applied", False)),
                        "matching_error_norm": float(match["errors_norm"][i]),
                        "blank_anchor_error_norm": float(match.get("blank_anchor_error_norm", float("nan"))),
                        "blank_to_blank_anchor_ok": bool(match.get("blank_to_blank_anchor_ok", False)),
                        "matching_error_norm_mean": float(match.get("matching_error_norm_mean", float("nan"))),
                        "matching_error_norm_p95": float(match.get("matching_error_norm_p95", float("nan"))),
                        "matching_error_norm_max": float(match.get("matching_error_norm_max", float("nan"))),
                        "matching_thr_norm_used": float(match.get("matching_thr_norm_used", matching_thr_norm)),
                        "rotation_deg_final": float(dirty_stage1.get("rotation_deg_final", dirty_stage1.get("rotation_deg", float("nan")))),
                        "blank_above_center": bool(dirty_stage1.get("blank_above_center", False)),
                        "blank_y_rank_after_rotation": int(_safe_int(dirty_stage1.get("blank_y_rank_after_rotation"), -1)),
                        "crop_clipped_by_max_count": int(_safe_int(dirty_stage1.get("crop_clipped_by_max_count"), 0)),
                        "crop_clipped_by_max_ratio": float(_safe_int(dirty_stage1.get("crop_clipped_by_max_count"), 0) / 12.0),
                        "crop_bbox_coverage_min": float(dirty_stage1.get("crop_bbox_coverage_min", float("nan"))),
                        "crop_bbox_coverage_mean": float(dirty_stage1.get("crop_bbox_coverage_mean", float("nan"))),
                        "mapping_dirty_to_gt": mapping,
                    }
                )
                exported += 1

            row["exported_samples_count"] = int(exported)
            if int(exported) <= 0 and int(_safe_int(row.get("dirty_equals_gt_count"), 0)) > 0:
                row["matching_fail_reason"] = "dirty_equals_gt"
            else:
                row["matching_fail_reason"] = "ok"
                reason_counter["pass"] += 1
            sample_rows.append(row)

            if chip_debug_dir is not None and int(variant_id) == 0:
                _save_pairing_debug(
                    out_dir=chip_debug_dir,
                    sample_name=sample_name,
                    gt_stage1=gt_stage1,
                    dirty_stage1=dirty_stage1,
                    match=match,
                )

    chip_stats = {
        "chip_id": chip_dir.name,
        "n_dirty": int(len(dirty_paths)),
        "n_pass": int(sum(1 for r in sample_rows if str(r.get("matching_fail_reason", "")) == "ok")),
        "n_skip": int(sum(1 for r in sample_rows if str(r.get("matching_fail_reason", "")) != "ok")),
        "dirty_equals_gt_skip_count": int(dirty_equals_gt_skip_count),
        "dirty_source_enum_mode": ("allow-any-nongt" if bool(allow_any_nongt) else "strict_glob"),
        "dirty_globs": [str(x) for x in (dirty_globs or _default_dirty_globs())],
        "strict_dirty_equals_gt": bool(strict_dirty_equals_gt),
        "reason_counter": dict(reason_counter),
        "reference_confidence_counter": dict(ref_level_counter),
    }

    if return_details:
        return {
            "chip_id": chip_dir.name,
            "samples": all_samples,
            "rows": sample_rows,
            "chip_stats": chip_stats,
        }
    return all_samples


def prepare_training_data(
    dataset_dir: Path,
    output_path: Path,
    config_path: Optional[Path] = None,
    save_debug: bool = True,
    debug_root: Optional[Path] = None,
    augment: bool = False,
    aug_multiplier: int = 0,
    detection_order_policy: str = "confidence_desc",
    dedup_merge_ratio: float = 0.35,
    pitch_trim_low_ratio: float = 0.20,
    kmeans_random_state: int = 42,
    kmeans_n_init: int = 20,
    matching_thr_norm: float = 1.1,
    crop_margin_scale: float = 1.0,
    crop_side_min_ratio: float = 0.55,
    crop_side_max_ratio: float = 1.35,
    crop_min_coverage: float = 0.90,
    enforce_blank_anchor: bool = True,
    strict_reference_confident_only: bool = True,
    dirty_globs: Optional[Sequence[str]] = None,
    allow_any_nongt: bool = False,
    strict_dirty_equals_gt: bool = True,
    debug_fail_limit_per_chip: int = 6,
) -> None:
    setup_logger(level="INFO")

    if config_path and config_path.exists():
        from microfluidics_chip.core.config import load_config_from_yaml

        config = load_config_from_yaml(config_path)
    else:
        config = get_default_config()

    if str(config.stage1.yolo.device).lower() == "cuda" and not _cuda_available():
        logger.warning("CUDA unavailable, fallback to CPU for YOLO in prepare_training_data.py")
        config.stage1.yolo.device = "cpu"

    # Force Stage2 ref mode contract in this pipeline.
    _ensure_ref_mode_stack(config)

    logger.info("Initializing YOLO detector...")
    detector = ChamberDetector(config.stage1.yolo)
    logger.info("✓ Detector initialized")

    if augment:
        logger.info(f"Offline augmentation ENABLED (multiplier={aug_multiplier}x)")
    else:
        logger.info("Offline augmentation DISABLED")

    chip_dirs = [d for d in sorted(dataset_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    logger.info(f"Found {len(chip_dirs)} chip directories")

    out_debug_root = Path(debug_root) if debug_root is not None else _default_debug_root(output_path)
    if save_debug:
        out_debug_root.mkdir(parents=True, exist_ok=True)

    all_samples: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []

    global_reason_counter: Counter[str] = Counter()
    gate_reason_counter: Counter[str] = Counter()
    matching_reason_counter: Counter[str] = Counter()
    ref_level_counter: Counter[str] = Counter()

    n_dirty_total = 0
    n_dirty_pass = 0
    dirty_equals_gt_skip_count = 0

    for chip_dir in tqdm(chip_dirs, desc="Processing chips"):
        result = process_chip_directory(
            chip_dir=chip_dir,
            detector=detector,
            config=config,
            save_debug=save_debug,
            debug_root=out_debug_root,
            augment=augment,
            aug_multiplier=int(aug_multiplier),
            detection_order_policy=str(detection_order_policy),
            dedup_merge_ratio=float(dedup_merge_ratio),
            pitch_trim_low_ratio=float(pitch_trim_low_ratio),
            kmeans_random_state=int(kmeans_random_state),
            kmeans_n_init=int(kmeans_n_init),
            matching_thr_norm=float(matching_thr_norm),
            crop_margin_scale=float(crop_margin_scale),
            crop_side_min_ratio=float(crop_side_min_ratio),
            crop_side_max_ratio=float(crop_side_max_ratio),
            crop_min_coverage=float(crop_min_coverage),
            enforce_blank_anchor=bool(enforce_blank_anchor),
            strict_reference_confident_only=bool(strict_reference_confident_only),
            dirty_globs=dirty_globs,
            allow_any_nongt=bool(allow_any_nongt),
            strict_dirty_equals_gt=bool(strict_dirty_equals_gt),
            debug_fail_limit_per_chip=int(debug_fail_limit_per_chip),
            return_details=True,
        )

        samples = result["samples"]
        rows = result["rows"]
        all_samples.extend(samples)
        all_rows.extend(rows)
        dirty_equals_gt_skip_count += int(result.get("chip_stats", {}).get("dirty_equals_gt_skip_count", 0))

        for row in rows:
            n_dirty_total += 1
            gate_reason = str(row.get("gate_reason", "unknown"))
            gate_reason_counter[gate_reason] += 1

            m_reason = str(row.get("matching_fail_reason", "unknown"))
            matching_reason_counter[m_reason] += 1
            if m_reason == "ok":
                n_dirty_pass += 1

            ref_level = str(row.get("reference_confidence_level", "unknown"))
            ref_level_counter[ref_level] += 1

            if m_reason == "ok":
                global_reason_counter["pass"] += 1
            else:
                global_reason_counter[m_reason] += 1

    csv_path = output_path.parent / "dataset_summary_rows.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(csv_path, all_rows)

    row_blank_above = [int(_safe_int(r.get("blank_above_center"), 0)) for r in all_rows if int(_safe_int(r.get("gate_pass"), 0)) == 1]
    blank_above_center_pass_ratio = float(np.mean(np.asarray(row_blank_above, dtype=np.float32))) if row_blank_above else 0.0

    row_anchor_ok = [
        int(_safe_int(r.get("blank_to_blank_anchor_ok"), 0))
        for r in all_rows
        if str(r.get("matching_fail_reason", "")) == "ok"
    ]
    blank_to_blank_anchor_pass_ratio = float(np.mean(np.asarray(row_anchor_ok, dtype=np.float32))) if row_anchor_ok else 0.0

    crop_clip_count_rows = [
        int(_safe_int(r.get("crop_clipped_by_max_count"), 0))
        for r in all_rows
        if int(_safe_int(r.get("n_det_after_dedup"), 0)) == 12 and int(_safe_int(r.get("gate_pass"), 0)) == 1
    ]
    crop_clipped_by_max_slices = int(np.sum(np.asarray(crop_clip_count_rows, dtype=np.int64))) if crop_clip_count_rows else 0
    crop_total_slices = int(12 * len(crop_clip_count_rows))
    crop_clipped_by_max_ratio = float(crop_clipped_by_max_slices / max(1, crop_total_slices))
    crop_bbox_coverage_lt90_skip_count = int(
        sum(1 for r in all_rows if str(r.get("matching_fail_reason", "")) == "crop_bbox_coverage_lt90")
    )

    row_pitch = np.asarray(
        [
            _safe_float(r.get("pitch_final"), float("nan"))
            for r in all_rows
            if np.isfinite(_safe_float(r.get("pitch_final"), float("nan")))
        ],
        dtype=np.float32,
    )

    def _row_is_augmented(row: Dict[str, Any]) -> bool:
        if "is_augmented" in row:
            return bool(_safe_int(row.get("is_augmented"), 0) == 1)
        return bool(_safe_int(row.get("variant_id"), 0) > 0)

    n_dirty_total_raw = int(sum(1 for r in all_rows if not _row_is_augmented(r)))
    n_dirty_total_aug = int(sum(1 for r in all_rows if _row_is_augmented(r)))
    n_dirty_pass_raw = int(
        sum(
            1
            for r in all_rows
            if (not _row_is_augmented(r)) and str(r.get("matching_fail_reason", "")) == "ok"
        )
    )
    n_dirty_pass_aug = int(
        sum(
            1
            for r in all_rows
            if _row_is_augmented(r) and str(r.get("matching_fail_reason", "")) == "ok"
        )
    )

    exported_chamber_samples_raw = int(
        sum(_safe_int(r.get("exported_samples_count"), 0) for r in all_rows if not _row_is_augmented(r))
    )
    exported_chamber_samples_aug = int(
        sum(_safe_int(r.get("exported_samples_count"), 0) for r in all_rows if _row_is_augmented(r))
    )

    skip_reason_counts_raw = Counter(
        str(r.get("matching_fail_reason", "unknown"))
        for r in all_rows
        if (not _row_is_augmented(r)) and str(r.get("matching_fail_reason", "")) != "ok"
    )
    skip_reason_counts_aug = Counter(
        str(r.get("matching_fail_reason", "unknown"))
        for r in all_rows
        if _row_is_augmented(r) and str(r.get("matching_fail_reason", "")) != "ok"
    )

    if len(all_samples) == 0:
        if n_dirty_total > 0:
            pass_ratio = float(n_dirty_pass / n_dirty_total)
        else:
            pass_ratio = 0.0
        summary_zero = {
            "dataset_dir": str(dataset_dir.resolve()),
            "output_npz": str(output_path.resolve()),
            "debug_root": str(out_debug_root.resolve()) if save_debug else None,
            "offline_augment_enabled": bool(augment),
            "offline_augment_multiplier": int(max(0, int(aug_multiplier))),
            "n_chips_total": int(len(chip_dirs)),
            "n_dirty_total": int(n_dirty_total),
            "n_dirty_pass": int(n_dirty_pass),
            "n_dirty_skip": int(max(0, n_dirty_total - n_dirty_pass)),
            "n_dirty_total_raw": int(n_dirty_total_raw),
            "n_dirty_pass_raw": int(n_dirty_pass_raw),
            "n_dirty_total_aug": int(n_dirty_total_aug),
            "n_dirty_pass_aug": int(n_dirty_pass_aug),
            "dirty_pass_rate": float(pass_ratio),
            "n_exported_chamber_samples": 0,
            "exported_chamber_samples_raw": int(exported_chamber_samples_raw),
            "exported_chamber_samples_aug": int(exported_chamber_samples_aug),
            "shape_target_in": [0],
            "shape_ref_in": [0],
            "shape_labels": [0],
            "reference_confidence_counts": dict(ref_level_counter),
            "gate_reason_topk": gate_reason_counter.most_common(10),
            "matching_fail_reason_topk": matching_reason_counter.most_common(10),
            "skip_reason_topk": global_reason_counter.most_common(10),
            "matching_error_norm_stats": {
                "mean": float("nan"),
                "p95": float("nan"),
                "max": float("nan"),
            },
            "blank_above_center_pass_ratio": float(blank_above_center_pass_ratio),
            "blank_to_blank_anchor_pass_ratio": float(blank_to_blank_anchor_pass_ratio),
            "crop_clipped_by_max_slices": int(crop_clipped_by_max_slices),
            "crop_total_slices": int(crop_total_slices),
            "crop_clipped_by_max_ratio": float(crop_clipped_by_max_ratio),
            "crop_bbox_coverage_lt90_skip_count": int(crop_bbox_coverage_lt90_skip_count),
            "dirty_equals_gt_skip_count": int(dirty_equals_gt_skip_count),
            "dirty_equals_gt_hard_fail": bool(strict_dirty_equals_gt),
            "dirty_source_enum_mode": ("allow-any-nongt" if bool(allow_any_nongt) else "strict_glob"),
            "dirty_globs": [str(x) for x in (dirty_globs or _default_dirty_globs())],
            "skip_reason_counts_raw": dict(skip_reason_counts_raw),
            "skip_reason_counts_aug": dict(skip_reason_counts_aug),
            "pitch_final_stats": {
                "p50": float(np.nanpercentile(row_pitch, 50)) if row_pitch.size else float("nan"),
                "p95": float(np.nanpercentile(row_pitch, 95)) if row_pitch.size else float("nan"),
            },
            "defaults": {
                "matching_thr_norm": float(matching_thr_norm),
                "kmeans_random_state": int(kmeans_random_state),
                "kmeans_n_init": int(kmeans_n_init),
                "pitch_trim_low_ratio": float(pitch_trim_low_ratio),
                "dedup_merge_ratio": float(dedup_merge_ratio),
                "crop_margin_scale": float(crop_margin_scale),
                "crop_side_min_ratio": float(crop_side_min_ratio),
                "crop_side_max_ratio": float(crop_side_max_ratio),
                "crop_min_coverage": float(crop_min_coverage),
                "enforce_blank_anchor": bool(enforce_blank_anchor),
            },
            "files": {
                "dataset_summary_json": str((output_path.parent / "dataset_summary.json").resolve()),
                "dataset_summary_rows_csv": str(csv_path.resolve()),
            },
        }
        _write_json(output_path.parent / "dataset_summary.json", summary_zero)
        raise RuntimeError(
            "No training samples generated. "
            f"top_reasons={global_reason_counter.most_common(10)}. "
            f"See {output_path.parent / 'dataset_summary.json'}"
        )

    logger.info(f"Converting {len(all_samples)} chamber samples to NumPy arrays...")

    target_in = np.asarray([s["signal"] for s in all_samples], dtype=np.float32)
    ref_in = np.asarray([s["reference"] for s in all_samples], dtype=np.float32)
    labels = np.asarray([s["target"] for s in all_samples], dtype=np.float32)

    # strict shape guards
    if target_in.ndim != 4 or labels.ndim != 4 or ref_in.ndim != 4:
        raise RuntimeError(
            f"Invalid tensor dims: target={target_in.shape}, ref={ref_in.shape}, labels={labels.shape}"
        )
    if target_in.shape[0] != ref_in.shape[0] or target_in.shape[0] != labels.shape[0]:
        raise RuntimeError(
            f"N mismatch: target={target_in.shape}, ref={ref_in.shape}, labels={labels.shape}"
        )
    if target_in.shape[1:3] != ref_in.shape[1:3] or target_in.shape[1:3] != labels.shape[1:3]:
        raise RuntimeError(
            f"H/W mismatch: target={target_in.shape}, ref={ref_in.shape}, labels={labels.shape}"
        )
    if target_in.shape[3] != 3 or labels.shape[3] != 3:
        raise RuntimeError(
            f"target/labels channels must be 3: target={target_in.shape}, labels={labels.shape}"
        )
    if ref_in.shape[3] != 9:
        raise RuntimeError(f"ref_in channels must be 9, got {ref_in.shape}")

    trace_chip = np.asarray([s.get("chip_id", "") for s in all_samples], dtype=object)
    trace_sample = np.asarray([s.get("sample_name", "") for s in all_samples], dtype=object)
    trace_is_augmented = np.asarray([1 if bool(s.get("is_augmented", False)) else 0 for s in all_samples], dtype=np.uint8)
    trace_aug_variant_id = np.asarray([_safe_int(s.get("aug_variant_id"), 0) for s in all_samples], dtype=np.int32)
    trace_aug_parent_sample_id = np.asarray([str(s.get("aug_parent_sample_id", "")) for s in all_samples], dtype=object)
    trace_dirty_index = np.asarray([_safe_int(s.get("dirty_index"), -1) for s in all_samples], dtype=np.int32)
    trace_gt_index = np.asarray([_safe_int(s.get("gt_index"), -1) for s in all_samples], dtype=np.int32)
    blank_index = np.asarray([_safe_int(s.get("blank_index"), -1) for s in all_samples], dtype=np.int32)
    reference_indices = np.asarray([s.get("reference_indices", [-1, -1, -1]) for s in all_samples], dtype=np.int32)
    reference_confidence_level = np.asarray([str(s.get("reference_confidence_level", "unknown")) for s in all_samples], dtype=object)
    reference_reason = np.asarray([str(s.get("reference_reason", "unknown")) for s in all_samples], dtype=object)
    gate_pass = np.asarray([1 if bool(s.get("gate_pass", False)) else 0 for s in all_samples], dtype=np.uint8)
    gate_reason = np.asarray([str(s.get("gate_reason", "unknown")) for s in all_samples], dtype=object)
    chip_center_px = np.asarray([s.get("chip_center_px", [float("nan"), float("nan")]) for s in all_samples], dtype=np.float32)
    perp_thr_used = np.asarray([_safe_float(s.get("perp_thr_used"), float("nan")) for s in all_samples], dtype=np.float32)

    matching_error_norm = np.asarray([_safe_float(s.get("matching_error_norm"), float("nan")) for s in all_samples], dtype=np.float32)
    blank_anchor_error_norm = np.asarray([_safe_float(s.get("blank_anchor_error_norm"), float("nan")) for s in all_samples], dtype=np.float32)
    blank_to_blank_anchor_ok = np.asarray([1 if bool(s.get("blank_to_blank_anchor_ok", False)) else 0 for s in all_samples], dtype=np.uint8)
    matching_error_norm_mean = np.asarray([_safe_float(s.get("matching_error_norm_mean"), float("nan")) for s in all_samples], dtype=np.float32)
    matching_error_norm_p95 = np.asarray([_safe_float(s.get("matching_error_norm_p95"), float("nan")) for s in all_samples], dtype=np.float32)
    matching_error_norm_max = np.asarray([_safe_float(s.get("matching_error_norm_max"), float("nan")) for s in all_samples], dtype=np.float32)
    matching_thr_norm_used = np.asarray([_safe_float(s.get("matching_thr_norm_used"), float("nan")) for s in all_samples], dtype=np.float32)

    pitch_init = np.asarray([_safe_float(s.get("pitch_init"), float("nan")) for s in all_samples], dtype=np.float32)
    pitch_final = np.asarray([_safe_float(s.get("pitch_final"), float("nan")) for s in all_samples], dtype=np.float32)
    rotation_deg_final = np.asarray([_safe_float(s.get("rotation_deg_final"), float("nan")) for s in all_samples], dtype=np.float32)
    blank_above_center = np.asarray([1 if bool(s.get("blank_above_center", False)) else 0 for s in all_samples], dtype=np.uint8)
    blank_y_rank_after_rotation = np.asarray([_safe_int(s.get("blank_y_rank_after_rotation"), -1) for s in all_samples], dtype=np.int32)
    crop_clipped_by_max_count = np.asarray([_safe_int(s.get("crop_clipped_by_max_count"), 0) for s in all_samples], dtype=np.int32)
    crop_clipped_by_max_ratio_arr = np.asarray([_safe_float(s.get("crop_clipped_by_max_ratio"), float("nan")) for s in all_samples], dtype=np.float32)
    crop_bbox_coverage_min = np.asarray([_safe_float(s.get("crop_bbox_coverage_min"), float("nan")) for s in all_samples], dtype=np.float32)
    crop_bbox_coverage_mean = np.asarray([_safe_float(s.get("crop_bbox_coverage_mean"), float("nan")) for s in all_samples], dtype=np.float32)
    kmeans_reassign_applied = np.asarray([1 if bool(s.get("kmeans_reassign_applied", False)) else 0 for s in all_samples], dtype=np.uint8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        target_in=target_in,
        ref_in=ref_in,
        labels=labels,
        trace_chip_id=trace_chip,
        trace_sample_id=trace_sample,
        trace_is_augmented=trace_is_augmented,
        trace_aug_variant_id=trace_aug_variant_id,
        trace_aug_parent_sample_id=trace_aug_parent_sample_id,
        trace_dirty_index=trace_dirty_index,
        trace_gt_index=trace_gt_index,
        blank_index=blank_index,
        reference_indices=reference_indices,
        reference_confidence_level=reference_confidence_level,
        reference_reason=reference_reason,
        gate_pass=gate_pass,
        gate_reason=gate_reason,
        chip_center_px=chip_center_px,
        perp_thr_used=perp_thr_used,
        pitch_init=pitch_init,
        pitch_final=pitch_final,
        kmeans_reassign_applied=kmeans_reassign_applied,
        matching_error_norm=matching_error_norm,
        blank_anchor_error_norm=blank_anchor_error_norm,
        blank_to_blank_anchor_ok=blank_to_blank_anchor_ok,
        matching_error_norm_mean=matching_error_norm_mean,
        matching_error_norm_p95=matching_error_norm_p95,
        matching_error_norm_max=matching_error_norm_max,
        matching_thr_norm_used=matching_thr_norm_used,
        rotation_deg_final=rotation_deg_final,
        blank_above_center=blank_above_center,
        blank_y_rank_after_rotation=blank_y_rank_after_rotation,
        crop_clipped_by_max_count=crop_clipped_by_max_count,
        crop_clipped_by_max_ratio=crop_clipped_by_max_ratio_arr,
        crop_bbox_coverage_min=crop_bbox_coverage_min,
        crop_bbox_coverage_mean=crop_bbox_coverage_mean,
    )

    # Summary outputs

    if n_dirty_total > 0:
        pass_ratio = float(n_dirty_pass / n_dirty_total)
    else:
        pass_ratio = 0.0

    summary = {
        "dataset_dir": str(dataset_dir.resolve()),
        "output_npz": str(output_path.resolve()),
        "debug_root": str(out_debug_root.resolve()) if save_debug else None,
        "offline_augment_enabled": bool(augment),
        "offline_augment_multiplier": int(max(0, int(aug_multiplier))),
        "n_chips_total": int(len(chip_dirs)),
        "n_dirty_total": int(n_dirty_total),
        "n_dirty_pass": int(n_dirty_pass),
        "n_dirty_skip": int(max(0, n_dirty_total - n_dirty_pass)),
        "n_dirty_total_raw": int(n_dirty_total_raw),
        "n_dirty_pass_raw": int(n_dirty_pass_raw),
        "n_dirty_total_aug": int(n_dirty_total_aug),
        "n_dirty_pass_aug": int(n_dirty_pass_aug),
        "dirty_pass_rate": float(pass_ratio),
        "n_exported_chamber_samples": int(target_in.shape[0]),
        "exported_chamber_samples_raw": int(exported_chamber_samples_raw),
        "exported_chamber_samples_aug": int(exported_chamber_samples_aug),
        "shape_target_in": [int(x) for x in target_in.shape],
        "shape_ref_in": [int(x) for x in ref_in.shape],
        "shape_labels": [int(x) for x in labels.shape],
        "reference_confidence_counts": dict(ref_level_counter),
        "gate_reason_topk": gate_reason_counter.most_common(10),
        "matching_fail_reason_topk": matching_reason_counter.most_common(10),
        "skip_reason_topk": global_reason_counter.most_common(10),
        "matching_error_norm_stats": {
            "mean": float(np.nanmean(matching_error_norm)) if matching_error_norm.size else float("nan"),
            "p95": float(np.nanpercentile(matching_error_norm, 95)) if matching_error_norm.size else float("nan"),
            "max": float(np.nanmax(matching_error_norm)) if matching_error_norm.size else float("nan"),
        },
        "blank_above_center_pass_ratio": float(blank_above_center_pass_ratio),
        "blank_to_blank_anchor_pass_ratio": float(blank_to_blank_anchor_pass_ratio),
        "crop_clipped_by_max_slices": int(crop_clipped_by_max_slices),
        "crop_total_slices": int(crop_total_slices),
        "crop_clipped_by_max_ratio": float(crop_clipped_by_max_ratio),
        "crop_bbox_coverage_lt90_skip_count": int(crop_bbox_coverage_lt90_skip_count),
        "dirty_equals_gt_skip_count": int(dirty_equals_gt_skip_count),
        "dirty_equals_gt_hard_fail": bool(strict_dirty_equals_gt),
        "dirty_source_enum_mode": ("allow-any-nongt" if bool(allow_any_nongt) else "strict_glob"),
        "dirty_globs": [str(x) for x in (dirty_globs or _default_dirty_globs())],
        "skip_reason_counts_raw": dict(skip_reason_counts_raw),
        "skip_reason_counts_aug": dict(skip_reason_counts_aug),
        "pitch_final_stats": {
            "p50": float(np.nanpercentile(pitch_final, 50)) if pitch_final.size else float(np.nanpercentile(row_pitch, 50) if row_pitch.size else float("nan")),
            "p95": float(np.nanpercentile(pitch_final, 95)) if pitch_final.size else float(np.nanpercentile(row_pitch, 95) if row_pitch.size else float("nan")),
        },
        "defaults": {
            "matching_thr_norm": float(matching_thr_norm),
            "kmeans_random_state": int(kmeans_random_state),
            "kmeans_n_init": int(kmeans_n_init),
            "pitch_trim_low_ratio": float(pitch_trim_low_ratio),
            "dedup_merge_ratio": float(dedup_merge_ratio),
            "crop_margin_scale": float(crop_margin_scale),
            "crop_side_min_ratio": float(crop_side_min_ratio),
            "crop_side_max_ratio": float(crop_side_max_ratio),
            "crop_min_coverage": float(crop_min_coverage),
            "enforce_blank_anchor": bool(enforce_blank_anchor),
        },
        "files": {
            "dataset_summary_json": str((output_path.parent / "dataset_summary.json").resolve()),
            "dataset_summary_rows_csv": str(csv_path.resolve()),
        },
    }

    _write_json(output_path.parent / "dataset_summary.json", summary)

    logger.info("✓ Training data saved to: %s", output_path)
    logger.info("  target_in: %s", target_in.shape)
    logger.info("  ref_in:    %s", ref_in.shape)
    logger.info("  labels:    %s", labels.shape)
    logger.info("  dirty pass: %d/%d (%.1f%%)", n_dirty_pass, n_dirty_total, 100.0 * pass_ratio if n_dirty_total else 0.0)
    logger.info("  summary json: %s", output_path.parent / "dataset_summary.json")
    logger.info("  summary csv:  %s", csv_path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare Stage2 training data using Stage1-lite only",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument("dataset_dir", type=Path, help="Dataset root with chip subdirs")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/processed/microfluidics_v1/training.npz"),
        help="Output NPZ path",
    )
    parser.add_argument("-c", "--config", type=Path, default=None, help="Optional YAML config")

    parser.add_argument("--no-debug", action="store_true", help="Disable debug visual outputs")
    parser.add_argument("--debug-root", type=Path, default=None, help="Debug root (default: <output_dir>/stage1_lite_debug)")

    parser.add_argument("--augment", action="store_true", help="Enable offline ISP augmentation for dirty images")
    parser.add_argument("--aug-multiplier", type=int, default=0, help="Number of augmented dirty variants per image")

    parser.add_argument(
        "--detection-order-policy",
        type=str,
        default="confidence_desc",
        choices=["confidence_desc", "model_order"],
        help="Slice order policy after dedup",
    )

    parser.add_argument("--dedup-merge-ratio", type=float, default=0.35, help="d_merge = ratio * pitch_init")
    parser.add_argument(
        "--pitch-trim-low-ratio",
        type=float,
        default=0.20,
        help="Drop smallest NN distances by this ratio before median",
    )
    parser.add_argument("--crop-margin-scale", type=float, default=1.0, help="Margin scale applied to YOLO bbox size before square crop")
    parser.add_argument("--crop-expand-scale", dest="crop_margin_scale", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--crop-side-min-ratio", type=float, default=0.55, help="side_min = ratio * pitch_final")
    parser.add_argument("--crop-side-max-ratio", type=float, default=1.35, help="side_max = ratio * pitch_final")
    parser.add_argument("--crop-min-coverage", type=float, default=0.90, help="Minimum bbox coverage in final crop; lower samples are skipped")
    parser.add_argument(
        "--dirty-glob",
        action="append",
        default=None,
        help="Dirty source glob pattern. Can be repeated. Default strict list: dirty_*, noisy_*",
    )
    parser.add_argument(
        "--allow-any-nongt",
        action="store_true",
        help="Allow compatibility fallback to enumerate any non-gt image as dirty source.",
    )
    parser.add_argument(
        "--strict-dirty-equals-gt",
        dest="strict_dirty_equals_gt",
        action="store_true",
        default=True,
        help="Hard-fail on dirty_equals_gt contamination.",
    )
    parser.add_argument(
        "--no-strict-dirty-equals-gt",
        dest="strict_dirty_equals_gt",
        action="store_false",
        help="Only skip contaminated rows/slices instead of hard-fail.",
    )

    parser.add_argument("--kmeans-random-state", type=int, default=42)
    parser.add_argument("--kmeans-n-init", type=int, default=20)

    parser.add_argument(
        "--matching-thr-norm",
        type=float,
        default=1.1,
        help="Normalized matching threshold on max assignment error",
    )
    parser.add_argument(
        "--disable-blank-anchor",
        action="store_true",
        help="Disable BLANK->BLANK hard anchor in matching",
    )
    parser.add_argument(
        "--allow-weak-reference",
        action="store_true",
        help="If set, weak reference confidence can also be exported",
    )
    parser.add_argument(
        "--debug-fail-limit-per-chip",
        type=int,
        default=6,
        help="Limit number of saved fail debug images per chip",
    )

    args = parser.parse_args()

    if not args.dataset_dir.exists():
        print(f"Error: dataset directory not found: {args.dataset_dir}")
        return 1

    aug_multiplier = int(max(0, min(10, int(args.aug_multiplier))))

    prepare_training_data(
        dataset_dir=args.dataset_dir,
        output_path=args.output,
        config_path=args.config,
        save_debug=not args.no_debug,
        debug_root=args.debug_root,
        augment=bool(args.augment),
        aug_multiplier=aug_multiplier,
        detection_order_policy=str(args.detection_order_policy),
        dedup_merge_ratio=float(args.dedup_merge_ratio),
        pitch_trim_low_ratio=float(args.pitch_trim_low_ratio),
        kmeans_random_state=int(args.kmeans_random_state),
        kmeans_n_init=int(args.kmeans_n_init),
        matching_thr_norm=float(args.matching_thr_norm),
        crop_margin_scale=float(args.crop_margin_scale),
        crop_side_min_ratio=float(args.crop_side_min_ratio),
        crop_side_max_ratio=float(args.crop_side_max_ratio),
        crop_min_coverage=float(args.crop_min_coverage),
        enforce_blank_anchor=not bool(args.disable_blank_anchor),
        strict_reference_confident_only=(not bool(args.allow_weak_reference)),
        dirty_globs=args.dirty_glob,
        allow_any_nongt=bool(args.allow_any_nongt),
        strict_dirty_equals_gt=bool(args.strict_dirty_equals_gt),
        debug_fail_limit_per_chip=int(args.debug_fail_limit_per_chip),
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
