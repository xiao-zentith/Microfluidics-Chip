#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse stable pairing logic from prepare_training_data.py
from prepare_training_data import (
    LiteDetection,
    _crop_with_reflect_pad_and_resize,
    _estimate_pitch_from_centers,
    _match_dirty_to_gt_normalized,
    _rotate_bbox_xyxy,
    _rotate_points,
    _safe_int,
    _select_blank_index,
)
from microfluidics_chip.stage2_correction.reference_selection import (
    apply_reference_sanity_check,
    build_ref_stack_9ch,
    select_reference_indices_geometry,
)

# Reuse annotation bridge util for gt boxes.
from build_golden_analysis_subset import (
    _assign_identities_geometry_no_template,
    _build_yolo_indexes,
    _load_yolo_entries,
    _match_raw_to_yolo,
    _transfer_bboxes,
)


ARM_ORDER = ["reaction_arm_1", "reaction_arm_2", "reaction_arm_3"]


@dataclass
class FrameBuildResult:
    ok: bool
    reason: str
    n_exported: int


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _read_manifest(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        rr = csv.DictReader(f)
        for r in rr:
            d = dict(r)
            d["chip_id"] = str(d.get("chip_id", "")).strip()
            d["frame_id"] = str(d.get("frame_id", "")).strip()
            d["arm_id"] = str(d.get("arm_id", "")).strip()
            d["chamber_global_id"] = str(d.get("chamber_global_id", "")).strip()
            for k in ["bbox_x", "bbox_y", "bbox_w", "bbox_h", "chamber_index_in_arm", "class_id"]:
                try:
                    d[k] = int(float(str(d.get(k, "0") or "0")))
                except Exception:
                    d[k] = 0
            rows.append(d)
    return rows


def _manifest_rows_to_detections(rows: Sequence[Dict[str, Any]]) -> List[LiteDetection]:
    out: List[LiteDetection] = []
    for i, r in enumerate(rows):
        x = float(r["bbox_x"])
        y = float(r["bbox_y"])
        w = max(1.0, float(r["bbox_w"]))
        h = max(1.0, float(r["bbox_h"]))
        cx = x + 0.5 * w
        cy = y + 0.5 * h
        out.append(
            LiteDetection(
                center=np.asarray([cx, cy], dtype=np.float32),
                bbox_xyxy=np.asarray([x, y, x + w, y + h], dtype=np.float32),
                class_id=int(r.get("class_id", 1)),
                confidence=1.0,
                raw_index=int(i),
            )
        )
    return out


def _build_gt_boxes_from_annotation_bridge(
    chip_id: str,
    gt_img: np.ndarray,
    yolo_entries: Sequence[Any],
    yolo_indexes: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    gt_path = Path("data/stage2_correction/microfluidics_v2/raw") / chip_id / "gt.jpg"
    rec = _match_raw_to_yolo(
        chip_id=chip_id,
        dirty_path=gt_path,
        entries=yolo_entries,
        indexes=yolo_indexes,
        chip_hint_mode="weak",
        allow_global_search=True,
        phash_max_dist_hi=2,
        phash_min_gap_hi=5,
        phash_max_dist_candidate=4,
        phash_min_gap_candidate=2,
        transform_priority=["copy", "scale", "affine", "homography"],
    )
    meta = {
        "match_method": str(rec.match_method),
        "match_uniqueness": str(rec.match_uniqueness),
        "bucket": str(rec.bucket),
        "transform_type": str(rec.transform_type),
        "bbox_transfer_ok": bool(rec.bbox_transfer_ok),
    }
    if rec.matched_entry is None or not rec.bbox_transfer_ok:
        return [], meta

    gh, gw = gt_img.shape[:2]
    boxes, _, ok, _ = _transfer_bboxes(rec.matched_entry, (gh, gw), ["copy", "scale", "affine", "homography"])
    if (not ok) or len(boxes) < 12:
        return [], meta

    # Keep same identity mapping style as GAS pipeline.
    idents = _assign_identities_geometry_no_template(boxes, chip_id=chip_id, dirty_stem="gt")
    merged: List[Dict[str, Any]] = []
    for b, ident in zip(boxes, idents):
        merged.append(
            {
                "bbox_x": int(b["bbox_x"]),
                "bbox_y": int(b["bbox_y"]),
                "bbox_w": int(b["bbox_w"]),
                "bbox_h": int(b["bbox_h"]),
                "class_id": int(b.get("class_id", -1)),
                "arm_id": str(ident.get("arm_id", "")),
                "chamber_index_in_arm": int(ident.get("chamber_index_in_arm", 0)),
            }
        )
    return merged, meta


def _build_gt_boxes_from_processed_yolo(chip_id: str, processed_root: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    meta = {
        "match_method": "processed_gt_yolo",
        "match_uniqueness": "",
        "bucket": "",
        "transform_type": "copy",
        "bbox_transfer_ok": False,
    }
    jp = processed_root / chip_id / "gt" / "gt" / "yolo_raw_detections.json"
    if not jp.exists():
        meta["bucket"] = "PROCESSED_GT_YOLO_MISSING"
        return [], meta
    try:
        obj = json.loads(jp.read_text(encoding="utf-8"))
        dets = obj.get("detections", [])
    except Exception:
        meta["bucket"] = "PROCESSED_GT_YOLO_READ_FAIL"
        return [], meta
    boxes: List[Dict[str, Any]] = []
    for d in dets:
        bb = d.get("bbox", [])
        if not isinstance(bb, list) or len(bb) != 4:
            continue
        bx, by, bw, bh = [int(float(v)) for v in bb]
        boxes.append(
            {
                "bbox_x": int(bx),
                "bbox_y": int(by),
                "bbox_w": int(max(1, bw)),
                "bbox_h": int(max(1, bh)),
                "class_id": int(d.get("class_id", -1)),
                "confidence": float(d.get("confidence", 0.0)),
            }
        )
    if len(boxes) < 12:
        meta["bucket"] = f"PROCESSED_GT_YOLO_LT12:{len(boxes)}"
        return [], meta
    if len(boxes) > 12:
        boxes.sort(key=lambda z: float(z.get("confidence", 0.0)), reverse=True)
        boxes = boxes[:12]
    idents = _assign_identities_geometry_no_template(boxes, chip_id=chip_id, dirty_stem="gt")
    merged: List[Dict[str, Any]] = []
    for b, ident in zip(boxes, idents):
        merged.append(
            {
                "bbox_x": int(b["bbox_x"]),
                "bbox_y": int(b["bbox_y"]),
                "bbox_w": int(b["bbox_w"]),
                "bbox_h": int(b["bbox_h"]),
                "class_id": int(b.get("class_id", -1)),
                "arm_id": str(ident.get("arm_id", "")),
                "chamber_index_in_arm": int(ident.get("chamber_index_in_arm", 0)),
            }
        )
    meta["bucket"] = "PROCESSED_GT_YOLO_OK"
    meta["bbox_transfer_ok"] = True
    return merged, meta


def _stage1lite_extract_from_detections(
    raw_img: np.ndarray,
    detections: Sequence[LiteDetection],
    cfg: Dict[str, Any],
    blank_index_override: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    if raw_img is None or raw_img.size == 0:
        return {"stage1_status": "skip", "gate_pass": False, "gate_reason": "image_unreadable"}
    if len(detections) != 12:
        return {"stage1_status": "skip", "gate_pass": False, "gate_reason": f"n_det_not_12:{len(detections)}"}

    centers = np.asarray([d.center for d in detections], dtype=np.float32)
    pitch, pitch_dbg = _estimate_pitch_from_centers(centers, trim_low_ratio=float(cfg["pitch_trim_low_ratio"]))
    if not np.isfinite(pitch) or pitch <= 0:
        return {"stage1_status": "skip", "gate_pass": False, "gate_reason": "pitch_invalid", "pitch_debug": pitch_dbg}

    robust_center = np.median(centers, axis=0).astype(np.float32)
    if blank_index_override is not None:
        bi = int(blank_index_override)
        if not (0 <= bi < len(detections)):
            return {"stage1_status": "skip", "gate_pass": False, "gate_reason": "blank_index_override_invalid"}
        blank_index = bi
    else:
        blank_index = _select_blank_index(
            detections=detections,
            robust_center=robust_center,
            blank_class_id=int(cfg["blank_class_id"]),
        )
        if blank_index is None:
            return {"stage1_status": "skip", "gate_pass": False, "gate_reason": "blank_missing_or_uncertain"}

    p_blank = centers[int(blank_index)]
    v = p_blank - robust_center
    if float(np.linalg.norm(v)) <= 1e-6:
        return {"stage1_status": "skip", "gate_pass": False, "gate_reason": "blank_center_vector_degenerate"}

    theta_blank = float(math.atan2(float(v[1]), float(v[0])))
    target_theta = -0.5 * math.pi
    rot_deg_initial = float(math.degrees(target_theta - theta_blank))

    bboxes12 = np.asarray([d.bbox_xyxy for d in detections], dtype=np.float32)
    h, w = raw_img.shape[:2]

    def _apply_rot(deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m = cv2.getRotationMatrix2D((float(robust_center[0]), float(robust_center[1])), float(deg), 1.0).astype(np.float32)
        img_rot = cv2.warpAffine(raw_img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        ctr_rot = _rotate_points(centers, m)
        box_rot = np.asarray([_rotate_bbox_xyxy(b, m) for b in bboxes12], dtype=np.float32)
        return m, img_rot, ctr_rot, box_rot

    M, rot_img, rot_centers, rot_bboxes = _apply_rot(rot_deg_initial)
    blank_above_center = bool(float(rot_centers[int(blank_index), 1]) < float(robust_center[1]))
    rot_deg_final = float(rot_deg_initial)
    if not blank_above_center:
        rot_deg_final = float(rot_deg_initial + 180.0)
        M, rot_img, rot_centers, rot_bboxes = _apply_rot(rot_deg_final)
        blank_above_center = bool(float(rot_centers[int(blank_index), 1]) < float(robust_center[1]))

    y_order = np.argsort(rot_centers[:, 1])
    blank_y_rank_after_rotation = int(np.where(y_order == int(blank_index))[0][0])

    out_h = int(cfg["slice_h"])
    out_w = int(cfg["slice_w"])
    margin_scale = float(cfg["crop_margin_scale"])
    side_min_ratio = float(cfg["crop_side_min_ratio"])
    side_max_ratio = float(cfg["crop_side_max_ratio"])
    side_min_px = float(max(1.0, side_min_ratio * float(pitch)))
    side_max_px = float(max(side_min_px, side_max_ratio * float(pitch)))

    slices: List[np.ndarray] = []
    crop_boxes: List[List[int]] = []
    for i in range(12):
        x1, y1, x2, y2 = [float(vv) for vv in rot_bboxes[i].tolist()]
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        side_bbox = float(max(bw * margin_scale, bh * margin_scale))
        side = float(np.clip(side_bbox, side_min_px, side_max_px))
        ex1 = cx - 0.5 * side
        ey1 = cy - 0.5 * side
        ex2 = cx + 0.5 * side
        ey2 = cy + 0.5 * side
        patch, cbox = _crop_with_reflect_pad_and_resize(rot_img, [ex1, ey1, ex2, ey2], out_hw=(out_h, out_w))
        slices.append(patch)
        crop_boxes.append([int(v) for v in cbox])

    return {
        "stage1_status": "pass",
        "gate_pass": True,
        "gate_reason": "ok",
        "slices_uint8": np.asarray(slices, dtype=np.uint8),
        "centers_px": rot_centers.astype(np.float32),
        "bboxes_px": np.asarray(crop_boxes, dtype=np.int32),
        "blank_index": int(blank_index),
        "pitch_final": float(pitch),
        "chip_center_px": robust_center.astype(np.float32),
        "rotation_deg_final": float(rot_deg_final),
        "blank_above_center": bool(blank_above_center),
        "blank_y_rank_after_rotation": int(blank_y_rank_after_rotation),
        "rotation_matrix": M.astype(np.float32),
    }


def _pick_best_gt_stage1_for_dirty(
    gt_img: np.ndarray,
    gt_dets: Sequence[LiteDetection],
    stage1_cfg: Dict[str, Any],
    dirty_stage1: Dict[str, Any],
    matching_thr_norm: float,
    enforce_blank_anchor: bool,
    blank_class_id: int,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    For GT with unreliable class_id (e.g. all class 0), choose GT BLANK index by
    trying all 12 candidates and selecting the one with best matching score to dirty.
    """
    cls = [int(d.class_id) for d in gt_dets]
    n_blank = int(sum(1 for c in cls if c == int(blank_class_id)))
    meta: Dict[str, Any] = {"mode": "", "n_blank_candidates_by_class": n_blank}

    if n_blank == 1:
        gt_stage1 = _stage1lite_extract_from_detections(gt_img, gt_dets, stage1_cfg, blank_index_override=None)
        meta["mode"] = "single_blank_from_class"
        if not gt_stage1 or not bool(gt_stage1.get("gate_pass", False)):
            return None, {**meta, "reason": f"gt_stage1_fail:{gt_stage1.get('gate_reason','unknown') if gt_stage1 else 'none'}"}
        return gt_stage1, meta

    # fallback: brute-force blank index on GT and pick best match
    meta["mode"] = "blank_bruteforce_by_matching"
    best: Optional[Tuple[float, Dict[str, Any], Dict[str, Any]]] = None
    for bi in range(len(gt_dets)):
        gt_stage1_i = _stage1lite_extract_from_detections(
            gt_img,
            gt_dets,
            stage1_cfg,
            blank_index_override=int(bi),
        )
        if not gt_stage1_i or not bool(gt_stage1_i.get("gate_pass", False)):
            continue
        match_i = _match_dirty_to_gt_normalized(
            dirty_centers=np.asarray(dirty_stage1["centers_px"], dtype=np.float32),
            dirty_center_ref=np.asarray(dirty_stage1["chip_center_px"], dtype=np.float32),
            dirty_pitch=float(dirty_stage1["pitch_final"]),
            gt_centers=np.asarray(gt_stage1_i["centers_px"], dtype=np.float32),
            gt_center_ref=np.asarray(gt_stage1_i["chip_center_px"], dtype=np.float32),
            gt_pitch=float(gt_stage1_i["pitch_final"]),
            thr_norm=float(matching_thr_norm),
            dirty_blank_idx=int(dirty_stage1["blank_index"]),
            gt_blank_idx=int(gt_stage1_i["blank_index"]),
            enforce_blank_anchor=bool(enforce_blank_anchor),
        )
        ok = bool(match_i.get("ok", False))
        max_err = float(match_i.get("matching_error_norm_max", float("inf")))
        blank_err = float(match_i.get("blank_anchor_error_norm", float("inf")))
        # prioritize OK candidates, then smallest max_err, then smallest blank_err
        score = (0 if ok else 1, max_err if np.isfinite(max_err) else 1e9, blank_err if np.isfinite(blank_err) else 1e9)
        if best is None or score < best[0:1] + ():
            # keep scalar-like comparable score by flattening lexicographic intent
            packed = float(score[0] * 1e12 + score[1] * 1e6 + score[2])
            best = (packed, gt_stage1_i, match_i)

    if best is None:
        return None, {**meta, "reason": "no_valid_gt_blank_candidate"}

    _, gt_stage1_best, match_best = best
    meta.update(
        {
            "chosen_gt_blank_index": int(gt_stage1_best["blank_index"]),
            "chosen_blank_anchor_error_norm": float(match_best.get("blank_anchor_error_norm", float("nan"))),
            "chosen_matching_error_norm_max": float(match_best.get("matching_error_norm_max", float("nan"))),
            "chosen_match_ok": bool(match_best.get("ok", False)),
            "chosen_match_reason": str(match_best.get("reason", "")),
        }
    )
    return gt_stage1_best, meta


def _draw_pairing_overlay(
    dirty_img: np.ndarray,
    dirty_centers: np.ndarray,
    gt_img: np.ndarray,
    gt_centers: np.ndarray,
    mapping: Sequence[int],
    out_path: Path,
    title: str,
) -> None:
    _ensure_dir(out_path.parent)
    h = int(max(dirty_img.shape[0], gt_img.shape[0]))
    w1 = int(dirty_img.shape[1])
    w2 = int(gt_img.shape[1])
    gap = 40
    canvas = np.zeros((h, w1 + gap + w2, 3), dtype=np.uint8)
    canvas[: dirty_img.shape[0], :w1] = dirty_img
    canvas[: gt_img.shape[0], w1 + gap:w1 + gap + w2] = gt_img

    for i in range(min(12, dirty_centers.shape[0])):
        gi = int(mapping[i]) if i < len(mapping) else -1
        if not (0 <= gi < gt_centers.shape[0]):
            continue
        dx = int(round(float(dirty_centers[i, 0])))
        dy = int(round(float(dirty_centers[i, 1])))
        gx = int(round(float(gt_centers[gi, 0]))) + w1 + gap
        gy = int(round(float(gt_centers[gi, 1])))
        col = (80, 220, 80)
        cv2.circle(canvas, (dx, dy), 3, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, (gx, gy), 3, col, -1, cv2.LINE_AA)
        cv2.line(canvas, (dx, dy), (gx, gy), col, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"d{i}->g{gi}", (dx + 4, dy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    cv2.putText(canvas, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), canvas)


def build(args: argparse.Namespace) -> None:
    manifest_rows = _read_manifest(Path(args.manifest_csv))
    if not manifest_rows:
        raise RuntimeError(f"empty manifest: {args.manifest_csv}")

    chip_filter = set(args.chips) if args.chips else None
    by_frame: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in manifest_rows:
        chip = str(r["chip_id"])
        frame = str(r["frame_id"])
        if chip_filter is not None and chip not in chip_filter:
            continue
        by_frame[(chip, frame)].append(r)
    frame_keys = sorted(by_frame.keys())
    if int(args.max_frames) > 0:
        frame_keys = frame_keys[: int(args.max_frames)]

    yolo_entries = _load_yolo_entries(Path(args.yolo_root))
    yolo_indexes = _build_yolo_indexes(yolo_entries)

    raw_root = Path(args.raw_root)
    processed_root = Path(args.processed_root)
    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)
    vis_dir = out_dir / "review_pack" / "pairing_prepare_style"
    _ensure_dir(vis_dir)

    stage1_cfg = {
        "blank_class_id": int(args.blank_class_id),
        "pitch_trim_low_ratio": float(args.pitch_trim_low_ratio),
        "slice_h": int(args.slice_h),
        "slice_w": int(args.slice_w),
        "crop_margin_scale": float(args.crop_margin_scale),
        "crop_side_min_ratio": float(args.crop_side_min_ratio),
        "crop_side_max_ratio": float(args.crop_side_max_ratio),
    }

    target_in_list: List[np.ndarray] = []
    ref_in_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []

    trace_chip_id: List[str] = []
    trace_frame_id: List[str] = []
    trace_dirty_index: List[int] = []
    trace_gt_index: List[int] = []
    trace_arm_id: List[str] = []
    trace_chamber_index: List[int] = []
    trace_chamber_global_id: List[str] = []
    trace_is_augmented: List[int] = []

    frame_rows: List[Dict[str, Any]] = []
    sample_rows: List[Dict[str, Any]] = []
    skip_reasons: Counter[str] = Counter()
    gt_cache: Dict[str, Tuple[List[Dict[str, Any]], Dict[str, Any]]] = {}

    for chip, frame in frame_keys:
        frame_manifest = by_frame[(chip, frame)]
        frame_manifest = sorted(frame_manifest, key=lambda z: int(z.get("chamber_global_id", "0").split(":")[-1]) if ":" in str(z.get("chamber_global_id", "")) else 0)
        if len(frame_manifest) != 12:
            reason = f"DIRTY_BOX_COUNT_NOT_12:{len(frame_manifest)}"
            skip_reasons[reason] += 1
            frame_rows.append({"chip_id": chip, "frame_id": frame, "status": "SKIP", "skip_reason": reason, "n_exported": 0})
            continue

        dirty_path = raw_root / chip / f"{frame}.jpg"
        gt_path = raw_root / chip / "gt.jpg"
        dirty = cv2.imread(str(dirty_path), cv2.IMREAD_COLOR)
        gt = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
        if dirty is None or gt is None:
            reason = "RAW_IMAGE_READ_FAIL"
            skip_reasons[reason] += 1
            frame_rows.append({"chip_id": chip, "frame_id": frame, "status": "SKIP", "skip_reason": reason, "n_exported": 0})
            continue

        if chip not in gt_cache:
            gt_boxes_a, gt_meta_a = _build_gt_boxes_from_annotation_bridge(chip, gt, yolo_entries, yolo_indexes)
            if len(gt_boxes_a) == 12:
                gt_cache[chip] = (gt_boxes_a, gt_meta_a)
            else:
                gt_boxes_b, gt_meta_b = _build_gt_boxes_from_processed_yolo(chip, processed_root=processed_root)
                # merge trace meta for audit readability
                gt_meta_b["fallback_from_bridge"] = gt_meta_a
                gt_cache[chip] = (gt_boxes_b, gt_meta_b)
        gt_boxes, gt_meta = gt_cache[chip]
        if len(gt_boxes) != 12:
            reason = f"GT_BRIDGE_BOX_COUNT_NOT_12:{len(gt_boxes)}"
            skip_reasons[reason] += 1
            frame_rows.append(
                {
                    "chip_id": chip,
                    "frame_id": frame,
                    "status": "SKIP",
                    "skip_reason": reason,
                    "n_exported": 0,
                    "gt_match_method": gt_meta.get("match_method", ""),
                    "gt_bucket": gt_meta.get("bucket", ""),
                }
            )
            continue

        dirty_dets = _manifest_rows_to_detections(frame_manifest)
        gt_dets = _manifest_rows_to_detections(gt_boxes)

        dirty_stage1 = _stage1lite_extract_from_detections(dirty, dirty_dets, stage1_cfg, blank_index_override=None)
        if not dirty_stage1 or not bool(dirty_stage1.get("gate_pass", False)):
            reason = f"DIRTY_STAGE1_FAIL:{dirty_stage1.get('gate_reason','unknown') if dirty_stage1 else 'none'}"
            skip_reasons[reason] += 1
            frame_rows.append({"chip_id": chip, "frame_id": frame, "status": "SKIP", "skip_reason": reason, "n_exported": 0})
            continue

        gt_stage1, gt_blank_meta = _pick_best_gt_stage1_for_dirty(
            gt_img=gt,
            gt_dets=gt_dets,
            stage1_cfg=stage1_cfg,
            dirty_stage1=dirty_stage1,
            matching_thr_norm=float(args.matching_thr_norm),
            enforce_blank_anchor=bool(args.enforce_blank_anchor),
            blank_class_id=int(args.blank_class_id),
        )
        if not gt_stage1 or not bool(gt_stage1.get("gate_pass", False)):
            reason = f"GT_STAGE1_FAIL:{gt_blank_meta.get('reason','unknown')}"
            skip_reasons[reason] += 1
            frame_rows.append({"chip_id": chip, "frame_id": frame, "status": "SKIP", "skip_reason": reason, "n_exported": 0})
            continue

        match = _match_dirty_to_gt_normalized(
            dirty_centers=np.asarray(dirty_stage1["centers_px"], dtype=np.float32),
            dirty_center_ref=np.asarray(dirty_stage1["chip_center_px"], dtype=np.float32),
            dirty_pitch=float(dirty_stage1["pitch_final"]),
            gt_centers=np.asarray(gt_stage1["centers_px"], dtype=np.float32),
            gt_center_ref=np.asarray(gt_stage1["chip_center_px"], dtype=np.float32),
            gt_pitch=float(gt_stage1["pitch_final"]),
            thr_norm=float(args.matching_thr_norm),
            dirty_blank_idx=int(dirty_stage1["blank_index"]),
            gt_blank_idx=int(gt_stage1["blank_index"]),
            enforce_blank_anchor=bool(args.enforce_blank_anchor),
        )
        if not bool(match.get("ok", False)):
            reason = f"MATCH_FAIL:{match.get('reason','unknown')}"
            skip_reasons[reason] += 1
            frame_rows.append({"chip_id": chip, "frame_id": frame, "status": "SKIP", "skip_reason": reason, "n_exported": 0})
            continue

        dirty_slices = np.asarray(dirty_stage1["slices_uint8"], dtype=np.uint8)
        gt_slices = np.asarray(gt_stage1["slices_uint8"], dtype=np.uint8)
        mapping = [int(x) for x in match["mapping_dirty_to_gt"]]

        selection = select_reference_indices_geometry(
            centers=np.asarray(dirty_stage1["centers_px"], dtype=np.float32),
            blank_index=int(dirty_stage1["blank_index"]),
            pitch_px=float(dirty_stage1["pitch_final"]),
            perp_thr_ratio=float(args.ref_perp_thr_ratio),
        )
        if str(selection.get("reason", "")) != "ok":
            reason = f"REF_GEOMETRY_FAIL:{selection.get('reason','unknown')}"
            skip_reasons[reason] += 1
            frame_rows.append({"chip_id": chip, "frame_id": frame, "status": "SKIP", "skip_reason": reason, "n_exported": 0})
            continue

        selection = apply_reference_sanity_check(
            chamber_slices=dirty_slices,
            selection=selection,
            ring_inner_ratio=float(args.ref_ring_inner_ratio),
            ring_outer_ratio=float(args.ref_ring_outer_ratio),
            intensity_margin=float(args.ref_intensity_margin),
            weak_delta_tol=float(args.ref_weak_delta_tol),
            fallback_on_fail=False,
        )
        ref_indices = [int(x) for x in selection["reference_indices"]]
        ref_set = set(ref_indices)
        ref_stack = build_ref_stack_9ch(chamber_slices=dirty_slices, reference_indices=ref_indices).astype(np.float32) / 255.0

        exported = 0
        for i in range(12):
            if i in ref_set:
                continue
            gi = int(mapping[i])
            if not (0 <= gi < 12):
                continue
            signal = dirty_slices[i].astype(np.float32) / 255.0
            target = gt_slices[gi].astype(np.float32) / 255.0
            max_abs = float(np.max(np.abs(signal - target)))
            if max_abs < 1e-6:
                continue

            target_in_list.append(signal)
            ref_in_list.append(ref_stack)
            labels_list.append(target)

            # trace from dirty manifest row order
            mrow = frame_manifest[i]
            trace_chip_id.append(chip)
            trace_frame_id.append(frame)
            trace_dirty_index.append(int(i))
            trace_gt_index.append(int(gi))
            trace_arm_id.append(str(mrow.get("arm_id", "")))
            trace_chamber_index.append(int(mrow.get("chamber_index_in_arm", 0)))
            trace_chamber_global_id.append(str(mrow.get("chamber_global_id", "")))
            trace_is_augmented.append(0)

            sample_rows.append(
                {
                    "chip_id": chip,
                    "frame_id": frame,
                    "dirty_index": int(i),
                    "gt_index": int(gi),
                    "arm_id": str(mrow.get("arm_id", "")),
                    "chamber_index_in_arm": int(mrow.get("chamber_index_in_arm", 0)),
                    "chamber_global_id": str(mrow.get("chamber_global_id", "")),
                    "matching_error_norm": float(match["errors_norm"][i]),
                    "matching_solver": str(match.get("matching_solver", "")),
                    "blank_anchor_error_norm": float(match.get("blank_anchor_error_norm", float("nan"))),
                    "reference_indices": json.dumps(ref_indices, ensure_ascii=False),
                    "max_abs_signal_target": max_abs,
                }
            )
            exported += 1

        frame_rows.append(
            {
                "chip_id": chip,
                "frame_id": frame,
                "status": "OK",
                "skip_reason": "",
                "n_exported": exported,
                "gt_match_method": gt_meta.get("match_method", ""),
                "gt_bucket": gt_meta.get("bucket", ""),
                "gt_blank_mode": gt_blank_meta.get("mode", ""),
                "gt_blank_index": int(gt_stage1.get("blank_index", -1)),
                "matching_solver": str(match.get("matching_solver", "")),
                "matching_error_norm_max": float(match.get("matching_error_norm_max", float("nan"))),
            }
        )

        if int(args.max_vis_per_chip) > 0:
            n_ok_chip = sum(1 for r in frame_rows if r["chip_id"] == chip and r["status"] == "OK")
            if n_ok_chip <= int(args.max_vis_per_chip):
                dirty_rot = cv2.warpAffine(
                    dirty,
                    np.asarray(dirty_stage1["rotation_matrix"], dtype=np.float32),
                    (dirty.shape[1], dirty.shape[0]),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                gt_rot = cv2.warpAffine(
                    gt,
                    np.asarray(gt_stage1["rotation_matrix"], dtype=np.float32),
                    (gt.shape[1], gt.shape[0]),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                _draw_pairing_overlay(
                    dirty_img=dirty_rot,
                    dirty_centers=np.asarray(dirty_stage1["centers_px"], dtype=np.float32),
                    gt_img=gt_rot,
                    gt_centers=np.asarray(gt_stage1["centers_px"], dtype=np.float32),
                    mapping=mapping,
                    out_path=vis_dir / f"{chip}_{frame}_pairing_prepare_style.png",
                    title=f"{chip}/{frame} prepare-style pairing",
                )

    if not target_in_list:
        raise RuntimeError("No exported samples. Check manifest/gt bridge/matching.")

    target_in = np.asarray(target_in_list, dtype=np.float32)
    ref_in = np.asarray(ref_in_list, dtype=np.float32)
    labels = np.asarray(labels_list, dtype=np.float32)

    out_npz = Path(args.out_npz)
    _ensure_dir(out_npz.parent)
    np.savez_compressed(
        out_npz,
        target_in=target_in,
        ref_in=ref_in,
        labels=labels,
        trace_chip_id=np.asarray(trace_chip_id),
        trace_frame_id=np.asarray(trace_frame_id),
        trace_dirty_index=np.asarray(trace_dirty_index, dtype=np.int32),
        trace_gt_index=np.asarray(trace_gt_index, dtype=np.int32),
        trace_arm_id=np.asarray(trace_arm_id),
        trace_chamber_index_in_arm=np.asarray(trace_chamber_index, dtype=np.int32),
        trace_chamber_global_id=np.asarray(trace_chamber_global_id),
        trace_is_augmented=np.asarray(trace_is_augmented, dtype=np.uint8),
    )

    frame_csv = out_dir / "frame_build_status_prepare_style.csv"
    sample_csv = out_dir / "sample_index_prepare_style.csv"
    with frame_csv.open("w", encoding="utf-8", newline="") as f:
        fields = [
            "chip_id",
            "frame_id",
            "status",
            "skip_reason",
            "n_exported",
            "gt_match_method",
            "gt_bucket",
            "gt_blank_mode",
            "gt_blank_index",
            "matching_solver",
            "matching_error_norm_max",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(frame_rows)
    with sample_csv.open("w", encoding="utf-8", newline="") as f:
        if sample_rows:
            fields = list(sample_rows[0].keys())
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(sample_rows)
        else:
            f.write("")

    report = {
        "out_npz": str(out_npz),
        "n_frames_total": int(len(frame_keys)),
        "n_frames_ok": int(sum(1 for r in frame_rows if r["status"] == "OK")),
        "n_frames_skipped": int(sum(1 for r in frame_rows if r["status"] != "OK")),
        "skip_reasons": dict(skip_reasons),
        "n_samples": int(target_in.shape[0]),
        "shape_target_in": [int(x) for x in target_in.shape],
        "shape_ref_in": [int(x) for x in ref_in.shape],
        "shape_labels": [int(x) for x in labels.shape],
        "chips": sorted(set(trace_chip_id)),
        "slice_hw": [int(args.slice_h), int(args.slice_w)],
        "mode": "prepare_style_pairing_from_gas_boxes",
    }
    (out_dir / "build_report_prepare_style.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"frame_status_csv: {frame_csv}")
    print(f"sample_index_csv: {sample_csv}")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build Stage2 NPZ from GAS manifest with prepare_training_data pairing logic.")
    p.add_argument("--manifest-csv", type=str, required=True)
    p.add_argument("--raw-root", type=str, default="data/stage2_correction/microfluidics_v2/raw")
    p.add_argument("--yolo-root", type=str, default="data/stage1_detection/yolo_dataset_v1")
    p.add_argument("--processed-root", type=str, default="data/processed")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--out-npz", type=str, required=True)
    p.add_argument("--chips", nargs="*", default=[])
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--slice-h", type=int, default=96)
    p.add_argument("--slice-w", type=int, default=96)
    p.add_argument("--blank-class-id", type=int, default=0)
    p.add_argument("--pitch-trim-low-ratio", type=float, default=0.20)
    p.add_argument("--crop-margin-scale", type=float, default=1.15)
    p.add_argument("--crop-side-min-ratio", type=float, default=0.55)
    p.add_argument("--crop-side-max-ratio", type=float, default=1.35)
    p.add_argument("--matching-thr-norm", type=float, default=1.10)
    p.add_argument("--enforce-blank-anchor", action="store_true", default=True)
    p.add_argument("--ref-perp-thr-ratio", type=float, default=0.35)
    p.add_argument("--ref-ring-inner-ratio", type=float, default=0.25)
    p.add_argument("--ref-ring-outer-ratio", type=float, default=0.48)
    p.add_argument("--ref-intensity-margin", type=float, default=0.0)
    p.add_argument("--ref-weak-delta-tol", type=float, default=0.03)
    p.add_argument("--max-vis-per-chip", type=int, default=4)
    return p


if __name__ == "__main__":
    build(_parser().parse_args())
