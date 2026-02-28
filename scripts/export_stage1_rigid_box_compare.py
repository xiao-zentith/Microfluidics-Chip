#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from build_golden_analysis_subset import (
        _assign_identities_geometry_no_template,
        _build_yolo_indexes,
        _load_yolo_entries,
        _match_raw_to_yolo,
        _transfer_bboxes,
    )
except Exception:  # pragma: no cover
    _assign_identities_geometry_no_template = None
    _build_yolo_indexes = None
    _load_yolo_entries = None
    _match_raw_to_yolo = None
    _transfer_bboxes = None


ARM_ORDER = ["reference", "reaction_arm_1", "reaction_arm_2", "reaction_arm_3"]
ARM_COLOR = {
    "reference": (240, 240, 240),
    "reaction_arm_1": (255, 165, 0),
    "reaction_arm_2": (255, 64, 64),
    "reaction_arm_3": (64, 220, 180),
}


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _read_manifest_rows(p: Path) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    with p.open("r", encoding="utf-8", newline="") as f:
        rr = csv.DictReader(f)
        for r in rr:
            d: Dict[str, object] = dict(r)
            if not d.get("frame_id"):
                d["frame_id"] = str(d.get("image_id", "")).replace(".jpg", "")
            for k in ["bbox_x", "bbox_y", "bbox_w", "bbox_h", "chamber_index_in_arm"]:
                try:
                    d[k] = int(float(str(d.get(k, "0") or "0")))
                except Exception:
                    d[k] = 0
            out.append(d)
    return out


def _read_frame_list_csv(p: Path) -> List[Tuple[str, str]]:
    rows = list(csv.DictReader(p.open("r", encoding="utf-8", newline="")))
    out: List[Tuple[str, str]] = []
    seen = set()
    for r in rows:
        chip = str(r.get("chip_id", "")).strip()
        frame = str(r.get("frame_id", "")).strip()
        status = str(r.get("status", "")).strip().upper()
        if not chip or not frame:
            continue
        if status and status != "OK":
            continue
        key = (chip, frame)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def _aff2to3(a: np.ndarray) -> np.ndarray:
    h = np.eye(3, dtype=np.float32)
    h[:2, :] = a.astype(np.float32)
    return h


def _load_stage1_matrix(stage1_meta_path: Path) -> np.ndarray:
    o = json.loads(stage1_meta_path.read_text(encoding="utf-8"))
    m = np.array(o["transform_params"]["matrix"], dtype=np.float32)
    if m.shape != (2, 3):
        raise ValueError(f"Invalid matrix shape in {stage1_meta_path}: {m.shape}")
    return m


def _transform_bbox_xywh(b: Tuple[int, int, int, int], h3: np.ndarray) -> Tuple[int, int, int, int]:
    x, y, w, h = b
    pts = np.array(
        [
            [x, y, 1.0],
            [x + w, y, 1.0],
            [x + w, y + h, 1.0],
            [x, y + h, 1.0],
        ],
        dtype=np.float32,
    )
    tp = (h3 @ pts.T).T
    xs = tp[:, 0]
    ys = tp[:, 1]
    x0 = int(np.floor(xs.min()))
    y0 = int(np.floor(ys.min()))
    x1 = int(np.ceil(xs.max()))
    y1 = int(np.ceil(ys.max()))
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def _clip_bbox(b: Tuple[int, int, int, int], w: int, h: int) -> Tuple[int, int, int, int]:
    x, y, bw, bh = b
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(w, x + bw)
    y1 = min(h, y + bh)
    if x1 <= x0 or y1 <= y0:
        return 0, 0, 1, 1
    return x0, y0, x1 - x0, y1 - y0


def _draw_boxes(img_bgr: np.ndarray, rows: List[Dict[str, object]], box_key_prefix: str = "") -> np.ndarray:
    out = img_bgr.copy()
    for r in rows:
        x = int(r[f"{box_key_prefix}bbox_x"])
        y = int(r[f"{box_key_prefix}bbox_y"])
        w = int(r[f"{box_key_prefix}bbox_w"])
        h = int(r[f"{box_key_prefix}bbox_h"])
        arm = str(r.get("arm_id", "unknown"))
        color = ARM_COLOR.get(arm, (128, 128, 128))
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
    return out


def _transform_box_xywh(b: Tuple[int, int, int, int], h3: np.ndarray) -> Tuple[int, int, int, int]:
    x, y, w, h = b
    pts = np.array(
        [
            [x, y, 1.0],
            [x + w, y, 1.0],
            [x + w, y + h, 1.0],
            [x, y + h, 1.0],
        ],
        dtype=np.float32,
    )
    tp = (h3 @ pts.T).T
    xs = tp[:, 0]
    ys = tp[:, 1]
    x0 = int(np.floor(xs.min()))
    y0 = int(np.floor(ys.min()))
    x1 = int(np.ceil(xs.max()))
    y1 = int(np.ceil(ys.max()))
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def _clip_box_xywh(b: Tuple[int, int, int, int], w: int, h: int) -> Tuple[int, int, int, int]:
    x, y, bw, bh = b
    x0 = max(0, min(w - 1, x))
    y0 = max(0, min(h - 1, y))
    x1 = max(0, min(w, x + bw))
    y1 = max(0, min(h, y + bh))
    if x1 <= x0 or y1 <= y0:
        return 0, 0, 1, 1
    return x0, y0, x1 - x0, y1 - y0


def _crop_around_boxes(img: np.ndarray, boxes: List[Tuple[int, int, int, int]], margin: int = 120) -> np.ndarray:
    if not boxes:
        return img
    h, w = img.shape[:2]
    xs = [b[0] for b in boxes]
    ys = [b[1] for b in boxes]
    x2s = [b[0] + b[2] for b in boxes]
    y2s = [b[1] + b[3] for b in boxes]
    x0 = max(0, min(xs) - margin)
    y0 = max(0, min(ys) - margin)
    x1 = min(w, max(x2s) + margin)
    y1 = min(h, max(y2s) + margin)
    if x1 <= x0 or y1 <= y0:
        return img
    return img[y0:y1, x0:x1]


def _crop(img: np.ndarray, b: Tuple[int, int, int, int], pad: int = 2) -> np.ndarray:
    x, y, w, h = b
    hh, ww = img.shape[:2]
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(ww, x + w + pad)
    y1 = min(hh, y + h + pad)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((16, 16, 3), dtype=np.uint8)
    return img[y0:y1, x0:x1]


def _save_overlay_panel(chip: str, frame: str, dirty_b: np.ndarray, gt_b: np.ndarray, out_path: Path) -> None:
    _ensure_dir(out_path.parent)
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    ax[0].imshow(_to_rgb(dirty_b))
    ax[0].set_title("dirty + GAS boxes")
    ax[0].axis("off")
    ax[1].imshow(_to_rgb(gt_b))
    ax[1].set_title("gt_raw + stage1-rigid mapped boxes")
    ax[1].axis("off")
    fig.suptitle(f"{chip}/{frame} | stage1 affine mapping (no ECC)", fontsize=11)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_identity_mosaic(chip: str, frame: str, rows: List[Dict[str, object]], dirty: np.ndarray, gt: np.ndarray, out_path: Path) -> None:
    _ensure_dir(out_path.parent)
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), constrained_layout=True)
    for ridx in range(3):
        for cidx, arm in enumerate(ARM_ORDER):
            ax = axes[ridx][cidx]
            rr = [r for r in rows if str(r.get("arm_id", "")) == arm and int(r.get("chamber_index_in_arm", 0) or 0) == ridx + 1]
            if rr:
                r = rr[0]
                bd = (int(r["bbox_x"]), int(r["bbox_y"]), int(r["bbox_w"]), int(r["bbox_h"]))
                bg = (int(r["gt_bbox_x"]), int(r["gt_bbox_y"]), int(r["gt_bbox_w"]), int(r["gt_bbox_h"]))
                d = _crop(dirty, bd)
                g = _crop(gt, bg)
                h = max(d.shape[0], g.shape[0])
                dpad = np.zeros((h, d.shape[1], 3), dtype=np.uint8)
                gpad = np.zeros((h, g.shape[1], 3), dtype=np.uint8)
                dpad[: d.shape[0], : d.shape[1]] = d
                gpad[: g.shape[0], : g.shape[1]] = g
                pair = np.concatenate([dpad, gpad], axis=1)
            else:
                pair = np.zeros((24, 48, 3), dtype=np.uint8)
            ax.imshow(_to_rgb(pair))
            ax.axis("off")
            if ridx == 0:
                ax.set_title(arm, fontsize=9)
            if cidx == 0:
                ax.set_ylabel(f"idx{ridx+1}", fontsize=9)
    fig.suptitle(f"{chip}/{frame} | dirty(left) vs gt(right) by arm+index", fontsize=11)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_focus_2x2_panel(
    chip: str,
    frame: str,
    out_path: Path,
    dirty_boxed: np.ndarray,
    dirty_boxes: List[Tuple[int, int, int, int]],
    dirty_aligned_boxed: np.ndarray,
    dirty_aligned_boxes: List[Tuple[int, int, int, int]],
    gt_boxed: np.ndarray,
    gt_boxes: List[Tuple[int, int, int, int]],
    gt_to_dirty_boxed: np.ndarray,
    gt_to_dirty_boxes: List[Tuple[int, int, int, int]],
    blank_rank_canonical: int,
) -> None:
    _ensure_dir(out_path.parent)
    fig, ax = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    ax[0][0].imshow(_to_rgb(_crop_around_boxes(dirty_boxed, dirty_boxes)))
    ax[0][0].set_title("dirty raw + boxes")
    ax[0][0].axis("off")
    ax[0][1].imshow(_to_rgb(_crop_around_boxes(dirty_aligned_boxed, dirty_aligned_boxes)))
    ax[0][1].set_title("dirty aligned + mapped boxes")
    ax[0][1].axis("off")
    ax[1][0].imshow(_to_rgb(_crop_around_boxes(gt_boxed, gt_boxes)))
    ax[1][0].set_title("gt raw + boxes")
    ax[1][0].axis("off")
    ax[1][1].imshow(_to_rgb(_crop_around_boxes(gt_to_dirty_boxed, gt_to_dirty_boxes)))
    ax[1][1].set_title("gt->dirty warped + mapped boxes")
    ax[1][1].axis("off")
    fig.suptitle(
        f"{chip}/{frame} | BLANK rank in canonical y: {blank_rank_canonical}/12",
        fontsize=11,
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _build_gt_bridge_identity_map(
    chip: str,
    raw_root: Path,
    yolo_entries: List[object],
    yolo_indexes: Dict[str, object],
    transform_priority: List[str],
) -> Tuple[Dict[Tuple[str, int], Dict[str, int]], Dict[str, str]]:
    """
    Returns:
      - map[(arm_id, chamber_index_in_arm)] -> gt bbox dict
      - metadata dict for audit
    """
    meta: Dict[str, str] = {
        "gt_bridge_match_method": "",
        "gt_bridge_match_uniqueness": "",
        "gt_bridge_transform_type": "",
        "gt_bridge_bbox_transfer_ok": "false",
        "gt_bridge_bucket": "",
    }
    out: Dict[Tuple[str, int], Dict[str, int]] = {}
    if _match_raw_to_yolo is None:
        meta["gt_bridge_bucket"] = "IMPORT_FAIL"
        return out, meta
    gt_path = raw_root / chip / "gt.jpg"
    if not gt_path.exists():
        meta["gt_bridge_bucket"] = "GT_MISSING"
        return out, meta

    rec = _match_raw_to_yolo(
        chip_id=chip,
        dirty_path=gt_path,
        entries=yolo_entries,
        indexes=yolo_indexes,
        chip_hint_mode="weak",
        allow_global_search=True,
        phash_max_dist_hi=2,
        phash_min_gap_hi=5,
        phash_max_dist_candidate=4,
        phash_min_gap_candidate=2,
        transform_priority=transform_priority,
    )
    meta["gt_bridge_match_method"] = str(rec.match_method)
    meta["gt_bridge_match_uniqueness"] = str(rec.match_uniqueness)
    meta["gt_bridge_transform_type"] = str(rec.transform_type)
    meta["gt_bridge_bbox_transfer_ok"] = "true" if bool(rec.bbox_transfer_ok) else "false"
    meta["gt_bridge_bucket"] = str(rec.bucket)

    if rec.matched_entry is None or not rec.bbox_transfer_ok:
        return out, meta

    gt_img = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
    if gt_img is None:
        meta["gt_bridge_bucket"] = "GT_READ_FAIL"
        return out, meta
    gh, gw = gt_img.shape[:2]
    boxes, _, ok, _ = _transfer_bboxes(rec.matched_entry, (gh, gw), transform_priority)
    if not ok or not boxes:
        return out, meta
    idents = _assign_identities_geometry_no_template(boxes, chip_id=chip, dirty_stem="gt")
    for b, ident in zip(boxes, idents):
        key = (str(ident["arm_id"]), int(ident["chamber_index_in_arm"]))
        out[key] = {
            "bbox_x": int(b["bbox_x"]),
            "bbox_y": int(b["bbox_y"]),
            "bbox_w": int(b["bbox_w"]),
            "bbox_h": int(b["bbox_h"]),
        }
    return out, meta


def _build_gt_yolo_processed_identity_map(processed_root: Path, chip: str) -> Tuple[Dict[Tuple[str, int], Dict[str, int]], Dict[str, str]]:
    """
    Use already-inferred Stage1 YOLO raw detections on gt image:
    data/processed/<chip>/gt/gt/yolo_raw_detections.json
    """
    meta: Dict[str, str] = {
        "gt_yolo_num_detections": "0",
        "gt_yolo_source": "",
        "gt_yolo_identity_status": "",
    }
    out: Dict[Tuple[str, int], Dict[str, int]] = {}
    if _assign_identities_geometry_no_template is None:
        meta["gt_yolo_identity_status"] = "IMPORT_FAIL"
        return out, meta
    jp = processed_root / chip / "gt" / "gt" / "yolo_raw_detections.json"
    if not jp.exists():
        meta["gt_yolo_identity_status"] = "JSON_MISSING"
        return out, meta
    try:
        o = json.loads(jp.read_text(encoding="utf-8"))
    except Exception:
        meta["gt_yolo_identity_status"] = "JSON_READ_FAIL"
        return out, meta
    dets = o.get("detections", [])
    boxes: List[Dict[str, int]] = []
    for d in dets:
        bb = d.get("bbox", [])
        if not isinstance(bb, list) or len(bb) != 4:
            continue
        # Format here is [x, y, w, h] (see 'center' field consistency),
        # not [x1, y1, x2, y2].
        bx, by, bw, bh = [int(float(v)) for v in bb]
        bw = int(max(1, bw))
        bh = int(max(1, bh))
        boxes.append(
            {
                "bbox_x": bx,
                "bbox_y": by,
                "bbox_w": bw,
                "bbox_h": bh,
                "class_id": int(d.get("class_id", -1)),
            }
        )
    meta["gt_yolo_num_detections"] = str(len(boxes))
    meta["gt_yolo_source"] = str(jp)
    if len(boxes) < 12:
        meta["gt_yolo_identity_status"] = "INSUFFICIENT_DETECTIONS"
        return out, meta
    # Keep top-12 by confidence if more than 12
    if len(dets) == len(boxes) and len(boxes) > 12:
        scored = []
        for b, d in zip(boxes, dets):
            scored.append((float(d.get("confidence", 0.0)), b))
        scored.sort(key=lambda z: z[0], reverse=True)
        boxes = [b for _, b in scored[:12]]
    elif len(boxes) > 12:
        boxes = boxes[:12]

    idents = _assign_identities_geometry_no_template(boxes, chip_id=chip, dirty_stem="gt")
    for b, ident in zip(boxes, idents):
        key = (str(ident["arm_id"]), int(ident["chamber_index_in_arm"]))
        out[key] = {
            "bbox_x": int(b["bbox_x"]),
            "bbox_y": int(b["bbox_y"]),
            "bbox_w": int(b["bbox_w"]),
            "bbox_h": int(b["bbox_h"]),
        }
    meta["gt_yolo_identity_status"] = "OK" if len(out) >= 8 else "PARTIAL"
    return out, meta


def run(args: argparse.Namespace) -> None:
    manifest_rows = _read_manifest_rows(Path(args.manifest_csv))
    frame_list = _read_frame_list_csv(Path(args.frames_csv))
    raw_root = Path(args.raw_root)
    processed_root = Path(args.processed_root)
    out_dir = Path(args.out_dir)
    overlay_dir = out_dir / "overlays_stage1_affine"
    mosaic_dir = out_dir / "identity_mosaics_stage1_affine"
    gt_to_dirty_dir = out_dir / "gt_to_dirty_stage1_affine"
    focus2x2_dir = out_dir / "focus_2x2_panels"
    _ensure_dir(overlay_dir)
    _ensure_dir(mosaic_dir)
    _ensure_dir(gt_to_dirty_dir)
    _ensure_dir(focus2x2_dir)

    yolo_entries: List[object] = []
    yolo_indexes: Dict[str, object] = {}
    if args.use_gt_bridge and _load_yolo_entries is not None:
        yolo_root = Path(args.yolo_root)
        if yolo_root.exists():
            yolo_entries = _load_yolo_entries(yolo_root)
            yolo_indexes = _build_yolo_indexes(yolo_entries)

    gt_bridge_cache: Dict[str, Tuple[Dict[Tuple[str, int], Dict[str, int]], Dict[str, str]]] = {}

    out_rows: List[Dict[str, object]] = []
    for chip, frame in frame_list:
        sub = [r for r in manifest_rows if str(r.get("chip_id", "")) == chip and str(r.get("frame_id", "")) == frame]
        if not sub:
            out_rows.append({"chip_id": chip, "frame_id": frame, "status": "MANIFEST_ROWS_MISSING"})
            continue
        dirty_path = raw_root / chip / f"{frame}.jpg"
        gt_path = raw_root / chip / "gt.jpg"
        md_path = processed_root / chip / "pred" / frame / "stage1_metadata.json"
        mg_path = processed_root / chip / "gt" / "gt" / "stage1_metadata.json"
        if not (dirty_path.exists() and gt_path.exists() and md_path.exists() and mg_path.exists()):
            out_rows.append({"chip_id": chip, "frame_id": frame, "status": "INPUT_MISSING"})
            continue
        dirty = cv2.imread(str(dirty_path), cv2.IMREAD_COLOR)
        gt = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
        if dirty is None or gt is None:
            out_rows.append({"chip_id": chip, "frame_id": frame, "status": "IMAGE_READ_FAIL"})
            continue
        try:
            md = _aff2to3(_load_stage1_matrix(md_path))
            mg = _aff2to3(_load_stage1_matrix(mg_path))
            mg_inv = np.linalg.inv(mg)
            h_map = mg_inv @ md  # dirty_raw -> gt_raw
            h_gt_to_dirty = np.linalg.inv(h_map)  # gt_raw -> dirty_raw
        except Exception:
            out_rows.append({"chip_id": chip, "frame_id": frame, "status": "MATRIX_FAIL"})
            continue

        gt_bridge_map: Dict[Tuple[str, int], Dict[str, int]] = {}
        gt_bridge_meta: Dict[str, str] = {}
        gt_yolo_map: Dict[Tuple[str, int], Dict[str, int]] = {}
        gt_yolo_meta: Dict[str, str] = {}
        if args.use_gt_bridge:
            if chip not in gt_bridge_cache:
                gt_bridge_cache[chip] = _build_gt_bridge_identity_map(
                    chip=chip,
                    raw_root=raw_root,
                    yolo_entries=yolo_entries,
                    yolo_indexes=yolo_indexes,
                    transform_priority=list(args.transform_priority),
                )
            gt_bridge_map, gt_bridge_meta = gt_bridge_cache[chip]
        if args.use_gt_yolo_processed:
            gt_yolo_map, gt_yolo_meta = _build_gt_yolo_processed_identity_map(processed_root=processed_root, chip=chip)

        # Source policy (as requested): annotation first, and only if unavailable use YOLO.
        use_bridge_source = len(gt_bridge_map) > 0
        use_yolo_source = (not use_bridge_source) and (len(gt_yolo_map) > 0)

        gh, gw = gt.shape[:2]
        n_gt_bridge_used = 0
        n_gt_yolo_used = 0
        n_gt_matrix_used = 0
        for r in sub:
            bd = (int(r["bbox_x"]), int(r["bbox_y"]), int(r["bbox_w"]), int(r["bbox_h"]))
            k = (str(r.get("arm_id", "")), int(r.get("chamber_index_in_arm", 0) or 0))
            gb = gt_bridge_map.get(k) if use_bridge_source else None
            if gb is not None:
                r["gt_bbox_x"] = int(gb["bbox_x"])
                r["gt_bbox_y"] = int(gb["bbox_y"])
                r["gt_bbox_w"] = int(gb["bbox_w"])
                r["gt_bbox_h"] = int(gb["bbox_h"])
                r["gt_bbox_source"] = "gt_bridge_annotation"
                n_gt_bridge_used += 1
            elif use_yolo_source and k in gt_yolo_map:
                gy = gt_yolo_map[k]
                r["gt_bbox_x"] = int(gy["bbox_x"])
                r["gt_bbox_y"] = int(gy["bbox_y"])
                r["gt_bbox_w"] = int(gy["bbox_w"])
                r["gt_bbox_h"] = int(gy["bbox_h"])
                r["gt_bbox_source"] = "gt_yolo_processed"
                n_gt_yolo_used += 1
            else:
                bg = _transform_bbox_xywh(bd, h_map)
                bg = _clip_bbox(bg, gw, gh)
                r["gt_bbox_x"], r["gt_bbox_y"], r["gt_bbox_w"], r["gt_bbox_h"] = bg
                r["gt_bbox_source"] = "matrix_mapped_from_dirty"
                n_gt_matrix_used += 1

        dirty_boxed = _draw_boxes(dirty, sub)
        gt_boxed = _draw_boxes(gt, sub, box_key_prefix="gt_")
        overlay_path = overlay_dir / f"{chip}_{frame}_overlay_stage1_affine.png"
        mosaic_path = mosaic_dir / f"{chip}_{frame}_mosaic_stage1_affine.png"
        _save_overlay_panel(chip, frame, dirty_boxed, gt_boxed, overlay_path)
        _save_identity_mosaic(chip, frame, sub, dirty, gt, mosaic_path)
        # Export GT rigid-warped into dirty raw coordinate for direct visual check.
        dh, dw = dirty.shape[:2]
        gt_to_dirty = cv2.warpAffine(
            gt,
            h_gt_to_dirty[:2, :].astype(np.float32),
            (dw, dh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        gt_to_dirty_path = gt_to_dirty_dir / f"{chip}_{frame}_gt_to_dirty_stage1_affine.png"
        cv2.imwrite(str(gt_to_dirty_path), gt_to_dirty)

        # Build mapped views for focus 2x2 panel.
        dh, dw = dirty.shape[:2]
        gh2, gw2 = gt.shape[:2]
        dirty_aligned = cv2.warpAffine(
            dirty,
            md[:2, :].astype(np.float32),
            (dw, dh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        # Transform boxes for aligned/warped views.
        dirty_aligned_boxes: List[Tuple[int, int, int, int]] = []
        gt_to_dirty_boxes: List[Tuple[int, int, int, int]] = []
        dirty_raw_boxes: List[Tuple[int, int, int, int]] = []
        gt_raw_boxes: List[Tuple[int, int, int, int]] = []
        for r in sub:
            bd = (int(r["bbox_x"]), int(r["bbox_y"]), int(r["bbox_w"]), int(r["bbox_h"]))
            bg = (int(r["gt_bbox_x"]), int(r["gt_bbox_y"]), int(r["gt_bbox_w"]), int(r["gt_bbox_h"]))
            dirty_raw_boxes.append(bd)
            gt_raw_boxes.append(bg)
            bad = _transform_box_xywh(bd, md)
            bad = _clip_box_xywh(bad, dw, dh)
            dirty_aligned_boxes.append(bad)
            bgd = _transform_box_xywh(bg, h_gt_to_dirty)
            bgd = _clip_box_xywh(bgd, dw, dh)
            gt_to_dirty_boxes.append(bgd)

        # Draw aligned / gt-to-dirty boxed images.
        dirty_aligned_boxed = dirty_aligned.copy()
        gt_to_dirty_boxed = gt_to_dirty.copy()
        # Use row order for color consistency.
        for r, bda, bgd in zip(sub, dirty_aligned_boxes, gt_to_dirty_boxes):
            arm = str(r.get("arm_id", "unknown"))
            c = ARM_COLOR.get(arm, (128, 128, 128))
            x, y, w0, h0 = bda
            cv2.rectangle(dirty_aligned_boxed, (x, y), (x + w0, y + h0), c, 2)
            x, y, w0, h0 = bgd
            cv2.rectangle(gt_to_dirty_boxed, (x, y), (x + w0, y + h0), c, 2)

        # BLANK rank in canonical from transformed dirty centers.
        centers = []
        blank_idx = -1
        for i, r in enumerate(sub):
            cx = float(r["bbox_x"]) + 0.5 * float(r["bbox_w"])
            cy = float(r["bbox_y"]) + 0.5 * float(r["bbox_h"])
            centers.append([cx, cy, 1.0])
            if int(r.get("class_id", -1)) == 0 and blank_idx < 0:
                blank_idx = i
        centers_arr = np.asarray(centers, dtype=np.float32)
        centers_can = (md @ centers_arr.T).T
        ys = centers_can[:, 1]
        blank_rank = 0
        if blank_idx >= 0:
            blank_rank = int(np.sum(ys < ys[blank_idx]) + 1)

        focus_path = focus2x2_dir / f"{chip}_{frame}_focus2x2.png"
        _save_focus_2x2_panel(
            chip=chip,
            frame=frame,
            out_path=focus_path,
            dirty_boxed=dirty_boxed,
            dirty_boxes=dirty_raw_boxes,
            dirty_aligned_boxed=dirty_aligned_boxed,
            dirty_aligned_boxes=dirty_aligned_boxes,
            gt_boxed=gt_boxed,
            gt_boxes=gt_raw_boxes,
            gt_to_dirty_boxed=gt_to_dirty_boxed,
            gt_to_dirty_boxes=gt_to_dirty_boxes,
            blank_rank_canonical=blank_rank,
        )
        out_rows.append(
            {
                "chip_id": chip,
                "frame_id": frame,
                "status": "OK",
                "overlay_path": str(overlay_path),
                "mosaic_path": str(mosaic_path),
                "gt_to_dirty_path": str(gt_to_dirty_path),
                "gt_boxes_bridge_used_count": int(n_gt_bridge_used),
                "gt_boxes_yolo_used_count": int(n_gt_yolo_used),
                "gt_boxes_matrix_used_count": int(n_gt_matrix_used),
                "gt_bridge_match_method": str(gt_bridge_meta.get("gt_bridge_match_method", "")),
                "gt_bridge_match_uniqueness": str(gt_bridge_meta.get("gt_bridge_match_uniqueness", "")),
                "gt_bridge_transform_type": str(gt_bridge_meta.get("gt_bridge_transform_type", "")),
                "gt_bridge_bbox_transfer_ok": str(gt_bridge_meta.get("gt_bridge_bbox_transfer_ok", "")),
                "gt_bridge_bucket": str(gt_bridge_meta.get("gt_bridge_bucket", "")),
                "gt_yolo_num_detections": str(gt_yolo_meta.get("gt_yolo_num_detections", "")),
                "gt_yolo_identity_status": str(gt_yolo_meta.get("gt_yolo_identity_status", "")),
                "gt_yolo_source": str(gt_yolo_meta.get("gt_yolo_source", "")),
                "focus2x2_path": str(focus_path),
                "blank_rank_canonical": int(blank_rank),
            }
        )

    out_csv = out_dir / "stage1_affine_compare_manifest.csv"
    cols = [
        "chip_id",
        "frame_id",
        "status",
        "overlay_path",
        "mosaic_path",
        "gt_to_dirty_path",
        "gt_boxes_bridge_used_count",
        "gt_boxes_yolo_used_count",
        "gt_boxes_matrix_used_count",
        "gt_bridge_match_method",
        "gt_bridge_match_uniqueness",
        "gt_bridge_transform_type",
        "gt_bridge_bbox_transfer_ok",
        "gt_bridge_bucket",
        "gt_yolo_num_detections",
        "gt_yolo_identity_status",
        "gt_yolo_source",
        "focus2x2_path",
        "blank_rank_canonical",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)
    ok = sum(1 for r in out_rows if r.get("status") == "OK")
    print({"n_frames": len(out_rows), "n_ok": ok, "n_fail": len(out_rows) - ok, "manifest": str(out_csv)})


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export dirty/gt boxed compares using Stage1 affine matrices (fast path).")
    p.add_argument("--manifest-csv", required=True)
    p.add_argument("--frames-csv", required=True, help="CSV with chip_id,frame_id,status")
    p.add_argument("--raw-root", default="data/stage2_correction/microfluidics_v2/raw")
    p.add_argument("--processed-root", default="data/processed")
    p.add_argument("--yolo-root", default="data/stage1_detection/yolo_dataset_v1")
    p.add_argument("--use-gt-bridge", action="store_true")
    p.add_argument("--use-gt-yolo-processed", action="store_true")
    p.add_argument("--transform-priority", nargs="+", default=["copy", "scale", "affine", "homography"])
    p.add_argument("--out-dir", required=True)
    return p


if __name__ == "__main__":
    run(_parser().parse_args())
