#!/usr/bin/env python3
"""
Stage1 strict gate by class distribution + blank-anchored GT alignment + paired slicing.

Pipeline (chip-internal):
1) YOLO detect on gt.jpg and sample image.
2) Gate must pass exactly: total=12, blank(class0)=1, lit(class1)=11.
3) Use blank as anchor, build lit correspondences via circular order search.
4) Fit similarity or homography (auto/forced), align sample to GT frame.
5) Crop paired chamber slices in GT chamber order.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class Detection:
    center: np.ndarray
    bbox_xywh: Tuple[int, int, int, int]
    class_id: int
    conf: float


def _safe_float(v: Any, default: float = float("nan")) -> float:
    try:
        x = float(v)
        if np.isfinite(x):
            return x
    except Exception:
        pass
    return default


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _collect_chip_dirs(raw_root: Path, chips_filter: Optional[Sequence[str]]) -> List[Path]:
    chips = sorted([p for p in raw_root.iterdir() if p.is_dir() and p.name.lower().startswith("chip")])
    if chips_filter:
        keep = {x.strip() for x in chips_filter if x.strip()}
        chips = [p for p in chips if p.name in keep]
    return chips


def _find_gt_image(chip_dir: Path) -> Optional[Path]:
    for p in sorted(chip_dir.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        if p.stem.lower() == "gt":
            return p
    return None


def _list_pred_images(chip_dir: Path, gt_path: Path, max_samples: int) -> List[Path]:
    imgs: List[Path] = []
    for p in sorted(chip_dir.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        if p.resolve() == gt_path.resolve():
            continue
        imgs.append(p)
    if max_samples > 0:
        imgs = imgs[:max_samples]
    return imgs


def _serialize_detections(dets: Sequence[Detection]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for d in dets:
        out.append(
            {
                "bbox": [int(d.bbox_xywh[0]), int(d.bbox_xywh[1]), int(d.bbox_xywh[2]), int(d.bbox_xywh[3])],
                "center": [float(d.center[0]), float(d.center[1])],
                "class_id": int(d.class_id),
                "confidence": float(d.conf),
            }
        )
    return out


def _draw_yolo_detections(img: np.ndarray, dets: Sequence[Detection], blank_class_id: int) -> np.ndarray:
    vis = img.copy()
    for d in dets:
        x, y, w, h = d.bbox_xywh
        x2, y2 = x + w, y + h
        color = (0, 0, 255) if int(d.class_id) == int(blank_class_id) else (0, 255, 0)
        cv2.rectangle(vis, (int(x), int(y)), (int(x2), int(y2)), color, 2)
        cx, cy = int(round(float(d.center[0]))), int(round(float(d.center[1])))
        cv2.circle(vis, (cx, cy), 3, (255, 255, 255), -1, cv2.LINE_AA)
        label = f"cls={int(d.class_id)} conf={float(d.conf):.3f}"
        cv2.putText(
            vis,
            label,
            (int(x), max(14, int(y) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return vis


def _run_yolo(
    model: Any,
    image_path: Path,
    conf: float,
    iou: float,
    imgsz: int,
    max_det: int,
    device: str,
) -> List[Detection]:
    preds = model.predict(
        source=str(image_path),
        conf=float(conf),
        iou=float(iou),
        imgsz=int(imgsz),
        max_det=int(max_det),
        device=str(device),
        verbose=False,
    )
    dets: List[Detection] = []
    if not preds:
        return dets

    r0 = preds[0]
    boxes = getattr(r0, "boxes", None)
    if boxes is None:
        return dets
    xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
    confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
    clss = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)

    for i in range(int(xyxy.shape[0])):
        x1, y1, x2, y2 = [float(v) for v in xyxy[i].tolist()]
        cx = float((x1 + x2) * 0.5)
        cy = float((y1 + y2) * 0.5)
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        dets.append(
            Detection(
                center=np.asarray([cx, cy], dtype=np.float32),
                bbox_xywh=(int(round(x1)), int(round(y1)), int(round(w)), int(round(h))),
                class_id=int(clss[i]),
                conf=float(confs[i]),
            )
        )
    dets.sort(key=lambda d: float(d.conf), reverse=True)
    return dets


def _gate_class_distribution(
    dets: Sequence[Detection],
    blank_class_id: int,
    lit_class_id: int,
) -> Dict[str, Any]:
    cls_hist: Dict[str, int] = {}
    for d in dets:
        k = str(int(d.class_id))
        cls_hist[k] = int(cls_hist.get(k, 0) + 1)
    n_total = int(len(dets))
    n_blank = int(sum(1 for d in dets if int(d.class_id) == int(blank_class_id)))
    n_lit = int(sum(1 for d in dets if int(d.class_id) == int(lit_class_id)))
    gate_pass = bool(n_total == 12 and n_blank == 1 and n_lit == 11)
    return {
        "pass": gate_pass,
        "n_total": n_total,
        "n_blank": n_blank,
        "n_lit": n_lit,
        "class_hist": cls_hist,
        "rule": "n_total==12 && n_blank==1 && n_lit==11",
    }


def _extract_blank_lit_indices(
    dets: Sequence[Detection],
    blank_class_id: int,
    lit_class_id: int,
) -> Tuple[Optional[int], List[int]]:
    blank_idx = None
    lit_indices: List[int] = []
    for i, d in enumerate(dets):
        cls_id = int(d.class_id)
        if cls_id == int(blank_class_id):
            if blank_idx is None:
                blank_idx = int(i)
        elif cls_id == int(lit_class_id):
            lit_indices.append(int(i))
    return blank_idx, lit_indices


def _sort_lit_by_angle(points: np.ndarray, blank_idx: int, lit_indices: Sequence[int]) -> List[int]:
    b = points[int(blank_idx)]
    vals: List[Tuple[float, int]] = []
    for i in lit_indices:
        p = points[int(i)]
        a = float(math.atan2(float(p[1] - b[1]), float(p[0] - b[0])))
        vals.append((a, int(i)))
    vals.sort(key=lambda t: t[0])
    return [int(i) for _, i in vals]


def _estimate_pitch(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 4 or pts.shape[1] != 2:
        return float("nan")
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(dmat, np.inf)
    nn = np.min(dmat, axis=1)
    nn = nn[np.isfinite(nn)]
    if nn.size == 0:
        return float("nan")
    return float(np.median(nn))


def _build_correspondence_candidates(
    pred_blank_idx: int,
    pred_lit_sorted: Sequence[int],
    gt_blank_idx: int,
    gt_lit_sorted: Sequence[int],
) -> List[Dict[str, Any]]:
    cands: List[Dict[str, Any]] = []
    n = len(gt_lit_sorted)
    if n != 11 or len(pred_lit_sorted) != 11:
        return cands
    for direction in (1, -1):
        for shift in range(n):
            src_idx = [int(pred_blank_idx)]
            dst_idx = [int(gt_blank_idx)]
            for k, pidx in enumerate(pred_lit_sorted):
                gk = (shift + direction * k) % n
                src_idx.append(int(pidx))
                dst_idx.append(int(gt_lit_sorted[gk]))
            cands.append(
                {
                    "shift": int(shift),
                    "direction": int(direction),
                    "src_pred_indices": src_idx,
                    "dst_gt_indices": dst_idx,
                }
            )
    return cands


def _apply_transform(points: np.ndarray, matrix: np.ndarray, model: str) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if model in {"similarity", "affine"}:
        M = np.asarray(matrix, dtype=np.float32)
        ones = np.ones((pts.shape[0], 1), dtype=np.float32)
        ph = np.hstack([pts, ones])
        return (M @ ph.T).T.astype(np.float32)
    H = np.asarray(matrix, dtype=np.float32)
    pts2 = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)
    return pts2.astype(np.float32)


def _fit_similarity(src: np.ndarray, dst: np.ndarray, ransac_thr: float) -> Dict[str, Any]:
    M, inliers = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=float(ransac_thr),
        maxIters=4000,
        confidence=0.999,
        refineIters=30,
    )
    if M is None:
        return {"valid": False, "model": "similarity"}
    proj = _apply_transform(src, M, "similarity")
    err = np.linalg.norm(proj - dst, axis=1)
    return {
        "valid": True,
        "model": "similarity",
        "matrix": M.astype(np.float32),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "max_error": float(np.max(err)),
        "mean_error": float(np.mean(err)),
        "inliers": int(np.sum(inliers)) if inliers is not None else int(src.shape[0]),
        "projected": proj,
    }


def _fit_homography(src: np.ndarray, dst: np.ndarray, ransac_thr: float) -> Dict[str, Any]:
    H, mask = cv2.findHomography(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=float(ransac_thr),
        maxIters=4000,
        confidence=0.999,
    )
    if H is None:
        return {"valid": False, "model": "homography"}
    proj = _apply_transform(src, H, "homography")
    err = np.linalg.norm(proj - dst, axis=1)
    return {
        "valid": True,
        "model": "homography",
        "matrix": H.astype(np.float32),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "max_error": float(np.max(err)),
        "mean_error": float(np.mean(err)),
        "inliers": int(np.sum(mask)) if mask is not None else int(src.shape[0]),
        "projected": proj,
    }


def _choose_transform_for_candidate(
    src: np.ndarray,
    dst: np.ndarray,
    transform_mode: str,
    homography_gain: float,
    ransac_thr: float,
) -> Dict[str, Any]:
    sim = _fit_similarity(src=src, dst=dst, ransac_thr=ransac_thr)
    hom = _fit_homography(src=src, dst=dst, ransac_thr=ransac_thr)

    if transform_mode == "similarity":
        chosen = sim
    elif transform_mode == "homography":
        chosen = hom
    else:
        if bool(hom.get("valid", False)) and (
            (not bool(sim.get("valid", False)))
            or (float(hom.get("rmse", float("inf"))) < float(homography_gain) * float(sim.get("rmse", float("inf"))))
        ):
            chosen = hom
        else:
            chosen = sim

    out = dict(chosen)
    out["sim_rmse"] = float(sim.get("rmse", float("inf")))
    out["homography_rmse"] = float(hom.get("rmse", float("inf")))
    out["sim_valid"] = bool(sim.get("valid", False))
    out["homography_valid"] = bool(hom.get("valid", False))
    return out


def _choose_best_alignment(
    pred_points: np.ndarray,
    gt_points: np.ndarray,
    pred_blank_idx: int,
    pred_lit_sorted: Sequence[int],
    gt_blank_idx: int,
    gt_lit_sorted: Sequence[int],
    transform_mode: str,
    homography_gain: float,
    ransac_thr: float,
) -> Optional[Dict[str, Any]]:
    candidates = _build_correspondence_candidates(
        pred_blank_idx=pred_blank_idx,
        pred_lit_sorted=pred_lit_sorted,
        gt_blank_idx=gt_blank_idx,
        gt_lit_sorted=gt_lit_sorted,
    )
    best: Optional[Dict[str, Any]] = None
    for cand in candidates:
        src_idx = np.asarray(cand["src_pred_indices"], dtype=np.int32)
        dst_idx = np.asarray(cand["dst_gt_indices"], dtype=np.int32)
        src = pred_points[src_idx]
        dst = gt_points[dst_idx]
        fit = _choose_transform_for_candidate(
            src=src,
            dst=dst,
            transform_mode=transform_mode,
            homography_gain=homography_gain,
            ransac_thr=ransac_thr,
        )
        if not bool(fit.get("valid", False)):
            continue
        trial = {
            "shift": int(cand["shift"]),
            "direction": int(cand["direction"]),
            "src_pred_indices": [int(x) for x in src_idx.tolist()],
            "dst_gt_indices": [int(x) for x in dst_idx.tolist()],
            "model": str(fit["model"]),
            "matrix": fit["matrix"],
            "rmse": float(fit["rmse"]),
            "max_error": float(fit["max_error"]),
            "mean_error": float(fit["mean_error"]),
            "inliers": int(fit["inliers"]),
            "projected_src_points": fit["projected"],
            "sim_rmse": float(fit["sim_rmse"]),
            "homography_rmse": float(fit["homography_rmse"]),
            "sim_valid": bool(fit["sim_valid"]),
            "homography_valid": bool(fit["homography_valid"]),
        }
        if best is None or float(trial["rmse"]) < float(best["rmse"]):
            best = trial
    return best


def _crop_reflect(image: np.ndarray, center_xy: Sequence[float], radius: int) -> np.ndarray:
    h, w = image.shape[:2]
    r = int(max(1, radius))
    cx = int(round(float(center_xy[0])))
    cy = int(round(float(center_xy[1])))
    x1, y1, x2, y2 = cx - r, cy - r, cx + r, cy + r
    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - w)
    pad_b = max(0, y2 - h)
    if pad_l or pad_t or pad_r or pad_b:
        img = cv2.copyMakeBorder(
            image,
            pad_t,
            pad_b,
            pad_l,
            pad_r,
            borderType=cv2.BORDER_REFLECT_101,
        )
    else:
        img = image
    xx1, yy1, xx2, yy2 = x1 + pad_l, y1 + pad_t, x2 + pad_l, y2 + pad_t
    patch = img[yy1:yy2, xx1:xx2]
    if patch.shape[0] != 2 * r or patch.shape[1] != 2 * r:
        patch = cv2.resize(patch, (2 * r, 2 * r), interpolation=cv2.INTER_AREA)
    return patch


def _draw_alignment_overlay(
    gt_img: np.ndarray,
    gt_points: np.ndarray,
    gt_order_indices: Sequence[int],
    projected_pred_points: np.ndarray,
    pred_indices_by_gt_order: Sequence[int],
    chamber_ids: Sequence[str],
    blank_gt_idx: int,
    crop_radius: int,
    model_name: str,
    rmse: float,
) -> np.ndarray:
    vis = gt_img.copy()
    gt_to_pred: Dict[int, int] = {}
    for k, gt_idx in enumerate(gt_order_indices):
        if k < len(pred_indices_by_gt_order):
            gt_to_pred[int(gt_idx)] = int(pred_indices_by_gt_order[k])

    for i, gt_idx in enumerate(gt_order_indices):
        p_gt = gt_points[int(gt_idx)]
        xg, yg = int(round(float(p_gt[0]))), int(round(float(p_gt[1])))
        pred_idx = gt_to_pred.get(int(gt_idx))
        if pred_idx is not None and 0 <= int(pred_idx) < projected_pred_points.shape[0]:
            p_pr = projected_pred_points[int(pred_idx)]
            xp, yp = int(round(float(p_pr[0]))), int(round(float(p_pr[1])))
            cv2.line(vis, (xp, yp), (xg, yg), (255, 0, 255), 1, cv2.LINE_AA)
            cv2.circle(vis, (xp, yp), 4, (0, 220, 255), 1, cv2.LINE_AA)
        col = (0, 255, 0)
        if int(gt_idx) == int(blank_gt_idx):
            col = (0, 0, 255)
            cv2.circle(vis, (xg, yg), 18, col, 2, cv2.LINE_AA)
            cv2.putText(vis, "BLANK", (xg - 25, yg - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2, cv2.LINE_AA)
        cv2.circle(vis, (xg, yg), 4, col, -1, cv2.LINE_AA)
        cv2.rectangle(vis, (xg - crop_radius, yg - crop_radius), (xg + crop_radius, yg + crop_radius), col, 1)
        cv2.putText(vis, str(chamber_ids[i]), (xg + 4, yg - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)

    cv2.putText(
        vis,
        f"model={model_name} rmse={rmse:.2f} px",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        "green=GT center, cyan=projected pred, magenta=match line",
        (8, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return vis


def _warp_image_to_gt(pred_img: np.ndarray, gt_hw: Tuple[int, int], matrix: np.ndarray, model_name: str) -> np.ndarray:
    gh, gw = int(gt_hw[0]), int(gt_hw[1])
    if model_name in {"similarity", "affine"}:
        M = np.asarray(matrix, dtype=np.float32)
        return cv2.warpAffine(
            pred_img,
            M,
            (gw, gh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
    H = np.asarray(matrix, dtype=np.float32)
    return cv2.warpPerspective(
        pred_img,
        H,
        (gw, gh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def _prepare_gt_reference(
    *,
    chip_id: str,
    gt_path: Path,
    out_chip_root: Path,
    model: Any,
    conf: float,
    iou: float,
    imgsz: int,
    max_det: int,
    device: str,
    blank_class_id: int,
    lit_class_id: int,
) -> Dict[str, Any]:
    gt_dir = out_chip_root / "_gt_ref"
    gt_dir.mkdir(parents=True, exist_ok=True)

    gt_img = cv2.imread(str(gt_path))
    if gt_img is None:
        return {
            "ok": False,
            "fail_reason": "gt_image_read_fail",
            "gt_dir": str(gt_dir),
        }

    dets = _run_yolo(
        model=model,
        image_path=gt_path,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        max_det=max_det,
        device=device,
    )
    gate = _gate_class_distribution(dets, blank_class_id=blank_class_id, lit_class_id=lit_class_id)

    cv2.imwrite(str(gt_dir / "raw.png"), gt_img)
    cv2.imwrite(str(gt_dir / "yolo_raw_detections.png"), _draw_yolo_detections(gt_img, dets, blank_class_id=blank_class_id))
    _write_json(
        gt_dir / "yolo_raw_detections.json",
        {
            "chip_id": chip_id,
            "sample_id": "gt",
            "raw_image_path": str(gt_path),
            "num_detections": int(len(dets)),
            "detections": _serialize_detections(dets),
            "gate": gate,
        },
    )

    if not bool(gate["pass"]):
        _write_json(
            gt_dir / "gt_reference.json",
            {
                "ok": False,
                "chip_id": chip_id,
                "gt_path": str(gt_path),
                "gate": gate,
                "fail_reason": "gt_gate_fail_class_distribution",
            },
        )
        return {
            "ok": False,
            "fail_reason": "gt_gate_fail_class_distribution",
            "gate": gate,
            "gt_dir": str(gt_dir),
        }

    points = np.asarray([d.center for d in dets], dtype=np.float32)
    blank_idx, lit_idx = _extract_blank_lit_indices(dets, blank_class_id=blank_class_id, lit_class_id=lit_class_id)
    if blank_idx is None or len(lit_idx) != 11:
        _write_json(
            gt_dir / "gt_reference.json",
            {
                "ok": False,
                "chip_id": chip_id,
                "gt_path": str(gt_path),
                "gate": gate,
                "fail_reason": "gt_blank_or_lit_indices_invalid",
            },
        )
        return {
            "ok": False,
            "fail_reason": "gt_blank_or_lit_indices_invalid",
            "gate": gate,
            "gt_dir": str(gt_dir),
        }

    lit_sorted = _sort_lit_by_angle(points=points, blank_idx=blank_idx, lit_indices=lit_idx)
    gt_order_indices = [int(blank_idx)] + [int(i) for i in lit_sorted]
    chamber_ids = ["BLANK"] + [f"LIT_{i + 1:02d}" for i in range(11)]
    pitch = _estimate_pitch(points)

    ref_payload = {
        "ok": True,
        "chip_id": chip_id,
        "gt_path": str(gt_path),
        "gate": gate,
        "blank_idx": int(blank_idx),
        "lit_sorted_indices": [int(i) for i in lit_sorted],
        "gt_order_indices": [int(i) for i in gt_order_indices],
        "chamber_ids": chamber_ids,
        "pitch_est": None if not np.isfinite(pitch) else float(pitch),
        "points_xy": [[float(p[0]), float(p[1])] for p in points.tolist()],
    }
    _write_json(gt_dir / "gt_reference.json", ref_payload)
    return {
        "ok": True,
        "gt_dir": str(gt_dir),
        "gt_img": gt_img,
        "points": points,
        "blank_idx": int(blank_idx),
        "lit_sorted": [int(i) for i in lit_sorted],
        "gt_order_indices": [int(i) for i in gt_order_indices],
        "chamber_ids": chamber_ids,
        "pitch_est": float(pitch),
        "gate": gate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Strict 11xclass1 + 1xclass0 gate, blank-anchored GT alignment, paired chamber slicing."
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--yolo-weights", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.03)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--max-det", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")

    parser.add_argument("--blank-class-id", type=int, default=0)
    parser.add_argument("--lit-class-id", type=int, default=1)
    parser.add_argument("--transform-mode", choices=["auto", "similarity", "homography"], default="auto")
    parser.add_argument("--homography-gain", type=float, default=0.95)
    parser.add_argument("--ransac-thr", type=float, default=8.0)

    parser.add_argument("--crop-radius-ratio", type=float, default=0.55)
    parser.add_argument("--crop-radius-min", type=int, default=12)
    parser.add_argument("--crop-radius-max", type=int, default=220)

    parser.add_argument("--chips", type=str, default="")
    parser.add_argument("--max-samples-per-chip", type=int, default=0, help="0 means all")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO  # type: ignore
    except Exception as exc:
        raise RuntimeError("ultralytics is required") from exc

    raw_root = args.raw_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    chips_filter = [x.strip() for x in args.chips.split(",") if x.strip()] if args.chips.strip() else None
    chip_dirs = _collect_chip_dirs(raw_root=raw_root, chips_filter=chips_filter)
    if not chip_dirs:
        raise RuntimeError(f"No chip dirs found under {raw_root}")

    model = YOLO(str(args.yolo_weights.resolve()))

    pass_rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, Any]] = []
    gt_rows: List[Dict[str, Any]] = []
    fail_reason_count: Dict[str, int] = {}

    for chip_dir in chip_dirs:
        chip_id = chip_dir.name
        out_chip = output_root / chip_id
        out_chip.mkdir(parents=True, exist_ok=True)

        gt_path = _find_gt_image(chip_dir)
        if gt_path is None:
            gt_rows.append(
                {
                    "chip_id": chip_id,
                    "gt_path": "",
                    "gt_ok": 0,
                    "fail_reason": "gt_not_found",
                }
            )
            for img_path in _list_pred_images(chip_dir=chip_dir, gt_path=chip_dir / "__none__.jpg", max_samples=args.max_samples_per_chip):
                fail_rows.append(
                    {
                        "chip_id": chip_id,
                        "sample_id": img_path.stem,
                        "image_path": str(img_path),
                        "fail_reason": "gt_not_found",
                    }
                )
                fail_reason_count["gt_not_found"] = int(fail_reason_count.get("gt_not_found", 0) + 1)
            continue

        gt_ref = _prepare_gt_reference(
            chip_id=chip_id,
            gt_path=gt_path,
            out_chip_root=out_chip,
            model=model,
            conf=float(args.conf),
            iou=float(args.iou),
            imgsz=int(args.imgsz),
            max_det=int(args.max_det),
            device=str(args.device),
            blank_class_id=int(args.blank_class_id),
            lit_class_id=int(args.lit_class_id),
        )
        gt_rows.append(
            {
                "chip_id": chip_id,
                "gt_path": str(gt_path),
                "gt_ok": int(bool(gt_ref.get("ok", False))),
                "fail_reason": str(gt_ref.get("fail_reason", "")),
                "n_det": int(gt_ref.get("gate", {}).get("n_total", -1)) if isinstance(gt_ref.get("gate"), dict) else -1,
                "n_blank": int(gt_ref.get("gate", {}).get("n_blank", -1)) if isinstance(gt_ref.get("gate"), dict) else -1,
                "n_lit": int(gt_ref.get("gate", {}).get("n_lit", -1)) if isinstance(gt_ref.get("gate"), dict) else -1,
            }
        )

        pred_imgs = _list_pred_images(chip_dir=chip_dir, gt_path=gt_path, max_samples=int(args.max_samples_per_chip))
        if not bool(gt_ref.get("ok", False)):
            for p in pred_imgs:
                fail_rows.append(
                    {
                        "chip_id": chip_id,
                        "sample_id": p.stem,
                        "image_path": str(p),
                        "fail_reason": "gt_gate_fail",
                    }
                )
                fail_reason_count["gt_gate_fail"] = int(fail_reason_count.get("gt_gate_fail", 0) + 1)
            continue

        gt_img = np.asarray(gt_ref["gt_img"])
        gt_points = np.asarray(gt_ref["points"], dtype=np.float32)
        gt_blank_idx = int(gt_ref["blank_idx"])
        gt_lit_sorted = [int(i) for i in gt_ref["lit_sorted"]]
        gt_order_indices = [int(i) for i in gt_ref["gt_order_indices"]]
        chamber_ids = [str(x) for x in gt_ref["chamber_ids"]]
        gt_pitch = _safe_float(gt_ref.get("pitch_est"))

        crop_radius = int(round(float(args.crop_radius_ratio) * (gt_pitch if np.isfinite(gt_pitch) else 40.0)))
        crop_radius = int(max(int(args.crop_radius_min), min(int(args.crop_radius_max), crop_radius)))
        slice_size = int(2 * crop_radius)

        for pred_path in pred_imgs:
            sample_id = pred_path.stem
            run_dir = out_chip / sample_id
            run_dir.mkdir(parents=True, exist_ok=True)

            pred_img = cv2.imread(str(pred_path))
            fail_reason = ""

            if pred_img is None:
                fail_reason = "image_read_fail"
                fail_rows.append(
                    {
                        "chip_id": chip_id,
                        "sample_id": sample_id,
                        "image_path": str(pred_path),
                        "fail_reason": fail_reason,
                    }
                )
                fail_reason_count[fail_reason] = int(fail_reason_count.get(fail_reason, 0) + 1)
                continue

            pred_dets = _run_yolo(
                model=model,
                image_path=pred_path,
                conf=float(args.conf),
                iou=float(args.iou),
                imgsz=int(args.imgsz),
                max_det=int(args.max_det),
                device=str(args.device),
            )
            pred_gate = _gate_class_distribution(
                pred_dets,
                blank_class_id=int(args.blank_class_id),
                lit_class_id=int(args.lit_class_id),
            )

            cv2.imwrite(str(run_dir / "raw.png"), pred_img)
            cv2.imwrite(str(run_dir / "yolo_raw_detections.png"), _draw_yolo_detections(pred_img, pred_dets, blank_class_id=int(args.blank_class_id)))
            _write_json(
                run_dir / "yolo_raw_detections.json",
                {
                    "chip_id": chip_id,
                    "sample_id": sample_id,
                    "raw_image_path": str(pred_path),
                    "num_detections": int(len(pred_dets)),
                    "detections": _serialize_detections(pred_dets),
                    "gate": pred_gate,
                },
            )

            if not bool(pred_gate["pass"]):
                fail_reason = "gate_fail_class_distribution"
                fail_rows.append(
                    {
                        "chip_id": chip_id,
                        "sample_id": sample_id,
                        "image_path": str(pred_path),
                        "fail_reason": fail_reason,
                        "n_det": int(pred_gate["n_total"]),
                        "n_blank": int(pred_gate["n_blank"]),
                        "n_lit": int(pred_gate["n_lit"]),
                        "class_hist": json.dumps(pred_gate["class_hist"], ensure_ascii=False),
                    }
                )
                fail_reason_count[fail_reason] = int(fail_reason_count.get(fail_reason, 0) + 1)
                _write_json(
                    run_dir / "stage1_metadata.json",
                    {
                        "chip_id": chip_id,
                        "sample_id": sample_id,
                        "image_path": str(pred_path),
                        "gate": pred_gate,
                        "output": {"pass": False, "fail_reason": fail_reason},
                    },
                )
                continue

            pred_points = np.asarray([d.center for d in pred_dets], dtype=np.float32)
            pred_blank_idx, pred_lit_idx = _extract_blank_lit_indices(
                pred_dets,
                blank_class_id=int(args.blank_class_id),
                lit_class_id=int(args.lit_class_id),
            )
            if pred_blank_idx is None or len(pred_lit_idx) != 11:
                fail_reason = "pred_blank_or_lit_indices_invalid"
                fail_rows.append(
                    {
                        "chip_id": chip_id,
                        "sample_id": sample_id,
                        "image_path": str(pred_path),
                        "fail_reason": fail_reason,
                    }
                )
                fail_reason_count[fail_reason] = int(fail_reason_count.get(fail_reason, 0) + 1)
                _write_json(
                    run_dir / "stage1_metadata.json",
                    {
                        "chip_id": chip_id,
                        "sample_id": sample_id,
                        "image_path": str(pred_path),
                        "gate": pred_gate,
                        "output": {"pass": False, "fail_reason": fail_reason},
                    },
                )
                continue

            pred_lit_sorted = _sort_lit_by_angle(points=pred_points, blank_idx=pred_blank_idx, lit_indices=pred_lit_idx)

            align = _choose_best_alignment(
                pred_points=pred_points,
                gt_points=gt_points,
                pred_blank_idx=int(pred_blank_idx),
                pred_lit_sorted=pred_lit_sorted,
                gt_blank_idx=int(gt_blank_idx),
                gt_lit_sorted=gt_lit_sorted,
                transform_mode=str(args.transform_mode),
                homography_gain=float(args.homography_gain),
                ransac_thr=float(args.ransac_thr),
            )
            if align is None:
                fail_reason = "transform_fit_failed"
                fail_rows.append(
                    {
                        "chip_id": chip_id,
                        "sample_id": sample_id,
                        "image_path": str(pred_path),
                        "fail_reason": fail_reason,
                    }
                )
                fail_reason_count[fail_reason] = int(fail_reason_count.get(fail_reason, 0) + 1)
                _write_json(
                    run_dir / "stage1_metadata.json",
                    {
                        "chip_id": chip_id,
                        "sample_id": sample_id,
                        "image_path": str(pred_path),
                        "gate": pred_gate,
                        "output": {"pass": False, "fail_reason": fail_reason},
                    },
                )
                continue

            model_name = str(align["model"])
            matrix = np.asarray(align["matrix"], dtype=np.float32)
            pred_projected = _apply_transform(pred_points, matrix, model_name)
            aligned_pred = _warp_image_to_gt(pred_img, gt_hw=gt_img.shape[:2], matrix=matrix, model_name=model_name)
            cv2.imwrite(str(run_dir / "aligned.png"), aligned_pred)

            pred_to_gt: Dict[int, int] = {}
            for pidx, gidx in zip(align["src_pred_indices"], align["dst_gt_indices"]):
                pred_to_gt[int(pidx)] = int(gidx)
            gt_to_pred: Dict[int, int] = {int(g): int(p) for p, g in pred_to_gt.items()}

            pred_indices_by_gt_order: List[int] = []
            mapping_ok = True
            for gidx in gt_order_indices:
                if int(gidx) not in gt_to_pred:
                    mapping_ok = False
                    break
                pred_indices_by_gt_order.append(int(gt_to_pred[int(gidx)]))
            if not mapping_ok:
                fail_reason = "mapping_incomplete"
                fail_rows.append(
                    {
                        "chip_id": chip_id,
                        "sample_id": sample_id,
                        "image_path": str(pred_path),
                        "fail_reason": fail_reason,
                    }
                )
                fail_reason_count[fail_reason] = int(fail_reason_count.get(fail_reason, 0) + 1)
                _write_json(
                    run_dir / "stage1_metadata.json",
                    {
                        "chip_id": chip_id,
                        "sample_id": sample_id,
                        "image_path": str(pred_path),
                        "gate": pred_gate,
                        "output": {"pass": False, "fail_reason": fail_reason},
                    },
                )
                continue

            pred_slices: List[np.ndarray] = []
            gt_slices: List[np.ndarray] = []
            slices_pred_dir = run_dir / "slices_pred"
            slices_gt_dir = run_dir / "slices_gt"
            slices_pred_dir.mkdir(parents=True, exist_ok=True)
            slices_gt_dir.mkdir(parents=True, exist_ok=True)

            for k, gidx in enumerate(gt_order_indices):
                c = gt_points[int(gidx)]
                pred_patch = _crop_reflect(aligned_pred, c, crop_radius)
                gt_patch = _crop_reflect(gt_img, c, crop_radius)
                pred_slices.append(pred_patch)
                gt_slices.append(gt_patch)
                cid = chamber_ids[k]
                cv2.imwrite(str(slices_pred_dir / f"{cid}.png"), pred_patch)
                cv2.imwrite(str(slices_gt_dir / f"{cid}.png"), gt_patch)

            pred_slices_arr = np.stack(pred_slices, axis=0).astype(np.uint8)
            gt_slices_arr = np.stack(gt_slices, axis=0).astype(np.uint8)

            np.savez_compressed(
                run_dir / "chamber_slices.npz",
                slices=pred_slices_arr,
                chamber_ids=np.asarray(chamber_ids),
                gt_order_indices=np.asarray(gt_order_indices, dtype=np.int32),
                pred_order_indices=np.asarray(pred_indices_by_gt_order, dtype=np.int32),
            )
            np.savez_compressed(run_dir / "gt_chamber_slices.npz", slices=gt_slices_arr, chamber_ids=np.asarray(chamber_ids))
            np.savez_compressed(
                run_dir / "paired_slices.npz",
                pred_slices=pred_slices_arr,
                gt_slices=gt_slices_arr,
                chamber_ids=np.asarray(chamber_ids),
                gt_order_indices=np.asarray(gt_order_indices, dtype=np.int32),
                pred_order_indices=np.asarray(pred_indices_by_gt_order, dtype=np.int32),
            )

            overlay = _draw_alignment_overlay(
                gt_img=gt_img,
                gt_points=gt_points,
                gt_order_indices=gt_order_indices,
                projected_pred_points=pred_projected,
                pred_indices_by_gt_order=pred_indices_by_gt_order,
                chamber_ids=chamber_ids,
                blank_gt_idx=int(gt_blank_idx),
                crop_radius=int(crop_radius),
                model_name=model_name,
                rmse=float(align["rmse"]),
            )
            cv2.imwrite(str(run_dir / "debug_overlay.png"), overlay)

            stage1_meta = {
                "chip_id": chip_id,
                "sample_id": sample_id,
                "image_path": str(pred_path),
                "gt_image_path": str(gt_path),
                "gate": {
                    "class_distribution": pred_gate,
                    "pass": True,
                },
                "transform": {
                    "mode_requested": str(args.transform_mode),
                    "model_chosen": model_name,
                    "matrix_pred_to_gt": matrix.tolist(),
                    "rmse_px": float(align["rmse"]),
                    "max_error_px": float(align["max_error"]),
                    "mean_error_px": float(align["mean_error"]),
                    "inliers": int(align["inliers"]),
                    "sim_rmse_px": float(align["sim_rmse"]),
                    "homography_rmse_px": float(align["homography_rmse"]),
                    "shift": int(align["shift"]),
                    "direction": int(align["direction"]),
                    "src_pred_indices": [int(x) for x in align["src_pred_indices"]],
                    "dst_gt_indices": [int(x) for x in align["dst_gt_indices"]],
                    "mapping_pred_to_gt": {str(k): int(v) for k, v in pred_to_gt.items()},
                    "mapping_gt_to_pred": {str(k): int(v) for k, v in gt_to_pred.items()},
                },
                "output": {
                    "pass": True,
                    "fail_reason": None,
                    "crop_radius_px": int(crop_radius),
                    "slice_size_px": int(slice_size),
                    "chamber_ids": list(chamber_ids),
                    "gt_order_indices": [int(x) for x in gt_order_indices],
                    "pred_order_indices": [int(x) for x in pred_indices_by_gt_order],
                    "aligned_path": str((run_dir / "aligned.png").resolve()),
                    "npz_path": str((run_dir / "chamber_slices.npz").resolve()),
                    "gt_npz_path": str((run_dir / "gt_chamber_slices.npz").resolve()),
                    "paired_npz_path": str((run_dir / "paired_slices.npz").resolve()),
                },
                "detections": {
                    "pred": _serialize_detections(pred_dets),
                    "gt": _serialize_detections(
                        [
                            Detection(
                                center=gt_points[i],
                                bbox_xywh=(0, 0, 1, 1),
                                class_id=(int(args.blank_class_id) if i == int(gt_blank_idx) else int(args.lit_class_id)),
                                conf=1.0,
                            )
                            for i in range(int(gt_points.shape[0]))
                        ]
                    ),
                },
            }
            _write_json(run_dir / "stage1_metadata.json", stage1_meta)

            pass_rows.append(
                {
                    "chip_id": chip_id,
                    "sample_id": sample_id,
                    "image_path": str(pred_path),
                    "gt_image_path": str(gt_path),
                    "transform_model": model_name,
                    "rmse_px": float(align["rmse"]),
                    "inliers": int(align["inliers"]),
                    "crop_radius_px": int(crop_radius),
                    "slice_size_px": int(slice_size),
                    "npz_path": str((run_dir / "chamber_slices.npz").resolve()),
                    "gt_npz_path": str((run_dir / "gt_chamber_slices.npz").resolve()),
                    "paired_npz_path": str((run_dir / "paired_slices.npz").resolve()),
                }
            )

    _write_csv(output_root / "pass.csv", pass_rows)
    _write_csv(output_root / "fail.csv", fail_rows)
    _write_csv(output_root / "gt_reference_summary.csv", gt_rows)

    summary = {
        "raw_root": str(raw_root),
        "output_root": str(output_root),
        "n_chips": int(len(chip_dirs)),
        "n_pass": int(len(pass_rows)),
        "n_fail": int(len(fail_rows)),
        "pass_rate": float(len(pass_rows) / (len(pass_rows) + len(fail_rows))) if (len(pass_rows) + len(fail_rows)) > 0 else float("nan"),
        "fail_reason_count": fail_reason_count,
        "config": {
            "weights": str(args.yolo_weights),
            "conf": float(args.conf),
            "iou": float(args.iou),
            "imgsz": int(args.imgsz),
            "max_det": int(args.max_det),
            "device": str(args.device),
            "blank_class_id": int(args.blank_class_id),
            "lit_class_id": int(args.lit_class_id),
            "transform_mode": str(args.transform_mode),
            "homography_gain": float(args.homography_gain),
            "ransac_thr": float(args.ransac_thr),
            "crop_radius_ratio": float(args.crop_radius_ratio),
            "crop_radius_min": int(args.crop_radius_min),
            "crop_radius_max": int(args.crop_radius_max),
        },
    }
    _write_json(output_root / "summary.json", summary)

    print(
        f"[INFO] chips={summary['n_chips']} pass={summary['n_pass']} fail={summary['n_fail']} "
        f"pass_rate={summary['pass_rate']:.4f}"
    )
    print(f"[INFO] pass.csv: {output_root / 'pass.csv'}")
    print(f"[INFO] fail.csv: {output_root / 'fail.csv'}")


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
