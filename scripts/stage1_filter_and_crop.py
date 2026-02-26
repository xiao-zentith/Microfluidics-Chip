#!/usr/bin/env python3
"""
Stage1 strict filter + stable crop slicer (no topology warp/fill/blank repair).

Design goals:
- Fail fast on geometric risk.
- Pass only reliable YOLO detections.
- Export deterministic 12-slice crops directly from raw image centers.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CHAMBER_ORDER_URDL: Tuple[str, ...] = (
    "U1", "U2", "U3",
    "R1", "R2", "R3",
    "D1", "D2", "D3",
    "L1", "L2", "L3",
)
ARM_NAMES_URDL: Tuple[str, ...] = ("U", "R", "D", "L")


@dataclass
class Detection:
    center: np.ndarray
    conf: float
    class_id: int
    bbox_xywh: Tuple[int, int, int, int]


@dataclass
class SampleItem:
    chip_id: str
    sample_id: str
    image_path: Path


class JsonDetectionIndex:
    """Index yolo_raw_detections.json-like files for fast lookup by image/sample."""

    def __init__(self) -> None:
        self.by_image_abs: Dict[str, Path] = {}
        self.by_chip_sample: Dict[Tuple[str, str], Path] = {}
        self.by_sample_unique: Dict[str, Optional[Path]] = {}

    @staticmethod
    def _norm_path(path: Path) -> str:
        try:
            return str(path.resolve())
        except Exception:
            return str(path)

    def add(self, json_path: Path, payload: Dict[str, Any]) -> None:
        raw_path = payload.get("raw_image_path")
        if isinstance(raw_path, str) and raw_path:
            p = Path(raw_path)
            if not p.is_absolute():
                p = (json_path.parent / p).resolve()
            self.by_image_abs[self._norm_path(p)] = json_path

        chip_id = str(payload.get("chip_id", "")).strip()
        sample_id = json_path.parent.name.strip()
        if not sample_id:
            sample_id = json_path.stem.strip()
        if chip_id and sample_id:
            self.by_chip_sample[(chip_id, sample_id)] = json_path

        if sample_id:
            prev = self.by_sample_unique.get(sample_id)
            if prev is None and sample_id in self.by_sample_unique:
                # already ambiguous
                return
            if prev is None and sample_id not in self.by_sample_unique:
                self.by_sample_unique[sample_id] = json_path
            elif prev is not None and prev != json_path:
                self.by_sample_unique[sample_id] = None

    @classmethod
    def build(cls, root: Path, json_glob: str) -> "JsonDetectionIndex":
        index = cls()
        for jp in sorted(root.rglob(json_glob)):
            if not jp.is_file():
                continue
            payload = _read_json(jp)
            if isinstance(payload, dict):
                index.add(jp, payload)
        return index

    def lookup(self, sample: SampleItem) -> Optional[Path]:
        k_img = self._norm_path(sample.image_path)
        if k_img in self.by_image_abs:
            return self.by_image_abs[k_img]
        k_cs = (sample.chip_id, sample.sample_id)
        if k_cs in self.by_chip_sample:
            return self.by_chip_sample[k_cs]
        cand = self.by_sample_unique.get(sample.sample_id)
        if isinstance(cand, Path):
            return cand
        return None


def _safe_float(v: Any, default: float = float("nan")) -> float:
    try:
        x = float(v)
        if np.isfinite(x):
            return x
    except Exception:
        pass
    return default


def _parse_bool_text(v: Any) -> bool:
    s = str(v).strip().lower()
    if s in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid bool value: {v}")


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


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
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


def _collect_samples(input_root: Optional[Path], input_list: Optional[Path]) -> List[SampleItem]:
    items: List[SampleItem] = []

    image_paths: List[Path] = []
    if input_list is not None:
        for line in input_list.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = Path(s)
            if p.exists() and p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                image_paths.append(p.resolve())
    if input_root is not None:
        for p in sorted(input_root.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                image_paths.append(p.resolve())

    seen: set[str] = set()
    uniq_paths: List[Path] = []
    for p in image_paths:
        k = str(p)
        if k not in seen:
            seen.add(k)
            uniq_paths.append(p)

    root_resolved = input_root.resolve() if input_root is not None else None
    for p in uniq_paths:
        sample_id = p.stem
        chip_id = p.parent.name
        if root_resolved is not None:
            try:
                rel = p.relative_to(root_resolved)
                if len(rel.parts) >= 2:
                    chip_id = rel.parts[0]
            except Exception:
                pass
        items.append(SampleItem(chip_id=str(chip_id), sample_id=str(sample_id), image_path=p))

    items.sort(key=lambda x: (x.chip_id, x.sample_id, str(x.image_path)))
    return items


def _parse_detections_from_payload(payload: Dict[str, Any]) -> List[Detection]:
    dets: List[Detection] = []
    raw = payload.get("detections", [])
    if not isinstance(raw, list):
        return dets
    for it in raw:
        if not isinstance(it, dict):
            continue
        center = it.get("center")
        if not (isinstance(center, (list, tuple)) and len(center) >= 2):
            continue
        cx = _safe_float(center[0])
        cy = _safe_float(center[1])
        if not (np.isfinite(cx) and np.isfinite(cy)):
            continue
        conf = _safe_float(it.get("confidence"), default=0.0)
        cls_id = int(_safe_float(it.get("class_id"), default=-1))
        bbox = it.get("bbox", [int(round(cx)), int(round(cy)), 1, 1])
        if not (isinstance(bbox, (list, tuple)) and len(bbox) >= 4):
            bbox = [int(round(cx)), int(round(cy)), 1, 1]
        b = tuple(int(round(_safe_float(v, 0.0))) for v in bbox[:4])
        dets.append(
            Detection(
                center=np.asarray([float(cx), float(cy)], dtype=np.float32),
                conf=float(max(0.0, conf)),
                class_id=cls_id,
                bbox_xywh=b,
            )
        )
    dets.sort(key=lambda d: float(d.conf), reverse=True)
    return dets


def _run_yolo(
    model: Any,
    image_path: Path,
    conf: float,
    iou: float,
    imgsz: int,
    max_det: int,
    device: str,
) -> Tuple[List[Detection], Dict[str, Any]]:
    preds = model.predict(
        source=str(image_path),
        conf=float(conf),
        iou=float(iou),
        imgsz=int(imgsz),
        max_det=int(max_det),
        device=device,
        verbose=False,
    )
    dets: List[Detection] = []
    payload_dets: List[Dict[str, Any]] = []

    if preds:
        r0 = preds[0]
        boxes = getattr(r0, "boxes", None)
        if boxes is not None:
            xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
            confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
            clss = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)
            for i in range(int(xyxy.shape[0])):
                x1, y1, x2, y2 = [float(v) for v in xyxy[i].tolist()]
                cx = float((x1 + x2) * 0.5)
                cy = float((y1 + y2) * 0.5)
                w = max(1.0, float(x2 - x1))
                h = max(1.0, float(y2 - y1))
                d = Detection(
                    center=np.asarray([cx, cy], dtype=np.float32),
                    conf=float(confs[i]),
                    class_id=int(clss[i]),
                    bbox_xywh=(int(round(x1)), int(round(y1)), int(round(w)), int(round(h))),
                )
                dets.append(d)
                payload_dets.append(
                    {
                        "bbox": [int(round(x1)), int(round(y1)), int(round(w)), int(round(h))],
                        "center": [float(cx), float(cy)],
                        "class_id": int(d.class_id),
                        "confidence": float(d.conf),
                    }
                )

    payload = {
        "chip_id": image_path.stem,
        "raw_image_path": str(image_path),
        "num_detections": int(len(payload_dets)),
        "detections": payload_dets,
    }
    return dets, payload


def _cluster_detections(detections: Sequence[Detection], eps: float) -> Tuple[List[Detection], List[Dict[str, Any]]]:
    n = len(detections)
    if n == 0:
        return [], []
    pts = np.asarray([d.center for d in detections], dtype=np.float32)
    confs = np.asarray([d.conf for d in detections], dtype=np.float32)

    visited = np.zeros((n,), dtype=bool)
    eps2 = float(eps) * float(eps)
    clusters_idx: List[List[int]] = []

    for i in range(n):
        if visited[i]:
            continue
        q = [int(i)]
        visited[i] = True
        members: List[int] = []
        while q:
            u = q.pop()
            members.append(u)
            diff = pts - pts[u]
            dist2 = np.sum(diff * diff, axis=1)
            neigh = np.where((~visited) & (dist2 < eps2))[0]
            for v in neigh.tolist():
                visited[v] = True
                q.append(int(v))
        members.sort()
        clusters_idx.append(members)

    merged: List[Detection] = []
    cluster_meta: List[Dict[str, Any]] = []
    for cid, members in enumerate(clusters_idx):
        m_pts = pts[np.asarray(members, dtype=np.int32)]
        m_conf = confs[np.asarray(members, dtype=np.int32)]
        w = np.clip(m_conf, 1e-6, None)
        w_sum = float(np.sum(w))
        if w_sum > 0:
            center = np.sum(m_pts * w[:, None], axis=0) / w_sum
        else:
            center = np.mean(m_pts, axis=0)
        best_local = int(np.argmax(m_conf))
        best_idx = int(members[best_local])
        best_det = detections[best_idx]

        merged.append(
            Detection(
                center=np.asarray(center, dtype=np.float32),
                conf=float(np.max(m_conf)),
                class_id=int(best_det.class_id),
                bbox_xywh=best_det.bbox_xywh,
            )
        )
        cluster_meta.append(
            {
                "cluster_id": int(cid),
                "members_idx": [int(x) for x in members],
                "cluster_size": int(len(members)),
                "merged_center": [float(center[0]), float(center[1])],
                "merged_conf": float(np.max(m_conf)),
            }
        )

    return merged, cluster_meta


def _estimate_pitch_and_shape(
    points: np.ndarray,
    nn_k: int,
    nn_low_ratio: float,
    nn_high_ratio: float,
) -> Dict[str, Any]:
    n = int(points.shape[0])
    if n < 3:
        return {
            "pitch_est": float("nan"),
            "r_ok": 0.0,
            "nn_stats": {},
            "d_knn_stats": {},
            "nn_values": [],
            "d_knn_values": [],
        }

    dmat = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2).astype(np.float32)
    np.fill_diagonal(dmat, np.inf)

    nn = np.min(dmat, axis=1)
    k = int(max(1, min(nn_k, n - 1)))
    d_knn: List[float] = []
    for i in range(n):
        row = np.sort(dmat[i])
        vals = row[:k]
        d_knn.extend([float(v) for v in vals if np.isfinite(v)])
    d_knn_arr = np.asarray(d_knn, dtype=np.float32)

    if d_knn_arr.size == 0:
        pitch_est = float("nan")
        filtered = d_knn_arr
        p10 = float("nan")
    else:
        p10 = float(np.percentile(d_knn_arr, 10))
        filtered = d_knn_arr[d_knn_arr >= p10]
        if filtered.size == 0:
            filtered = d_knn_arr
        pitch_est = float(np.median(filtered))

    if np.isfinite(pitch_est) and pitch_est > 0:
        lo = float(nn_low_ratio) * float(pitch_est)
        hi = float(nn_high_ratio) * float(pitch_est)
        r_ok = float(np.mean((nn >= lo) & (nn <= hi)))
    else:
        r_ok = 0.0

    def _stats(arr: np.ndarray) -> Dict[str, float]:
        if arr.size == 0:
            return {}
        return {
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "p05": float(np.percentile(arr, 5)),
            "p95": float(np.percentile(arr, 95)),
        }

    return {
        "pitch_est": float(pitch_est),
        "p10_cut": float(p10) if np.isfinite(p10) else None,
        "r_ok": float(r_ok),
        "nn_stats": _stats(nn),
        "d_knn_stats": _stats(filtered),
        "nn_values": [float(v) for v in nn.tolist()],
        "d_knn_values": [float(v) for v in filtered.tolist()],
    }


def _circular_abs_diff(a: float, b: float) -> float:
    return float(abs(math.atan2(math.sin(a - b), math.cos(a - b))))


def _rotate_list_to_start(values: Sequence[int], start_val: int) -> List[int]:
    vals = list(values)
    if start_val not in vals:
        return vals
    i = vals.index(start_val)
    return vals[i:] + vals[:i]


def _select_three_by_radius(indices: Sequence[int], points: np.ndarray, center: np.ndarray) -> List[int]:
    idxs = [int(i) for i in indices]
    if len(idxs) <= 3:
        rr = [float(np.linalg.norm(points[i] - center)) for i in idxs]
        return [x for _, x in sorted(zip(rr, idxs), key=lambda t: t[0])]

    best_combo: Optional[Tuple[float, List[int]]] = None
    for comb in itertools.combinations(idxs, 3):
        r = sorted(float(np.linalg.norm(points[i] - center)) for i in comb)
        d1 = r[1] - r[0]
        d2 = r[2] - r[1]
        score = abs(d1 - d2)
        chosen = sorted(list(comb), key=lambda i: float(np.linalg.norm(points[i] - center)))
        if best_combo is None or score < best_combo[0]:
            best_combo = (float(score), chosen)
    assert best_combo is not None
    return best_combo[1]


def _kmeans_arm_split(points: np.ndarray, center: np.ndarray, seed: int) -> Dict[str, Any]:
    v = points - center[None, :]
    angles = np.arctan2(v[:, 1], v[:, 0]).astype(np.float32)
    feats = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)

    cv2.setRNGSeed(int(seed))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 80, 1e-4)
    compactness, labels, centers = cv2.kmeans(
        feats,
        4,
        None,
        criteria,
        10,
        cv2.KMEANS_PP_CENTERS,
    )
    labels = labels.reshape(-1).astype(np.int32)

    arm_counts = [int(np.sum(labels == k)) for k in range(4)]
    arm_center_angles: List[Optional[float]] = []
    for k in range(4):
        idx = np.where(labels == k)[0]
        if idx.size == 0:
            arm_center_angles.append(None)
            continue
        vv = feats[idx]
        mean_v = np.mean(vv, axis=0)
        a = float(math.atan2(float(mean_v[1]), float(mean_v[0])))
        arm_center_angles.append(a)

    return {
        "labels": labels,
        "angles": angles,
        "compactness": float(compactness),
        "arm_counts": arm_counts,
        "arm_center_angles": arm_center_angles,
        "method": "kmeans_cos_sin",
    }


def _build_assignment(
    points: np.ndarray,
    labels: np.ndarray,
    arm_center_angles: Sequence[Optional[float]],
    strict_arm_split: bool,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    cluster_to_indices: Dict[int, List[int]] = {k: [] for k in range(4)}
    for i, lb in enumerate(labels.tolist()):
        cluster_to_indices[int(lb)].append(int(i))

    arm_counts = [int(len(cluster_to_indices[k])) for k in range(4)]
    if strict_arm_split and any(c != 3 for c in arm_counts):
        return None, "gate2_arm_cluster_fail"

    if min(arm_counts) < 2 or max(arm_counts) > 4:
        return None, "gate2_arm_cluster_fail"

    valid_clusters = [k for k, a in enumerate(arm_center_angles) if a is not None]
    if len(valid_clusters) != 4:
        return None, "gate2_arm_cluster_fail"

    angle_sorted = sorted(valid_clusters, key=lambda k: float(arm_center_angles[k]))
    # image coordinates: up is around -pi/2
    up_ref = -0.5 * math.pi
    u_cluster = min(
        valid_clusters,
        key=lambda k: _circular_abs_diff(float(arm_center_angles[k]), up_ref),
    )
    urdl_clusters = _rotate_list_to_start(angle_sorted, int(u_cluster))
    arm_name_to_cluster = {name: int(cid) for name, cid in zip(ARM_NAMES_URDL, urdl_clusters)}
    cluster_to_arm_name = {int(v): str(k) for k, v in arm_name_to_cluster.items()}
    canonical_arm_id_by_cluster = {int(cid): int(i) for i, cid in enumerate(angle_sorted)}

    center = np.mean(points, axis=0).astype(np.float32)
    chamber_to_idx: Dict[str, int] = {}
    point_assignments: List[Dict[str, Any]] = []

    for arm_name in ARM_NAMES_URDL:
        cid = int(arm_name_to_cluster[arm_name])
        idxs = list(cluster_to_indices[cid])
        if len(idxs) < 3:
            return None, "gate2_arm_cluster_fail"

        dropped: List[int] = []
        if len(idxs) > 3:
            if strict_arm_split:
                return None, "gate2_arm_cluster_fail"
            chosen = _select_three_by_radius(indices=idxs, points=points, center=center)
            dropped = [int(i) for i in idxs if int(i) not in set(chosen)]
            idxs = chosen

        rr = [float(np.linalg.norm(points[i] - center)) for i in idxs]
        idxs_sorted = [i for _, i in sorted(zip(rr, idxs), key=lambda t: t[0])]

        for rid, det_idx in enumerate(idxs_sorted, start=1):
            chamber_id = f"{arm_name}{rid}"
            chamber_to_idx[chamber_id] = int(det_idx)
            point_assignments.append(
                {
                    "det_index": int(det_idx),
                    "center": [float(points[det_idx, 0]), float(points[det_idx, 1])],
                    "provisional_arm": arm_name,
                    "provisional_arm_id": int(ARM_NAMES_URDL.index(arm_name)),
                    "canonical_arm_id": int(canonical_arm_id_by_cluster[cid]),
                    "radial_id": int(rid),
                    "chamber_id": chamber_id,
                    "cluster_id": int(cid),
                    "dropped_candidates": [int(x) for x in dropped],
                }
            )

    chamber_id_order = list(CHAMBER_ORDER_URDL)
    if any(cid not in chamber_to_idx for cid in chamber_id_order):
        return None, "gate2_arm_cluster_fail"

    ordered_det_indices = [int(chamber_to_idx[cid]) for cid in chamber_id_order]

    return {
        "chamber_id_order": chamber_id_order,
        "ordered_det_indices": ordered_det_indices,
        "point_assignments": point_assignments,
        "arm_order_angle_sorted": [int(x) for x in angle_sorted],
        "arm_order_provisional_urdl": [int(x) for x in urdl_clusters],
        "arm_name_to_cluster": {k: int(v) for k, v in arm_name_to_cluster.items()},
        "cluster_to_arm_name": {str(k): str(v) for k, v in cluster_to_arm_name.items()},
    }, None


def _crop_reflect(image: np.ndarray, center_xy: Sequence[float], radius: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    h, w = image.shape[:2]
    r = int(max(1, radius))
    cx = int(round(float(center_xy[0])))
    cy = int(round(float(center_xy[1])))

    x1 = cx - r
    y1 = cy - r
    x2 = cx + r
    y2 = cy + r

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

    xx1 = x1 + pad_l
    yy1 = y1 + pad_t
    xx2 = x2 + pad_l
    yy2 = y2 + pad_t
    patch = img[yy1:yy2, xx1:xx2]

    if patch.shape[0] != 2 * r or patch.shape[1] != 2 * r:
        # last resort: deterministic resize to expected size
        patch = cv2.resize(patch, (2 * r, 2 * r), interpolation=cv2.INTER_AREA)

    info = {
        "center_xy": [float(center_xy[0]), float(center_xy[1])],
        "bbox_raw_xyxy": [int(x1), int(y1), int(x2), int(y2)],
        "padding": [int(pad_l), int(pad_t), int(pad_r), int(pad_b)],
    }
    return patch, info


def _draw_overlay(
    image: np.ndarray,
    raw_centers: np.ndarray,
    dedup_centers: np.ndarray,
    chamber_id_order: Sequence[str],
    ordered_centers: np.ndarray,
    crop_radius: int,
) -> np.ndarray:
    vis = image.copy()

    for i in range(raw_centers.shape[0]):
        x, y = int(round(float(raw_centers[i, 0]))), int(round(float(raw_centers[i, 1])))
        cv2.circle(vis, (x, y), 2, (120, 120, 120), -1)

    arm_color = {
        "U": (255, 200, 0),
        "R": (0, 220, 255),
        "D": (0, 255, 120),
        "L": (255, 80, 180),
    }

    for i, cid in enumerate(chamber_id_order):
        x = int(round(float(ordered_centers[i, 0])))
        y = int(round(float(ordered_centers[i, 1])))
        arm = cid[0]
        col = arm_color.get(arm, (0, 255, 0))
        cv2.circle(vis, (x, y), 4, col, -1)
        cv2.rectangle(vis, (x - crop_radius, y - crop_radius), (x + crop_radius, y + crop_radius), col, 1)
        cv2.putText(vis, str(cid), (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    cv2.putText(
        vis,
        f"n_raw={raw_centers.shape[0]} n_dedup={dedup_centers.shape[0]} r={crop_radius}",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return vis


def _serialize_detections(detections: Sequence[Detection]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for d in detections:
        out.append(
            {
                "bbox": [int(d.bbox_xywh[0]), int(d.bbox_xywh[1]), int(d.bbox_xywh[2]), int(d.bbox_xywh[3])],
                "center": [float(d.center[0]), float(d.center[1])],
                "class_id": int(d.class_id),
                "confidence": float(d.conf),
            }
        )
    return out


def _sample_out_dir(output_root: Path, sample: SampleItem) -> Path:
    return output_root / sample.chip_id / sample.sample_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage1 strict filter + stable crop slicer (no topology repair).")
    parser.add_argument("--input-root", type=Path, default=None)
    parser.add_argument("--input-list", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, required=True)

    parser.add_argument("--yolo-weights", type=Path, default=None)
    parser.add_argument("--detections-root", type=Path, default=None)
    parser.add_argument("--detections-json-glob", type=str, default="**/yolo_raw_detections.json")

    parser.add_argument("--conf", type=float, default=0.03)
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--device", type=str, default="cpu")

    parser.add_argument("--dedup-eps", type=float, default=10.0)
    parser.add_argument("--pitch-min", type=float, default=20.0)
    parser.add_argument("--pitch-max", type=float, default=200.0)
    parser.add_argument("--nn-k", type=int, default=3)
    parser.add_argument("--nn-ok-ratio", type=float, default=0.85)
    parser.add_argument("--nn-low-ratio", type=float, default=0.5)
    parser.add_argument("--nn-high-ratio", type=float, default=1.8)

    parser.add_argument("--crop-radius-ratio", type=float, default=0.55)
    parser.add_argument("--crop-radius-min", type=int, default=12)
    parser.add_argument("--crop-radius-max", type=int, default=220)

    parser.add_argument("--strict-arm-split", type=_parse_bool_text, default=True)

    parser.add_argument("--max-samples", type=int, default=0, help="0 means all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.input_root is None and args.input_list is None:
        raise RuntimeError("At least one of --input-root / --input-list must be provided.")
    if args.yolo_weights is None and args.detections_root is None:
        raise RuntimeError("At least one of --yolo-weights / --detections-root must be provided.")

    np.random.seed(int(args.seed))
    cv2.setRNGSeed(int(args.seed))

    samples = _collect_samples(input_root=args.input_root, input_list=args.input_list)
    if args.max_samples and args.max_samples > 0:
        samples = samples[: int(args.max_samples)]
    if not samples:
        raise RuntimeError("No input images found.")

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    det_index: Optional[JsonDetectionIndex] = None
    if args.detections_root is not None:
        det_root = args.detections_root.resolve()
        if not det_root.exists():
            raise FileNotFoundError(f"detections_root not found: {det_root}")
        det_index = JsonDetectionIndex.build(det_root, json_glob=args.detections_json_glob)

    yolo_model = None
    if args.yolo_weights is not None:
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception as exc:
            raise RuntimeError("ultralytics is required for on-the-fly YOLO mode") from exc
        yolo_model = YOLO(str(args.yolo_weights.resolve()))

    pass_rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, Any]] = []
    fail_reason_count: Dict[str, int] = {}

    for idx, sample in enumerate(samples):
        img = cv2.imread(str(sample.image_path))
        out_dir = _sample_out_dir(output_root, sample)
        if out_dir.exists() and not args.overwrite:
            # still process; overwrite files but keep folder
            pass
        out_dir.mkdir(parents=True, exist_ok=True)

        fail_reason: Optional[str] = None
        gates: Dict[str, Any] = {}
        output_block: Dict[str, Any] = {}

        detections: List[Detection] = []
        yolo_payload: Dict[str, Any] = {}
        det_source = ""
        det_json_path: Optional[Path] = None

        if img is None:
            fail_reason = "image_read_fail"
            gates["gate0"] = {"n_raw": 0, "n_dedup": 0, "eps_used": float(args.dedup_eps), "pass": False}
            gates["gate1"] = {"pass": False}
            gates["gate2"] = {"pass": False, "mapping_method": "kmeans_cos_sin"}
        else:
            if det_index is not None:
                det_json_path = det_index.lookup(sample)
                if det_json_path is not None and det_json_path.exists():
                    yolo_payload = _read_json(det_json_path)
                    detections = _parse_detections_from_payload(yolo_payload)
                    det_source = "from_json"

            if not detections and yolo_model is not None:
                try:
                    detections, yolo_payload = _run_yolo(
                        model=yolo_model,
                        image_path=sample.image_path,
                        conf=float(args.conf),
                        iou=float(args.nms_iou),
                        imgsz=int(args.imgsz),
                        max_det=int(args.max_det),
                        device=str(args.device),
                    )
                    det_source = "on_the_fly_yolo"
                except Exception:
                    fail_reason = "yolo_infer_fail"

            if not detections and fail_reason is None:
                fail_reason = "yolo_json_missing"

        if yolo_payload:
            yolo_payload["chip_id"] = sample.sample_id
            yolo_payload["raw_image_path"] = str(sample.image_path)
            yolo_payload["num_detections"] = int(len(detections))
            yolo_payload["detections"] = _serialize_detections(detections)
            _write_json(out_dir / "yolo_raw_detections.json", yolo_payload)

        raw_centers = np.asarray([d.center for d in detections], dtype=np.float32) if detections else np.empty((0, 2), dtype=np.float32)

        dedup_dets: List[Detection] = []
        clusters: List[Dict[str, Any]] = []
        dedup_centers = np.empty((0, 2), dtype=np.float32)
        pitch_est = float("nan")
        r_ok = float("nan")
        arm_counts = [0, 0, 0, 0]

        chamber_id_order: List[str] = []
        ordered_centers = np.empty((0, 2), dtype=np.float32)
        ordered_det_indices: List[int] = []
        point_assignments: List[Dict[str, Any]] = []
        arm_order_angle_sorted: List[int] = []
        arm_order_provisional_urdl: List[int] = []

        crop_radius_px = 0
        slice_size_px = 0

        if fail_reason is None:
            dedup_dets, clusters = _cluster_detections(detections, eps=float(args.dedup_eps))
            dedup_centers = np.asarray([d.center for d in dedup_dets], dtype=np.float32) if dedup_dets else np.empty((0, 2), dtype=np.float32)

            gate0_pass = bool(dedup_centers.shape[0] == 12)
            gates["gate0"] = {
                "n_raw": int(raw_centers.shape[0]),
                "n_dedup": int(dedup_centers.shape[0]),
                "eps_used": float(args.dedup_eps),
                "clusters": clusters,
                "pass": bool(gate0_pass),
            }
            if not gate0_pass:
                fail_reason = "gate0_n12_fail"

        pitch_info: Dict[str, Any] = {}
        if fail_reason is None:
            pitch_info = _estimate_pitch_and_shape(
                points=dedup_centers,
                nn_k=int(args.nn_k),
                nn_low_ratio=float(args.nn_low_ratio),
                nn_high_ratio=float(args.nn_high_ratio),
            )
            pitch_est = _safe_float(pitch_info.get("pitch_est"))
            r_ok = _safe_float(pitch_info.get("r_ok"))
            pitch_range_ok = bool(np.isfinite(pitch_est) and float(args.pitch_min) <= pitch_est <= float(args.pitch_max))
            shape_ok = bool(np.isfinite(r_ok) and r_ok >= float(args.nn_ok_ratio))

            gates["gate1"] = {
                "pitch_est": None if not np.isfinite(pitch_est) else float(pitch_est),
                "pitch_range_ok": bool(pitch_range_ok),
                "pitch_min": float(args.pitch_min),
                "pitch_max": float(args.pitch_max),
                "r_ok": None if not np.isfinite(r_ok) else float(r_ok),
                "r_ok_thr": float(args.nn_ok_ratio),
                "nn_k": int(args.nn_k),
                "nn_low_ratio": float(args.nn_low_ratio),
                "nn_high_ratio": float(args.nn_high_ratio),
                "nn_stats": pitch_info.get("nn_stats", {}),
                "d_knn_stats": pitch_info.get("d_knn_stats", {}),
                "pass": bool(pitch_range_ok and shape_ok),
            }
            if not pitch_range_ok:
                fail_reason = "gate1_pitch_outlier"
            elif not shape_ok:
                fail_reason = "gate1_shape_nn_fail"
        else:
            gates.setdefault("gate1", {"pass": False})

        gate2_info: Dict[str, Any] = {}
        if fail_reason is None:
            center = np.mean(dedup_centers, axis=0).astype(np.float32)
            split = _kmeans_arm_split(points=dedup_centers, center=center, seed=int(args.seed) + idx)
            labels = np.asarray(split["labels"], dtype=np.int32)
            arm_counts = [int(x) for x in split["arm_counts"]]
            arm_center_angles = split["arm_center_angles"]

            split_ok = False
            if bool(args.strict_arm_split):
                split_ok = bool(all(c == 3 for c in arm_counts))
            else:
                split_ok = bool(min(arm_counts) >= 2 and max(arm_counts) <= 4)

            gates["gate2"] = {
                "arm_counts": arm_counts,
                "arm_split_ok": bool(split_ok),
                "strict_arm_split": bool(args.strict_arm_split),
                "arm_centers_angle": [None if a is None else float(a) for a in arm_center_angles],
                "mapping_method": "kmeans_cos_sin",
                "compactness": float(split.get("compactness", float("nan"))),
                "pass": bool(split_ok),
            }

            if not split_ok:
                fail_reason = "gate2_arm_cluster_fail"
            else:
                assign, assign_fail = _build_assignment(
                    points=dedup_centers,
                    labels=labels,
                    arm_center_angles=arm_center_angles,
                    strict_arm_split=bool(args.strict_arm_split),
                )
                if assign is None or assign_fail is not None:
                    fail_reason = "gate2_arm_cluster_fail"
                else:
                    chamber_id_order = list(assign["chamber_id_order"])
                    ordered_det_indices = [int(x) for x in assign["ordered_det_indices"]]
                    ordered_centers = dedup_centers[np.asarray(ordered_det_indices, dtype=np.int32)]
                    point_assignments = list(assign["point_assignments"])
                    arm_order_angle_sorted = [int(x) for x in assign["arm_order_angle_sorted"]]
                    arm_order_provisional_urdl = [int(x) for x in assign["arm_order_provisional_urdl"]]

                    gates["gate2"]["arm_order_angle_sorted"] = arm_order_angle_sorted
                    gates["gate2"]["arm_order_provisional_urdl"] = arm_order_provisional_urdl
                    gates["gate2"]["point_assignments"] = point_assignments

        else:
            gates.setdefault("gate2", {"pass": False, "mapping_method": "kmeans_cos_sin", "arm_counts": arm_counts})

        if fail_reason is None:
            crop_radius_px = int(round(float(args.crop_radius_ratio) * float(pitch_est)))
            crop_radius_px = int(max(int(args.crop_radius_min), min(int(args.crop_radius_max), crop_radius_px)))
            slice_size_px = int(2 * crop_radius_px)

            slices: List[np.ndarray] = []
            crop_windows: List[Dict[str, Any]] = []
            for i, cid in enumerate(chamber_id_order):
                patch, crop_info = _crop_reflect(img, ordered_centers[i], radius=crop_radius_px)
                slices.append(patch)
                crop_info["chamber_id"] = str(cid)
                crop_windows.append(crop_info)

            slices_arr = np.stack(slices, axis=0).astype(np.uint8)
            np.savez_compressed(
                out_dir / "chamber_slices.npz",
                slices=slices_arr,
                chamber_ids=np.asarray(chamber_id_order),
                centers_xy=np.asarray(ordered_centers, dtype=np.float32),
            )

            slices_dir = out_dir / "slices"
            slices_dir.mkdir(parents=True, exist_ok=True)
            for i, cid in enumerate(chamber_id_order):
                cv2.imwrite(str(slices_dir / f"{cid}.png"), slices_arr[i])

            # aligned.png: no warp, direct raw copy
            cv2.imwrite(str(out_dir / "aligned.png"), img)
            overlay = _draw_overlay(
                image=img,
                raw_centers=raw_centers,
                dedup_centers=dedup_centers,
                chamber_id_order=chamber_id_order,
                ordered_centers=ordered_centers,
                crop_radius=int(crop_radius_px),
            )
            cv2.imwrite(str(out_dir / "debug_overlay.png"), overlay)

            output_block = {
                "pass": True,
                "fail_reason": None,
                "chamber_id_order": chamber_id_order,
                "crop_radius_px": int(crop_radius_px),
                "crop_radius_ratio": float(args.crop_radius_ratio),
                "slice_size_px": int(slice_size_px),
                "crop_windows": crop_windows,
                "npz_path": str((out_dir / "chamber_slices.npz").resolve()),
                "slice_dir": str((out_dir / "slices").resolve()),
            }

            pass_rows.append(
                {
                    "chip_id": sample.chip_id,
                    "sample_id": sample.sample_id,
                    "image_path": str(sample.image_path),
                    "pitch_est": float(pitch_est),
                    "slice_dir": str((out_dir / "slices").resolve()),
                    "npz_path": str((out_dir / "chamber_slices.npz").resolve()),
                    "metadata_path": str((out_dir / "stage1_metadata.json").resolve()),
                    "crop_radius_px": int(crop_radius_px),
                    "crop_radius_ratio": float(args.crop_radius_ratio),
                    "slice_size_px": int(slice_size_px),
                    "n_raw": int(raw_centers.shape[0]),
                    "n_dedup": int(dedup_centers.shape[0]),
                    "arm_counts": json.dumps(arm_counts, ensure_ascii=False),
                }
            )

        else:
            if img is not None:
                if dedup_centers.size > 0:
                    ord_cent = dedup_centers
                    ord_ids = [f"P{i}" for i in range(int(dedup_centers.shape[0]))]
                    rr = int(max(8, round(float(args.crop_radius_ratio) * max(_safe_float(pitch_est, 20.0), 20.0))))
                    overlay = _draw_overlay(
                        image=img,
                        raw_centers=raw_centers,
                        dedup_centers=dedup_centers,
                        chamber_id_order=ord_ids,
                        ordered_centers=ord_cent,
                        crop_radius=rr,
                    )
                else:
                    overlay = img.copy()
                cv2.imwrite(str(out_dir / "debug_overlay.png"), overlay)

            gate_metrics = {
                "gate0": gates.get("gate0", {}),
                "gate1": gates.get("gate1", {}),
                "gate2": gates.get("gate2", {}),
            }
            fail_rows.append(
                {
                    "chip_id": sample.chip_id,
                    "sample_id": sample.sample_id,
                    "image_path": str(sample.image_path),
                    "fail_reason": str(fail_reason),
                    "gate_metrics": json.dumps(gate_metrics, ensure_ascii=False),
                    "n_raw": int(raw_centers.shape[0]),
                    "n_dedup": int(dedup_centers.shape[0]) if dedup_centers.size > 0 else 0,
                    "pitch_est": None if not np.isfinite(pitch_est) else float(pitch_est),
                    "r_ok": None if not np.isfinite(r_ok) else float(r_ok),
                    "arm_counts": json.dumps(arm_counts, ensure_ascii=False),
                }
            )
            fail_reason_count[str(fail_reason)] = int(fail_reason_count.get(str(fail_reason), 0) + 1)

            output_block = {
                "pass": False,
                "fail_reason": str(fail_reason),
                "chamber_id_order": [],
                "crop_radius_px": None,
                "crop_radius_ratio": float(args.crop_radius_ratio),
                "slice_size_px": None,
                "crop_windows": [],
                "npz_path": None,
                "slice_dir": None,
            }

        metadata = {
            "chip_id": sample.chip_id,
            "sample_id": sample.sample_id,
            "trace": {
                "image_path": str(sample.image_path),
                "chip_id": sample.chip_id,
                "sample_id": sample.sample_id,
                "detection_source": det_source,
                "detections_json_path": None if det_json_path is None else str(det_json_path.resolve()),
                "yolo_conf_thr": float(args.conf),
                "yolo_nms_iou": float(args.nms_iou),
                "dedup_centers": [[float(p[0]), float(p[1])] for p in dedup_centers.tolist()] if dedup_centers.size else [],
                "centers_raw": [[float(p[0]), float(p[1])] for p in raw_centers.tolist()] if raw_centers.size else [],
            },
            "gates": gates,
            "output": output_block,
            "blank": {
                "blank_valid": False,
                "blank_selected": None,
            },
        }
        _write_json(out_dir / "stage1_metadata.json", metadata)

    _write_csv(output_root / "stage1_pass.csv", pass_rows)
    _write_csv(output_root / "stage1_fail.csv", fail_rows)

    summary = {
        "n_total": int(len(samples)),
        "n_pass": int(len(pass_rows)),
        "n_fail": int(len(fail_rows)),
        "pass_rate": float(len(pass_rows) / len(samples)) if samples else float("nan"),
        "fail_reason_count": fail_reason_count,
        "output_root": str(output_root),
    }
    _write_json(output_root / "stage1_summary.json", summary)

    print(f"[INFO] total={summary['n_total']} pass={summary['n_pass']} fail={summary['n_fail']} pass_rate={summary['pass_rate']:.4f}")
    print(f"[INFO] stage1_pass.csv: {output_root / 'stage1_pass.csv'}")
    print(f"[INFO] stage1_fail.csv: {output_root / 'stage1_fail.csv'}")


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
