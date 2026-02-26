"""
Stage1-lite pipeline: minimal controllable loop.

Mainline behavior:
- YOLO detection only
- strict n_det == 12 gate
- direct crop from detection boxes (no warp/template/topology)
- explicit metadata contract aligned to slice detection order
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from ..core.config import Stage1Config
from ..core.logger import get_logger
from ..core.types import ChamberDetection, Stage1Output, TransformParams
from ..stage1_detection.detector import ChamberDetector

logger = get_logger("pipelines.stage1_lite")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _safe_chip_id_from_path(image_path: Path, input_root: Optional[Path] = None) -> str:
    if input_root is not None:
        try:
            rel = image_path.resolve().relative_to(input_root.resolve())
            return "__".join(rel.with_suffix("").parts)
        except Exception:
            pass
    return image_path.stem


def _collect_images(input_dir: Path) -> List[Path]:
    images: List[Path] = []
    for p in sorted(input_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            images.append(p)
    return images


def _serialize_detections(detections: Sequence[ChamberDetection]) -> List[Dict[str, Any]]:
    payload: List[Dict[str, Any]] = []
    for det in detections:
        payload.append(
            {
                "bbox": [
                    int(det.bbox[0]),
                    int(det.bbox[1]),
                    int(det.bbox[2]),
                    int(det.bbox[3]),
                ],
                "center": [float(det.center[0]), float(det.center[1])],
                "class_id": int(det.class_id),
                "confidence": float(det.confidence),
            }
        )
    return payload


def _deduplicate_by_center(
    detections: Sequence[ChamberDetection],
    eps_px: float,
) -> List[ChamberDetection]:
    if eps_px <= 0 or len(detections) <= 1:
        return list(detections)

    kept: List[ChamberDetection] = []
    for det in sorted(detections, key=lambda d: float(d.confidence), reverse=True):
        c = np.asarray(det.center, dtype=np.float32)
        drop = False
        for k in kept:
            kc = np.asarray(k.center, dtype=np.float32)
            if float(np.linalg.norm(c - kc)) < float(eps_px):
                drop = True
                break
        if not drop:
            kept.append(det)
    return kept


def _sort_detection_order(
    detections: Sequence[ChamberDetection],
    order_policy: str,
) -> List[ChamberDetection]:
    policy = str(order_policy).strip().lower()
    if policy == "confidence_desc":
        return sorted(
            list(detections),
            key=lambda d: (float(d.confidence), float(d.center[1]), float(d.center[0])),
            reverse=True,
        )
    if policy == "model_order":
        return list(detections)
    raise ValueError(f"Unsupported detection_order policy: {order_policy}")


def _clamp_xyxy(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> Tuple[int, int, int, int]:
    xx1 = int(max(0, min(w - 1, math.floor(x1))))
    yy1 = int(max(0, min(h - 1, math.floor(y1))))
    xx2 = int(max(xx1 + 1, min(w, math.ceil(x2))))
    yy2 = int(max(yy1 + 1, min(h, math.ceil(y2))))
    return xx1, yy1, xx2, yy2


def _crop_and_resize(
    image: np.ndarray,
    bbox_xywh: Tuple[int, int, int, int],
    margin_ratio: float,
    out_hw: Tuple[int, int],
) -> Tuple[np.ndarray, Tuple[int, int, int, int], Tuple[float, float]]:
    h, w = image.shape[:2]
    x, y, bw, bh = [float(v) for v in bbox_xywh]
    mx = float(max(0.0, margin_ratio)) * bw
    my = float(max(0.0, margin_ratio)) * bh

    x1, y1 = x - mx, y - my
    x2, y2 = x + bw + mx, y + bh + my
    xx1, yy1, xx2, yy2 = _clamp_xyxy(x1, y1, x2, y2, w=w, h=h)

    crop = image[yy1:yy2, xx1:xx2]
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    if crop.shape[0] != out_h or crop.shape[1] != out_w:
        crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)

    center = (0.5 * float(xx1 + xx2), 0.5 * float(yy1 + yy2))
    return crop, (int(xx1), int(yy1), int(xx2), int(yy2)), center


def _select_blank_index(
    detections: Sequence[ChamberDetection],
    centers: Sequence[Tuple[float, float]],
    blank_class_id: int,
) -> Optional[int]:
    if len(detections) == 0:
        return None

    pts = np.asarray(centers, dtype=np.float32)
    if pts.shape != (len(detections), 2):
        pts = np.asarray([d.center for d in detections], dtype=np.float32)

    centroid = np.median(pts, axis=0)
    radii = np.linalg.norm(pts - centroid[None, :], axis=1)
    max_r = float(np.max(radii)) if radii.size else 1.0
    if max_r < 1e-6:
        max_r = 1.0

    candidates: List[Tuple[float, float, float, int]] = []
    for i, det in enumerate(detections):
        if int(det.class_id) != int(blank_class_id):
            continue
        conf = float(det.confidence)
        outer_bonus = float(radii[i] / max_r)
        score = conf + 0.05 * outer_bonus
        candidates.append((score, conf, outer_bonus, int(i)))

    if not candidates:
        return None

    candidates.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    return int(candidates[0][3])


def _draw_detection_overlay(
    image: np.ndarray,
    detections: Sequence[ChamberDetection],
    crop_bboxes: Sequence[Tuple[int, int, int, int]],
    blank_index: int,
) -> np.ndarray:
    vis = image.copy()
    for i, det in enumerate(detections):
        x, y, w, h = det.bbox
        x2, y2 = x + w, y + h
        det_color = (0, 200, 255)
        crop_color = (255, 180, 0)
        if i == int(blank_index):
            det_color = (30, 30, 255)
            crop_color = (60, 255, 60)

        cv2.rectangle(vis, (int(x), int(y)), (int(x2), int(y2)), det_color, 2, cv2.LINE_AA)
        if i < len(crop_bboxes):
            c = crop_bboxes[i]
            cv2.rectangle(vis, (int(c[0]), int(c[1])), (int(c[2]), int(c[3])), crop_color, 1, cv2.LINE_AA)

        label = f"{i}:cls{int(det.class_id)} {float(det.confidence):.2f}"
        cx, cy = int(round(float(det.center[0]))), int(round(float(det.center[1])))
        cv2.circle(vis, (cx, cy), 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(vis, label, (cx + 4, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, det_color, 1, cv2.LINE_AA)

    legend_y = 20
    cv2.putText(vis, "Legend:", (10, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "Orange box = YOLO bbox", (10, legend_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 200, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "Blue box = crop bbox", (10, legend_y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 180, 0), 1, cv2.LINE_AA)
    cv2.putText(vis, "Green box = BLANK crop", (10, legend_y + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 255, 60), 1, cv2.LINE_AA)
    return vis


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_stage1_output(
    chip_id: str,
    image_path: Path,
    detections: Sequence[ChamberDetection],
    stage1_status: str,
    skip_reason: Optional[str],
    slice_order: str,
    detection_order_policy: str,
    blank_index: Optional[int],
    slice_centers_px: Optional[List[Tuple[float, float]]],
    slice_crop_bboxes_px: Optional[List[Tuple[int, int, int, int]]],
    processing_time: float,
) -> Stage1Output:
    if slice_centers_px is not None and len(slice_centers_px) > 0:
        cen = np.asarray(slice_centers_px, dtype=np.float32)
        chip_centroid = (float(np.mean(cen[:, 0])), float(np.mean(cen[:, 1])))
    else:
        chip_centroid = (0.0, 0.0)

    transform = TransformParams(
        rotation_angle=0.0,
        scale_factor=1.0,
        chip_centroid=chip_centroid,
        blank_arm_index=-1,
        matrix=None,
    )

    return Stage1Output(
        chip_id=chip_id,
        aligned_image_path="aligned.png",
        chamber_slices_path="chamber_slices.npz",
        debug_vis_path="debug_visualization.png",
        transform_params=transform,
        num_chambers=int(len(detections)),
        processing_time=float(processing_time),
        has_gt_slices=False,
        slice_centers_px=slice_centers_px,
        slice_crop_bboxes_px=slice_crop_bboxes_px,
        slice_order=str(slice_order),
        blank_index=(int(blank_index) if blank_index is not None else None),
        detection_order_policy=str(detection_order_policy),
        detections=_serialize_detections(detections),
        raw_image_path=str(image_path.resolve()),
        stage1_status=str(stage1_status),
        skip_reason=(None if skip_reason is None else str(skip_reason)),
    )


def _run_stage1_lite_impl(
    detector: ChamberDetector,
    chip_id: str,
    raw_image_path: Path,
    output_dir: Path,
    config: Stage1Config,
    margin_ratio: float,
    detection_order_policy: str,
    dedup_center_eps_px: float,
    save_debug: bool,
) -> Stage1Output:
    start_time = time.time()
    run_dir = Path(output_dir) / chip_id
    run_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(raw_image_path))
    if image is None:
        out = _build_stage1_output(
            chip_id=chip_id,
            image_path=raw_image_path,
            detections=[],
            stage1_status="skip",
            skip_reason="raw_image_unreadable",
            slice_order="detection_order",
            detection_order_policy=detection_order_policy,
            blank_index=None,
            slice_centers_px=None,
            slice_crop_bboxes_px=None,
            processing_time=time.time() - start_time,
        )
        _save_json(run_dir / "stage1_metadata.json", out.model_dump())
        return out

    detections = detector.detect(image)
    detections = [d for d in detections if float(d.confidence) >= float(config.yolo.confidence_threshold)]
    detections = _deduplicate_by_center(detections, eps_px=float(max(0.0, dedup_center_eps_px)))
    detections = _sort_detection_order(detections, detection_order_policy)

    # Save aligned.png as raw image copy for debug compatibility.
    cv2.imwrite(str(run_dir / "aligned.png"), image)

    slice_h, slice_w = int(config.geometry.slice_size[0]), int(config.geometry.slice_size[1])
    if len(detections) != 12:
        np.savez_compressed(run_dir / "chamber_slices.npz", slices=np.zeros((0, slice_h, slice_w, 3), dtype=np.uint8))
        out = _build_stage1_output(
            chip_id=chip_id,
            image_path=raw_image_path,
            detections=detections,
            stage1_status="skip",
            skip_reason=f"n_det_not_12:{len(detections)}",
            slice_order="detection_order",
            detection_order_policy=detection_order_policy,
            blank_index=None,
            slice_centers_px=None,
            slice_crop_bboxes_px=None,
            processing_time=time.time() - start_time,
        )
        _save_json(run_dir / "stage1_metadata.json", out.model_dump())
        return out

    slices: List[np.ndarray] = []
    bboxes_xyxy: List[Tuple[int, int, int, int]] = []
    centers: List[Tuple[float, float]] = []
    for det in detections:
        crop, bbox_xyxy, ctr = _crop_and_resize(
            image=image,
            bbox_xywh=det.bbox,
            margin_ratio=float(margin_ratio),
            out_hw=(slice_h, slice_w),
        )
        slices.append(crop)
        bboxes_xyxy.append(bbox_xyxy)
        centers.append((float(ctr[0]), float(ctr[1])))

    blank_index = _select_blank_index(
        detections=detections,
        centers=centers,
        blank_class_id=int(config.yolo.class_id_blank),
    )

    slices_arr = np.asarray(slices, dtype=np.uint8)
    np.savez_compressed(run_dir / "chamber_slices.npz", slices=slices_arr)

    stage1_status = "pass"
    skip_reason = None
    if blank_index is None:
        stage1_status = "skip"
        skip_reason = "blank_missing_or_uncertain"
        blank_index = -1

    out = _build_stage1_output(
        chip_id=chip_id,
        image_path=raw_image_path,
        detections=detections,
        stage1_status=stage1_status,
        skip_reason=skip_reason,
        slice_order="detection_order",
        detection_order_policy=detection_order_policy,
        blank_index=blank_index,
        slice_centers_px=centers,
        slice_crop_bboxes_px=bboxes_xyxy,
        processing_time=time.time() - start_time,
    )

    _save_json(run_dir / "stage1_metadata.json", out.model_dump())

    if save_debug:
        vis = _draw_detection_overlay(
            image=image,
            detections=detections,
            crop_bboxes=bboxes_xyxy,
            blank_index=int(blank_index),
        )
        cv2.imwrite(str(run_dir / "debug_visualization.png"), vis)

    return out


def run_stage1_lite(
    chip_id: str,
    raw_image_path: Path,
    output_dir: Path,
    config: Stage1Config,
    margin_ratio: float = 0.15,
    detection_order_policy: str = "confidence_desc",
    dedup_center_eps_px: float = 8.0,
    save_debug: bool = True,
) -> Stage1Output:
    """Run Stage1-lite on a single image."""
    detector = ChamberDetector(config.yolo)
    return _run_stage1_lite_impl(
        detector=detector,
        chip_id=str(chip_id),
        raw_image_path=Path(raw_image_path),
        output_dir=Path(output_dir),
        config=config,
        margin_ratio=float(margin_ratio),
        detection_order_policy=str(detection_order_policy),
        dedup_center_eps_px=float(dedup_center_eps_px),
        save_debug=bool(save_debug),
    )


def run_stage1_lite_batch(
    input_dir: Path,
    output_dir: Path,
    config: Stage1Config,
    margin_ratio: float = 0.15,
    detection_order_policy: str = "confidence_desc",
    dedup_center_eps_px: float = 8.0,
    save_debug: bool = True,
    max_samples: int = 0,
) -> List[Stage1Output]:
    """Run Stage1-lite in batch mode with a shared YOLO model."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = _collect_images(input_dir)
    if int(max_samples) > 0:
        images = images[: int(max_samples)]

    detector = ChamberDetector(config.yolo)

    outputs: List[Stage1Output] = []
    for img_path in tqdm(images, desc="Stage1-lite"):
        chip_id = _safe_chip_id_from_path(img_path, input_root=input_dir)
        try:
            out = _run_stage1_lite_impl(
                detector=detector,
                chip_id=chip_id,
                raw_image_path=img_path,
                output_dir=output_dir,
                config=config,
                margin_ratio=float(margin_ratio),
                detection_order_policy=str(detection_order_policy),
                dedup_center_eps_px=float(dedup_center_eps_px),
                save_debug=bool(save_debug),
            )
            outputs.append(out)
        except Exception as exc:
            logger.error("[%s] stage1-lite failed: %s", chip_id, exc)
            continue

    logger.info("Stage1-lite batch complete: %d/%d", len(outputs), len(images))
    return outputs
