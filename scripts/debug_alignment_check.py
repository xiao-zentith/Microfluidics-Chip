#!/usr/bin/env python3
"""Stage1-lite alignment audit: centers <-> crop boxes <-> slices index contract.

Input:
  <stage1_run_dir>/stage1_metadata.json
  <stage1_run_dir>/chamber_slices.npz
  raw image from metadata.raw_image_path (fallback: aligned.png)

Output (default: <stage1_run_dir>/alignment_check):
  - overlay.png
  - alignment_report.json
  - alignment_report.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

import cv2
import numpy as np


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
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _estimate_pitch(centers: np.ndarray) -> float:
    if centers.shape[0] < 2:
        return float("nan")
    dmat = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    np.fill_diagonal(dmat, np.inf)
    nn = np.min(dmat, axis=1)
    nn = nn[np.isfinite(nn)]
    if nn.size == 0:
        return float("nan")
    return float(np.median(nn))


def _load_raw_image(run_dir: Path, meta: Dict[str, Any]) -> np.ndarray:
    candidates: List[Path] = []
    raw = meta.get("raw_image_path")
    if isinstance(raw, str) and raw.strip():
        candidates.append(Path(raw).expanduser())
    candidates.extend([run_dir / "raw.png", run_dir / "aligned.png"])

    for p in candidates:
        if p.exists():
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None:
                return img
    raise RuntimeError(f"Cannot load raw/aligned image for {run_dir}")


def _draw_overlay(img: np.ndarray, centers: np.ndarray, boxes: np.ndarray, out_path: Path) -> None:
    vis = img.copy()
    for i in range(min(12, centers.shape[0], boxes.shape[0])):
        cx, cy = centers[i]
        x1, y1, x2, y2 = boxes[i]
        cv2.rectangle(
            vis,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.circle(vis, (int(round(cx)), int(round(cy))), 3, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(
            vis,
            str(i),
            (int(round(cx)) + 4, int(round(cy)) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(vis, "Legend:", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "Yellow box = slice_crop_bbox", (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "Red dot = slice_center", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "Green text = slice index", (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Stage1-lite alignment centers<->crop boxes")
    parser.add_argument("stage1_run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-dist-thr-px", type=float, default=10.0)
    parser.add_argument("--max-dist-thr-ratio", type=float, default=0.2)
    args = parser.parse_args()

    run_dir = args.stage1_run_dir.resolve()
    out_dir = args.output_dir.resolve() if args.output_dir is not None else (run_dir / "alignment_check")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = _read_json(run_dir / "stage1_metadata.json")
    if not meta:
        raise RuntimeError(f"Missing stage1_metadata.json in {run_dir}")

    centers_raw = meta.get("slice_centers_px")
    boxes_raw = meta.get("slice_crop_bboxes_px")
    if not isinstance(centers_raw, list) or len(centers_raw) < 12:
        raise RuntimeError("metadata.slice_centers_px missing or invalid")
    if not isinstance(boxes_raw, list) or len(boxes_raw) < 12:
        raise RuntimeError("metadata.slice_crop_bboxes_px missing or invalid")

    centers = np.asarray(centers_raw[:12], dtype=np.float32)
    boxes = np.asarray(boxes_raw[:12], dtype=np.float32)
    if centers.shape != (12, 2):
        raise RuntimeError(f"centers shape invalid: {centers.shape}")
    if boxes.shape != (12, 4):
        raise RuntimeError(f"boxes shape invalid: {boxes.shape}")

    npz_path = run_dir / "chamber_slices.npz"
    if not npz_path.exists():
        raise RuntimeError(f"Missing chamber_slices.npz in {run_dir}")
    with np.load(npz_path) as payload:
        slices = payload["slices"] if "slices" in payload else payload[payload.files[0]]
    if slices.ndim != 4:
        raise RuntimeError(f"Invalid slices shape: {slices.shape}")

    rows: List[Dict[str, Any]] = []
    dists: List[float] = []
    for i in range(12):
        cx, cy = [float(v) for v in centers[i]]
        x1, y1, x2, y2 = [float(v) for v in boxes[i]]
        bcx = 0.5 * (x1 + x2)
        bcy = 0.5 * (y1 + y2)
        dist = float(math.hypot(cx - bcx, cy - bcy))
        dists.append(dist)
        rows.append(
            {
                "index": int(i),
                "center_x": cx,
                "center_y": cy,
                "bbox_x1": x1,
                "bbox_y1": y1,
                "bbox_x2": x2,
                "bbox_y2": y2,
                "bbox_center_x": bcx,
                "bbox_center_y": bcy,
                "center_to_bbox_center_dist_px": dist,
            }
        )

    pitch = _estimate_pitch(centers)
    thr_px = float(args.max_dist_thr_px)
    if np.isfinite(pitch) and pitch > 0:
        thr_px = min(thr_px, float(args.max_dist_thr_ratio) * float(pitch))

    max_dist = float(np.max(dists))
    mean_dist = float(np.mean(dists))
    report = {
        "stage1_run_dir": str(run_dir),
        "slice_order": meta.get("slice_order"),
        "stage1_status": meta.get("stage1_status"),
        "skip_reason": meta.get("skip_reason"),
        "blank_index": meta.get("blank_index"),
        "n_slices": int(slices.shape[0]),
        "pitch_px": (None if not np.isfinite(pitch) else float(pitch)),
        "max_dist_px": max_dist,
        "mean_dist_px": mean_dist,
        "pass_threshold_px": float(thr_px),
        "alignment_pass": bool(max_dist <= thr_px),
        "rows": rows,
    }

    img = _load_raw_image(run_dir, meta)
    _draw_overlay(img=img, centers=centers, boxes=boxes, out_path=out_dir / "overlay.png")
    _write_json(out_dir / "alignment_report.json", report)
    _write_csv(out_dir / "alignment_report.csv", rows)

    print(json.dumps({
        "alignment_pass": report["alignment_pass"],
        "max_dist_px": report["max_dist_px"],
        "mean_dist_px": report["mean_dist_px"],
        "pass_threshold_px": report["pass_threshold_px"],
        "output_dir": str(out_dir),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
