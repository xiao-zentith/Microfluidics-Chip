#!/usr/bin/env python3
"""
Debug center/bbox alignment for Stage1 outputs.

Input:
  <stage1_run_dir> containing:
    - stage1_metadata.json
    - chamber_slices.npz
    - aligned.png (required for aligned overlay)
    - optional raw image path in metadata or raw.png

Output:
  - debug_alignment_overlay_aligned.png
  - debug_alignment_overlay_raw.png (if raw projection available)
  - debug_alignment_report.json
  - debug_alignment_report.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None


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


def _to_points(v: Any, n_expected: int = 12) -> Optional[np.ndarray]:
    try:
        arr = np.asarray(v, dtype=np.float32)
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < n_expected:
        return None
    return arr[:n_expected]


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


def _extract_centers(meta: Dict[str, Any], run_dir: Path) -> Tuple[np.ndarray, str]:
    centers = _to_points(meta.get("slice_centers_px"))
    if centers is not None:
        return centers, "stage1_metadata.slice_centers_px"

    qm = meta.get("quality_metrics", {}) if isinstance(meta.get("quality_metrics"), dict) else {}
    for key in ("slice_centers_px", "slice_centers_aligned", "canonical_points", "projected_raw_points", "fitted_points_raw"):
        centers = _to_points(qm.get(key))
        if centers is not None:
            return centers, f"quality_metrics.{key}"

    dbg_geo = _read_json(run_dir / "debug_geometry_alignment.json")
    for key in ("slice_centers_px", "canonical_points", "projected_raw_points", "fitted_points_raw"):
        centers = _to_points(dbg_geo.get(key))
        if centers is not None:
            return centers, f"debug_geometry_alignment.{key}"

    raise RuntimeError("Cannot resolve slice centers from stage1 metadata/debug files")


def _extract_bboxes(
    meta: Dict[str, Any],
    centers: np.ndarray,
    img_hw: Tuple[int, int],
) -> Tuple[np.ndarray, str]:
    qm = meta.get("quality_metrics", {}) if isinstance(meta.get("quality_metrics"), dict) else {}
    for key in ("slice_crop_bboxes_px",):
        b = qm.get(key)
        if isinstance(b, list) and len(b) >= 12:
            try:
                arr = np.asarray(b[:12], dtype=np.float32)
                if arr.shape == (12, 4):
                    return arr, f"quality_metrics.{key}"
            except Exception:
                pass

    dbg_geo = _read_json(Path(meta.get("_run_dir", ".")) / "debug_geometry_alignment.json")
    b = dbg_geo.get("slice_crop_bboxes_px")
    if isinstance(b, list) and len(b) >= 12:
        try:
            arr = np.asarray(b[:12], dtype=np.float32)
            if arr.shape == (12, 4):
                return arr, "debug_geometry_alignment.slice_crop_bboxes_px"
        except Exception:
            pass

    crop_radius = qm.get("crop_radius_px")
    if crop_radius is None:
        crop_radius = meta.get("crop_radius_px")
    if crop_radius is None:
        crop_radius = 0.5 * min(img_hw[0], img_hw[1]) * 0.1
    r = float(crop_radius)
    h, w = int(img_hw[0]), int(img_hw[1])
    boxes: List[List[float]] = []
    for cx, cy in centers.tolist():
        x1 = max(0.0, float(cx) - r)
        y1 = max(0.0, float(cy) - r)
        x2 = min(float(w), float(cx) + r)
        y2 = min(float(h), float(cy) + r)
        boxes.append([x1, y1, x2, y2])
    return np.asarray(boxes, dtype=np.float32), "constructed_from_centers_and_radius"


def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    m = np.asarray(matrix, dtype=np.float32)
    if m.shape == (2, 3):
        return cv2.transform(pts, m).reshape(-1, 2)
    if m.shape == (3, 3):
        return cv2.perspectiveTransform(pts, m).reshape(-1, 2)
    raise ValueError(f"Unsupported transform matrix shape: {m.shape}")


def _inverse_matrix(matrix: np.ndarray) -> Optional[np.ndarray]:
    m = np.asarray(matrix, dtype=np.float32)
    if m.shape == (2, 3):
        m3 = np.vstack([m, np.asarray([0.0, 0.0, 1.0], dtype=np.float32)])
        inv = np.linalg.inv(m3)
        return inv
    if m.shape == (3, 3):
        return np.linalg.inv(m)
    return None


def _draw_overlay(
    image: np.ndarray,
    centers: np.ndarray,
    bboxes: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    vis = image.copy()
    for i in range(min(12, centers.shape[0], bboxes.shape[0])):
        cx, cy = centers[i]
        x1, y1, x2, y2 = bboxes[i]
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
            (int(round(cx)) + 5, int(round(cy)) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(vis, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Stage1 slice_centers_px alignment against crop bboxes.")
    parser.add_argument("stage1_run_dir", type=Path, help="Stage1 run directory.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: <stage1_run_dir>/alignment_check")
    parser.add_argument("--max-dist-thr-px", type=float, default=10.0, help="Absolute distance threshold.")
    parser.add_argument("--max-dist-thr-ratio", type=float, default=0.2, help="Relative threshold to pitch.")
    args = parser.parse_args()

    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required for alignment visualization script")

    run_dir = args.stage1_run_dir.resolve()
    out_dir = args.output_dir.resolve() if args.output_dir is not None else (run_dir / "alignment_check")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = _read_json(run_dir / "stage1_metadata.json")
    if not meta:
        raise RuntimeError(f"Missing stage1_metadata.json: {run_dir}")
    meta["_run_dir"] = str(run_dir)

    npz_path = run_dir / "chamber_slices.npz"
    if not npz_path.exists():
        raise RuntimeError(f"Missing chamber_slices.npz: {run_dir}")
    with np.load(npz_path) as payload:
        slices = payload["slices"] if "slices" in payload else payload[payload.files[0]]
    if slices.ndim != 4 or slices.shape[0] < 12:
        raise RuntimeError(f"Invalid slices shape: {slices.shape}")

    centers, centers_source = _extract_centers(meta, run_dir)

    aligned_path = run_dir / "aligned.png"
    aligned = cv2.imread(str(aligned_path))
    if aligned is None:
        raise RuntimeError(f"Missing aligned image: {aligned_path}")
    bboxes, bbox_source = _extract_bboxes(meta, centers=centers, img_hw=aligned.shape[:2])

    rows: List[Dict[str, Any]] = []
    dists: List[float] = []
    for i in range(12):
        cx, cy = float(centers[i, 0]), float(centers[i, 1])
        x1, y1, x2, y2 = [float(v) for v in bboxes[i].tolist()]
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
        thr_px = min(float(args.max_dist_thr_px), float(args.max_dist_thr_ratio) * float(pitch))

    max_dist = float(np.max(dists))
    mean_dist = float(np.mean(dists))
    pass_flag = bool(max_dist <= thr_px)

    _draw_overlay(
        image=aligned,
        centers=centers,
        bboxes=bboxes,
        out_path=out_dir / "debug_alignment_overlay_aligned.png",
        title=f"Aligned overlay | source={centers_source}",
    )

    # Optional raw overlay if raw image and transform inverse are available.
    raw_img = None
    raw_path = None
    for candidate in (
        Path(str(meta.get("image_path", ""))).expanduser(),
        run_dir / "raw.png",
    ):
        if str(candidate) and candidate.exists():
            tmp = cv2.imread(str(candidate))
            if tmp is not None:
                raw_img = tmp
                raw_path = candidate
                break

    dbg_geo = _read_json(run_dir / "debug_geometry_alignment.json")
    if raw_img is not None and dbg_geo:
        inv = None
        if isinstance(dbg_geo.get("inverse_transform_matrix_canonical_to_raw"), list):
            try:
                inv = np.asarray(dbg_geo["inverse_transform_matrix_canonical_to_raw"], dtype=np.float32)
            except Exception:
                inv = None
        if inv is None and isinstance(dbg_geo.get("transform_matrix_raw_to_canonical"), list):
            try:
                inv = _inverse_matrix(np.asarray(dbg_geo["transform_matrix_raw_to_canonical"], dtype=np.float32))
            except Exception:
                inv = None
        if inv is not None:
            try:
                centers_raw = _transform_points(centers, inv)
                # Use same box size as aligned visualization for quick audit.
                box_w = np.median(np.maximum(1.0, bboxes[:, 2] - bboxes[:, 0]))
                box_h = np.median(np.maximum(1.0, bboxes[:, 3] - bboxes[:, 1]))
                half_w = 0.5 * float(box_w)
                half_h = 0.5 * float(box_h)
                raw_boxes = []
                rh, rw = raw_img.shape[:2]
                for cx, cy in centers_raw.tolist():
                    raw_boxes.append(
                        [
                            max(0.0, float(cx) - half_w),
                            max(0.0, float(cy) - half_h),
                            min(float(rw), float(cx) + half_w),
                            min(float(rh), float(cy) + half_h),
                        ]
                    )
                _draw_overlay(
                    image=raw_img,
                    centers=centers_raw,
                    bboxes=np.asarray(raw_boxes, dtype=np.float32),
                    out_path=out_dir / "debug_alignment_overlay_raw.png",
                    title=f"Raw overlay | raw={raw_path.name}",
                )
            except Exception:
                pass

    report = {
        "stage1_run_dir": str(run_dir),
        "centers_source": str(centers_source),
        "bbox_source": str(bbox_source),
        "n_slices": int(slices.shape[0]),
        "pitch_px_est": None if not np.isfinite(pitch) else float(pitch),
        "max_dist_thr_px_used": float(thr_px),
        "center_to_bbox_center_dist_max_px": float(max_dist),
        "center_to_bbox_center_dist_mean_px": float(mean_dist),
        "alignment_pass": bool(pass_flag),
        "indices": rows,
    }
    _write_json(out_dir / "debug_alignment_report.json", report)
    _write_csv(out_dir / "debug_alignment_report.csv", rows)

    print(f"[INFO] run_dir={run_dir}")
    print(f"[INFO] centers_source={centers_source}, bbox_source={bbox_source}")
    print(f"[INFO] dist mean/max = {mean_dist:.3f}/{max_dist:.3f} px, thr={thr_px:.3f} px, pass={pass_flag}")
    print(f"[INFO] report json: {out_dir / 'debug_alignment_report.json'}")
    print(f"[INFO] report csv: {out_dir / 'debug_alignment_report.csv'}")


if __name__ == "__main__":
    main()
