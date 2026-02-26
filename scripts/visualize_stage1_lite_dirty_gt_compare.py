#!/usr/bin/env python3
"""Visualize dirty/gt slice correspondence from Stage1-lite runs.

Preferred mode (paired runs):
- dirty and gt each use their own Stage1-lite bboxes/centers/slices
- chamber correspondence is built by BLANK-anchored geometric IDs (A0R1..A3R3)

Legacy mode (explicit):
- transfer dirty bboxes onto gt image for quick bbox audit
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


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


def _load_stage1_run(run_dir: Path) -> Dict[str, Any]:
    meta = _read_json(run_dir / "stage1_metadata.json")
    if not meta:
        raise RuntimeError(f"Missing stage1_metadata.json: {run_dir}")

    npz_path = run_dir / "chamber_slices.npz"
    if not npz_path.exists():
        raise RuntimeError(f"Missing chamber_slices.npz: {run_dir}")
    with np.load(npz_path) as payload:
        slices = payload["slices"] if "slices" in payload else payload[payload.files[0]]

    centers = np.asarray(meta.get("slice_centers_px", []), dtype=np.float32)
    boxes = np.asarray(meta.get("slice_crop_bboxes_px", []), dtype=np.float32)
    blank_index = meta.get("blank_index", None)

    if slices.ndim != 4 or slices.shape[0] < 12:
        raise RuntimeError(f"Invalid slices shape in {run_dir}: {slices.shape}")
    if centers.shape != (12, 2):
        raise RuntimeError(f"Invalid slice_centers_px in {run_dir}: {centers.shape}")
    if boxes.shape != (12, 4):
        raise RuntimeError(f"Invalid slice_crop_bboxes_px in {run_dir}: {boxes.shape}")
    if blank_index is None:
        raise RuntimeError(f"blank_index missing in {run_dir}")

    blank = int(blank_index)
    if not (0 <= blank < 12):
        raise RuntimeError(f"blank_index out of range in {run_dir}: {blank}")

    raw_img = None
    raw_path = Path(str(meta.get("raw_image_path", "")))
    if raw_path.exists():
        raw_img = cv2.imread(str(raw_path), cv2.IMREAD_COLOR)
    if raw_img is None:
        raw_img = cv2.imread(str(run_dir / "aligned.png"), cv2.IMREAD_COLOR)
    if raw_img is None:
        raise RuntimeError(f"Cannot read raw/aligned image: {run_dir}")

    return {
        "run_dir": run_dir,
        "meta": meta,
        "slices": slices[:12],
        "centers": centers,
        "boxes": boxes,
        "blank_index": blank,
        "raw_img": raw_img,
    }


def _wrap_pi(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def _rotate_start(lst: Sequence[int], start_val: int) -> List[int]:
    vals = list(lst)
    if start_val not in vals:
        return vals
    i = vals.index(start_val)
    return vals[i:] + vals[:i]


def _build_structural_ids(
    centers: np.ndarray,
    blank_index: int,
    reverse_nonblank: bool = False,
) -> Dict[str, Any]:
    c = np.median(centers, axis=0)
    vec = centers - c[None, :]
    radii = np.linalg.norm(vec, axis=1)
    r_med = float(np.median(radii)) if radii.size else 1.0
    if r_med < 1e-6:
        r_med = 1.0

    ang = np.arctan2(vec[:, 1], vec[:, 0]).astype(np.float32)
    feats = np.stack([np.cos(ang), np.sin(ang)], axis=1).astype(np.float32)

    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 80, 1e-4)
    _, labels, _ = cv2.kmeans(feats, 4, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(-1).astype(np.int32)

    cluster_angles: Dict[int, float] = {}
    for k in range(4):
        idx = np.where(labels == k)[0]
        if idx.size == 0:
            raise RuntimeError("kmeans arm cluster unresolved: empty cluster")
        vv = feats[idx]
        mean_v = np.mean(vv, axis=0)
        cluster_angles[k] = float(math.atan2(float(mean_v[1]), float(mean_v[0])))

    ordered = sorted(cluster_angles.keys(), key=lambda k: cluster_angles[k])
    blank_cluster = int(labels[int(blank_index)])
    ordered = _rotate_start(ordered, blank_cluster)
    if reverse_nonblank:
        ordered = [ordered[0]] + list(reversed(ordered[1:]))

    cluster_to_arm = {int(cid): int(i) for i, cid in enumerate(ordered)}

    chamber_id_to_index: Dict[str, int] = {}
    index_to_chamber_id: Dict[int, str] = {}

    for cluster_id in ordered:
        arm_id = int(cluster_to_arm[int(cluster_id)])
        idxs = np.where(labels == int(cluster_id))[0].astype(int).tolist()
        idxs.sort(key=lambda i: float(radii[i]))  # inner -> outer
        if int(cluster_id) == int(blank_cluster) and int(blank_index) in idxs and len(idxs) >= 2:
            if idxs[-1] != int(blank_index):
                # Enforce structural prior: BLANK is the outermost chamber on blank arm.
                idxs = [i for i in idxs if int(i) != int(blank_index)] + [int(blank_index)]

        # For strict 12 detections this should be 3. If not, still emit stable IDs.
        for radial_rank, det_idx in enumerate(idxs, start=1):
            cid = f"A{arm_id}R{radial_rank}"
            chamber_id_to_index[cid] = int(det_idx)
            index_to_chamber_id[int(det_idx)] = cid

    blank_id = index_to_chamber_id.get(int(blank_index), "")

    return {
        "chip_center": [float(c[0]), float(c[1])],
        "radius_median": float(r_med),
        "chamber_id_to_index": chamber_id_to_index,
        "index_to_chamber_id": index_to_chamber_id,
        "blank_chamber_id": blank_id,
        "cluster_to_arm": cluster_to_arm,
        "reverse_nonblank": bool(reverse_nonblank),
    }


def _mapping_cost(
    dirty_map: Dict[str, Any],
    gt_map: Dict[str, Any],
    dirty_centers: np.ndarray,
    gt_centers: np.ndarray,
) -> float:
    ids = sorted(set(dirty_map["chamber_id_to_index"].keys()) & set(gt_map["chamber_id_to_index"].keys()))
    if not ids:
        return float("inf")

    cd = np.asarray(dirty_map["chip_center"], dtype=np.float32)
    cg = np.asarray(gt_map["chip_center"], dtype=np.float32)
    rd = float(max(1e-6, dirty_map["radius_median"]))
    rg = float(max(1e-6, gt_map["radius_median"]))

    cost = 0.0
    for cid in ids:
        i = int(dirty_map["chamber_id_to_index"][cid])
        j = int(gt_map["chamber_id_to_index"][cid])
        vd = (dirty_centers[i] - cd) / rd
        vg = (gt_centers[j] - cg) / rg
        cost += float(np.linalg.norm(vd - vg))
    return cost / float(len(ids))


def _choose_gt_mapping(
    dirty_map: Dict[str, Any],
    dirty_centers: np.ndarray,
    gt_centers: np.ndarray,
    gt_blank: int,
) -> Dict[str, Any]:
    gt_a = _build_structural_ids(gt_centers, gt_blank, reverse_nonblank=False)
    gt_b = _build_structural_ids(gt_centers, gt_blank, reverse_nonblank=True)

    cost_a = _mapping_cost(dirty_map, gt_a, dirty_centers, gt_centers)
    cost_b = _mapping_cost(dirty_map, gt_b, dirty_centers, gt_centers)
    return gt_a if cost_a <= cost_b else gt_b


def _parse_cid(cid: str) -> Tuple[int, int]:
    # A<arm>R<radial>
    try:
        a = int(cid.split("R")[0].replace("A", ""))
        r = int(cid.split("R")[1])
        return a, r
    except Exception:
        return 99, 99


def _draw_overlay(
    image: np.ndarray,
    centers: np.ndarray,
    boxes: np.ndarray,
    index_to_cid: Dict[int, str],
    title: str,
) -> np.ndarray:
    vis = image.copy()

    for i in range(min(12, centers.shape[0], boxes.shape[0])):
        x1, y1, x2, y2 = boxes[i]
        cx, cy = centers[i]
        cid = index_to_cid.get(i, "?")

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
            f"{i}:{cid}",
            (int(round(cx)) + 4, int(round(cy)) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(vis, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "Legend:", (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "Yellow box = this image's slice bbox", (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "Red dot = this image's slice center", (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "Green text = det_index:chamber_id", (10, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1, cv2.LINE_AA)
    return vis


def _build_compare_grid(
    dirty_slices: np.ndarray,
    gt_slices: np.ndarray,
    mapping: Sequence[Tuple[str, int, int]],
    tile_gap: int = 8,
) -> np.ndarray:
    n = len(mapping)
    if n == 0:
        return np.zeros((80, 320, 3), dtype=np.uint8)

    h, w = dirty_slices.shape[1], dirty_slices.shape[2]
    cols = 3
    rows = int(np.ceil(n / float(cols)))

    cell_w = w * 3 + tile_gap * 4
    cell_h = h + 40
    canvas = np.zeros((rows * cell_h + tile_gap, cols * cell_w + tile_gap, 3), dtype=np.uint8)

    for k, (cid, di, gi) in enumerate(mapping):
        r = k // cols
        c = k % cols
        x0 = tile_gap + c * cell_w
        y0 = tile_gap + r * cell_h

        dirty = dirty_slices[di]
        gt = gt_slices[gi]
        diff = cv2.absdiff(dirty, gt)

        canvas[y0 + 30:y0 + 30 + h, x0 + tile_gap:x0 + tile_gap + w] = dirty
        canvas[y0 + 30:y0 + 30 + h, x0 + 2 * tile_gap + w:x0 + 2 * tile_gap + 2 * w] = gt
        canvas[y0 + 30:y0 + 30 + h, x0 + 3 * tile_gap + 2 * w:x0 + 3 * tile_gap + 3 * w] = diff

        cv2.putText(canvas, f"{cid} d{di}->g{gi}", (x0 + tile_gap, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(canvas, "dirty", (x0 + tile_gap, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "gt", (x0 + 2 * tile_gap + w, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 255, 160), 1, cv2.LINE_AA)
        cv2.putText(canvas, "absdiff", (x0 + 3 * tile_gap + 2 * w, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 180, 180), 1, cv2.LINE_AA)

    return canvas


def _legacy_transfer_bbox_mode(
    dirty: Dict[str, Any],
    gt_image_path: Path,
    out_dir: Path,
) -> None:
    gt_img = cv2.imread(str(gt_image_path), cv2.IMREAD_COLOR)
    if gt_img is None:
        raise RuntimeError(f"Cannot read gt image: {gt_image_path}")

    centers = dirty["centers"]
    boxes = dirty["boxes"]
    dirty_slices = dirty["slices"]

    def _crop_resize(img: np.ndarray, box: Sequence[float], out_hw: Tuple[int, int]) -> np.ndarray:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [int(round(float(v))) for v in box[:4]]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 1, min(w, x2))
        y2 = max(y1 + 1, min(h, y2))
        patch = img[y1:y2, x1:x2]
        oh, ow = int(out_hw[0]), int(out_hw[1])
        if patch.shape[0] != oh or patch.shape[1] != ow:
            patch = cv2.resize(patch, (ow, oh), interpolation=cv2.INTER_AREA)
        return patch

    gt_slices = np.asarray([
        _crop_resize(gt_img, boxes[i], (dirty_slices.shape[1], dirty_slices.shape[2]))
        for i in range(12)
    ], dtype=np.uint8)

    index_to_cid = {i: f"i{i}" for i in range(12)}
    overlay_dirty = _draw_overlay(dirty["raw_img"], centers, boxes, index_to_cid, "Dirty overlay (legacy mode)")
    overlay_gt = _draw_overlay(gt_img, centers, boxes, index_to_cid, "GT overlay (legacy transferred bboxes)")
    mapping = [(f"i{i}", i, i) for i in range(12)]
    grid = _build_compare_grid(dirty_slices, gt_slices, mapping)

    cv2.imwrite(str(out_dir / "overlay_dirty.png"), overlay_dirty)
    cv2.imwrite(str(out_dir / "overlay_gt.png"), overlay_gt)
    cv2.imwrite(str(out_dir / "slices_dirty_gt_compare.png"), grid)

    rows = []
    for i in range(12):
        rows.append({
            "chamber_id": f"i{i}",
            "dirty_index": i,
            "gt_index": i,
            "mapping_mode": "legacy_transfer_bbox",
        })
    _write_csv(out_dir / "slice_mapping.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize dirty/gt chamber correspondence from Stage1-lite runs")
    parser.add_argument("dirty_run_dir", type=Path, help="Stage1-lite run dir for dirty image")
    parser.add_argument("--gt-run-dir", type=Path, default=None, help="Stage1-lite run dir for gt image (recommended)")
    parser.add_argument("--gt-image", type=Path, default=None, help="Raw gt image path (legacy transfer-bbox mode only)")
    parser.add_argument("--legacy-transfer-bbox", action="store_true", help="Use legacy dirty-bbox->gt transfer mode")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    dirty = _load_stage1_run(args.dirty_run_dir.resolve())
    out_dir = args.output_dir.resolve() if args.output_dir is not None else (args.dirty_run_dir.resolve() / "dirty_gt_compare")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.legacy_transfer_bbox:
        if args.gt_image is None:
            raise RuntimeError("--legacy-transfer-bbox requires --gt-image")
        _legacy_transfer_bbox_mode(dirty=dirty, gt_image_path=args.gt_image.resolve(), out_dir=out_dir)
        print(json.dumps({
            "mode": "legacy_transfer_bbox",
            "output_dir": str(out_dir),
            "files": ["overlay_dirty.png", "overlay_gt.png", "slices_dirty_gt_compare.png", "slice_mapping.csv"],
        }, ensure_ascii=False, indent=2))
        return

    if args.gt_run_dir is None:
        raise RuntimeError("Please provide --gt-run-dir (preferred paired mode)")

    gt = _load_stage1_run(args.gt_run_dir.resolve())

    dirty_map = _build_structural_ids(dirty["centers"], dirty["blank_index"], reverse_nonblank=False)
    gt_map = _choose_gt_mapping(
        dirty_map=dirty_map,
        dirty_centers=dirty["centers"],
        gt_centers=gt["centers"],
        gt_blank=gt["blank_index"],
    )

    common_ids = sorted(
        set(dirty_map["chamber_id_to_index"].keys()) & set(gt_map["chamber_id_to_index"].keys()),
        key=_parse_cid,
    )
    if len(common_ids) < 8:
        raise RuntimeError(f"Too few matched chamber IDs: {len(common_ids)}")

    mapping: List[Tuple[str, int, int]] = []
    rows: List[Dict[str, Any]] = []
    for cid in common_ids:
        di = int(dirty_map["chamber_id_to_index"][cid])
        gi = int(gt_map["chamber_id_to_index"][cid])
        mapping.append((cid, di, gi))
        rows.append(
            {
                "chamber_id": cid,
                "dirty_index": di,
                "gt_index": gi,
                "dirty_center_x": float(dirty["centers"][di, 0]),
                "dirty_center_y": float(dirty["centers"][di, 1]),
                "gt_center_x": float(gt["centers"][gi, 0]),
                "gt_center_y": float(gt["centers"][gi, 1]),
                "mapping_mode": "paired_runs_blank_anchored_geometry",
            }
        )

    overlay_dirty = _draw_overlay(
        image=dirty["raw_img"],
        centers=dirty["centers"],
        boxes=dirty["boxes"],
        index_to_cid=dirty_map["index_to_chamber_id"],
        title="Dirty overlay (own bboxes + chamber IDs)",
    )
    overlay_gt = _draw_overlay(
        image=gt["raw_img"],
        centers=gt["centers"],
        boxes=gt["boxes"],
        index_to_cid=gt_map["index_to_chamber_id"],
        title="GT overlay (own bboxes + chamber IDs)",
    )
    grid = _build_compare_grid(dirty["slices"], gt["slices"], mapping)

    cv2.imwrite(str(out_dir / "overlay_dirty.png"), overlay_dirty)
    cv2.imwrite(str(out_dir / "overlay_gt.png"), overlay_gt)
    cv2.imwrite(str(out_dir / "slices_dirty_gt_compare.png"), grid)
    _write_csv(out_dir / "slice_mapping.csv", rows)

    summary = {
        "mode": "paired_runs_blank_anchored_geometry",
        "dirty_run_dir": str(dirty["run_dir"]),
        "gt_run_dir": str(gt["run_dir"]),
        "dirty_blank_index": int(dirty["blank_index"]),
        "gt_blank_index": int(gt["blank_index"]),
        "dirty_blank_chamber_id": dirty_map.get("blank_chamber_id"),
        "gt_blank_chamber_id": gt_map.get("blank_chamber_id"),
        "matched_chambers": int(len(mapping)),
        "output_dir": str(out_dir),
    }
    (out_dir / "pair_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "output_dir": str(out_dir),
        "files": [
            "overlay_dirty.png",
            "overlay_gt.png",
            "slices_dirty_gt_compare.png",
            "slice_mapping.csv",
            "pair_summary.json",
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
