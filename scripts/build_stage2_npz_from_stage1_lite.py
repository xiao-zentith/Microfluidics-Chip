#!/usr/bin/env python3
"""Build strict Stage2 training NPZ from Stage1-lite outputs.

Contract:
- target_in: (N,H,W,3) float32 [0,1]
- ref_in:    (N,H,W,9) float32 [0,1] = concat([blank, ref2, ref1])
- labels:    (N,H,W,3) float32 [0,1]

Strict filtering:
- stage1_status == pass
- blank_index valid
- geometry_gate_no_template pass
- reference_confidence_level == confident
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microfluidics_chip.core.config import MicrofluidicsConfig, get_default_config, load_config_from_yaml, merge_configs
from microfluidics_chip.pipelines.stage1_lite import _run_stage1_lite_impl
from microfluidics_chip.stage1_detection.detector import ChamberDetector
from microfluidics_chip.stage2_correction.reference_selection import (
    apply_reference_sanity_check,
    build_ref_stack_9ch,
    geometry_gate_no_template,
    select_reference_indices_geometry,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _load_cfg(config_path: Optional[Path]) -> MicrofluidicsConfig:
    default_yaml = Path("configs/default.yaml")
    base = load_config_from_yaml(default_yaml) if default_yaml.exists() else get_default_config()
    if config_path is not None and config_path.exists():
        return merge_configs(base, load_config_from_yaml(config_path))
    return base


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _safe_int_0_11(v: Any) -> Optional[int]:
    try:
        x = int(v)
    except Exception:
        return None
    if 0 <= x < 12:
        return x
    return None


def _read_gt_image(chip_dir: Path) -> Optional[Path]:
    candidates = []
    for p in sorted(chip_dir.glob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.stem.lower().startswith("gt"):
            candidates.append(p)
    return candidates[0] if candidates else None


def _list_dirty_images(chip_dir: Path) -> List[Path]:
    dirty_named: List[Path] = []
    other_named: List[Path] = []
    for p in sorted(chip_dir.glob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if p.stem.lower().startswith("gt"):
            continue
        if p.stem.lower().startswith("dirty"):
            dirty_named.append(p)
        else:
            other_named.append(p)
    return dirty_named if dirty_named else other_named


def _crop_with_bboxes(gt_img: np.ndarray, bboxes_xyxy: Sequence[Sequence[int]], out_hw: Tuple[int, int]) -> np.ndarray:
    h, w = gt_img.shape[:2]
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    crops: List[np.ndarray] = []
    for box in list(bboxes_xyxy)[:12]:
        if len(box) < 4:
            raise RuntimeError(f"Invalid bbox: {box}")
        x1, y1, x2, y2 = [int(round(float(v))) for v in box[:4]]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 1, min(w, x2))
        y2 = max(y1 + 1, min(h, y2))
        patch = gt_img[y1:y2, x1:x2]
        if patch.size == 0:
            raise RuntimeError(f"Empty GT crop from bbox: {box}")
        if patch.shape[0] != out_h or patch.shape[1] != out_w:
            patch = cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_AREA)
        crops.append(patch)
    if len(crops) != 12:
        raise RuntimeError(f"Expected 12 GT crops, got {len(crops)}")
    return np.asarray(crops, dtype=np.uint8)


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build strict Stage2 NPZ from Stage1-lite outputs")
    parser.add_argument("--raw-root", type=Path, required=True, help="Root with per-chip dirs (gt + dirty images)")
    parser.add_argument("--output-npz", type=Path, required=True, help="Output training npz path")
    parser.add_argument("--stage1-output-root", type=Path, default=Path("runs/stage1_lite_build"), help="Stage1-lite run root")
    parser.add_argument("--config", type=Path, default=None, help="YAML config path")
    parser.add_argument("--margin-ratio", type=float, default=0.15)
    parser.add_argument("--order-policy", type=str, default="confidence_desc", choices=["confidence_desc", "model_order"])
    parser.add_argument("--dedup-center-eps-px", type=float, default=8.0)
    parser.add_argument("--max-chips", type=int, default=0, help="0 means all")
    parser.add_argument("--max-dirty-per-chip", type=int, default=0, help="0 means all")
    parser.add_argument("--save-trace", action="store_true", help="Save chip/sample/chamber trace arrays in npz")
    args = parser.parse_args()

    cfg = _load_cfg(args.config)
    if str(cfg.stage1.yolo.device).lower() == "cuda" and not _cuda_available():
        cfg.stage1.yolo.device = "cpu"
        print("[warn] CUDA unavailable, stage1-lite builder uses CPU")
    stage1_root = args.stage1_output_root.resolve()
    stage1_root.mkdir(parents=True, exist_ok=True)

    detector = ChamberDetector(cfg.stage1.yolo)

    target_all: List[np.ndarray] = []
    ref_all: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []

    trace_chip: List[str] = []
    trace_sample: List[str] = []
    trace_chamber: List[int] = []
    trace_blank: List[int] = []
    trace_ref: List[List[int]] = []

    reason_counter: Counter[str] = Counter()
    n_total_dirty = 0
    n_keep_sample = 0

    chip_dirs = [d for d in sorted(args.raw_root.glob("*")) if d.is_dir()]
    if args.max_chips > 0:
        chip_dirs = chip_dirs[: int(args.max_chips)]

    for chip_dir in chip_dirs:
        chip_id = chip_dir.name
        gt_path = _read_gt_image(chip_dir)
        if gt_path is None:
            reason_counter["missing_gt"] += 1
            continue
        gt_img = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
        if gt_img is None:
            reason_counter["gt_unreadable"] += 1
            continue

        dirty_list = _list_dirty_images(chip_dir)
        if args.max_dirty_per_chip > 0:
            dirty_list = dirty_list[: int(args.max_dirty_per_chip)]

        for dirty_path in dirty_list:
            n_total_dirty += 1
            sample_id = dirty_path.stem
            run_id = f"{chip_id}__{sample_id}"

            out = _run_stage1_lite_impl(
                detector=detector,
                chip_id=run_id,
                raw_image_path=dirty_path,
                output_dir=stage1_root,
                config=cfg.stage1,
                margin_ratio=float(args.margin_ratio),
                detection_order_policy=str(args.order_policy),
                dedup_center_eps_px=float(args.dedup_center_eps_px),
                save_debug=False,
            )

            if str(out.stage1_status) != "pass":
                reason_counter[f"stage1_skip:{out.skip_reason}"] += 1
                continue

            blank_idx = _safe_int_0_11(out.blank_index)
            if blank_idx is None:
                reason_counter["blank_invalid"] += 1
                continue

            if not isinstance(out.slice_centers_px, list) or len(out.slice_centers_px) != 12:
                reason_counter["centers_missing"] += 1
                continue
            centers = np.asarray(out.slice_centers_px, dtype=np.float32)

            gate = geometry_gate_no_template(
                centers=centers,
                pitch_px=cfg.stage2.ref_pitch_px,
                outlier_k_mad=float(cfg.stage2.gate_outlier_k_mad),
                max_radius_ratio=float(cfg.stage2.gate_max_radius_ratio),
                radial_cluster_balance_tol=int(cfg.stage2.gate_radial_cluster_balance_tol),
                min_cluster_sep_ratio=float(cfg.stage2.gate_min_cluster_sep_ratio),
            )
            if not bool(gate.get("gate_pass", False)):
                reason_counter[f"gate_fail:{gate.get('gate_reason', 'unknown')}"] += 1
                continue

            selection = select_reference_indices_geometry(
                centers=centers,
                blank_index=blank_idx,
                pitch_px=cfg.stage2.ref_pitch_px,
                perp_thr_ratio=float(cfg.stage2.ref_perp_thr_ratio),
            )
            if str(selection.get("reason", "")) != "ok":
                reason_counter[f"ref_geometry:{selection.get('reason', 'unknown')}"] += 1
                continue

            run_dir = stage1_root / run_id
            npz_path = run_dir / "chamber_slices.npz"
            if not npz_path.exists():
                reason_counter["stage1_npz_missing"] += 1
                continue
            with np.load(npz_path) as payload:
                if "slices" not in payload:
                    reason_counter["stage1_npz_bad"] += 1
                    continue
                dirty_slices = payload["slices"]

            if dirty_slices.ndim != 4 or dirty_slices.shape[0] != 12:
                reason_counter["stage1_slices_bad_shape"] += 1
                continue

            selection = apply_reference_sanity_check(
                chamber_slices=dirty_slices,
                selection=selection,
                ring_inner_ratio=float(cfg.stage2.ref_ring_inner_ratio),
                ring_outer_ratio=float(cfg.stage2.ref_ring_outer_ratio),
                intensity_margin=float(cfg.stage2.ref_intensity_margin),
                weak_delta_tol=float(cfg.stage2.ref_weak_delta_tol),
                fallback_on_fail=False,
            )
            if str(selection.get("reference_confidence_level", "fallback")) != "confident":
                reason_counter[f"ref_not_confident:{selection.get('reference_confidence_level', 'unknown')}"] += 1
                continue

            if not isinstance(out.slice_crop_bboxes_px, list) or len(out.slice_crop_bboxes_px) != 12:
                reason_counter["crop_bboxes_missing"] += 1
                continue
            try:
                gt_slices = _crop_with_bboxes(
                    gt_img=gt_img,
                    bboxes_xyxy=out.slice_crop_bboxes_px,
                    out_hw=(int(dirty_slices.shape[1]), int(dirty_slices.shape[2])),
                )
            except Exception:
                reason_counter["gt_crop_failed"] += 1
                continue

            ref_stack = build_ref_stack_9ch(dirty_slices, selection["reference_indices"])

            for i in range(12):
                target_all.append(dirty_slices[i].astype(np.float32) / 255.0)
                labels_all.append(gt_slices[i].astype(np.float32) / 255.0)
                ref_all.append(ref_stack.astype(np.float32))

                if args.save_trace:
                    trace_chip.append(chip_id)
                    trace_sample.append(sample_id)
                    trace_chamber.append(int(i))
                    trace_blank.append(int(selection["blank_index"]))
                    trace_ref.append([int(x) for x in selection["reference_indices"]])

            n_keep_sample += 1

    if len(target_all) == 0:
        raise RuntimeError(f"No samples kept. reason_stats={dict(reason_counter)}")

    out_npz = args.output_npz.resolve()
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "target_in": np.asarray(target_all, dtype=np.float32),
        "ref_in": np.asarray(ref_all, dtype=np.float32),
        "labels": np.asarray(labels_all, dtype=np.float32),
    }

    if args.save_trace:
        payload["trace_chip_id"] = np.asarray(trace_chip, dtype=object)
        payload["trace_sample_id"] = np.asarray(trace_sample, dtype=object)
        payload["trace_chamber_index"] = np.asarray(trace_chamber, dtype=np.int32)
        payload["trace_blank_index"] = np.asarray(trace_blank, dtype=np.int32)
        payload["trace_reference_indices"] = np.asarray(trace_ref, dtype=np.int32)

    np.savez_compressed(out_npz, **payload)

    summary = {
        "raw_root": str(args.raw_root.resolve()),
        "stage1_output_root": str(stage1_root),
        "output_npz": str(out_npz),
        "n_total_dirty": int(n_total_dirty),
        "n_keep_sample": int(n_keep_sample),
        "n_keep_chamber": int(len(target_all)),
        "reason_stats": dict(reason_counter),
        "shape_target_in": list(payload["target_in"].shape),
        "shape_ref_in": list(payload["ref_in"].shape),
        "shape_labels": list(payload["labels"].shape),
        "strict_rules": [
            "stage1_status=pass",
            "blank_index valid",
            "geometry_gate_no_template pass",
            "reference_confidence_level == confident",
        ],
    }
    _save_json(out_npz.with_suffix(".summary.json"), summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
