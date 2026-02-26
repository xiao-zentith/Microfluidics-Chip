#!/usr/bin/env python3
"""
Build Stage2 dataset indexes from stage1_blank_gate_align pass outputs.

Input layout (per passed sample):
  <run_root>/<chip_id>/<sample_id>/
    slices_pred/*.png
    slices_gt/*.png
    stage1_metadata.json

Output:
  <output_root>/
    stage2_all_index.csv
    stage2_train_index.csv
    stage2_val_index.csv
    dataset_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from microfluidics_chip.stage2_correction.reference_selection import (
        ReferenceSelectionError,
        apply_reference_sanity_check,
        build_ref_stack_9ch,
        geometry_gate_no_template,
        select_reference_indices_geometry,
    )
except Exception:
    # Fallback import to avoid pulling optional deps from package __init__.
    import importlib.util

    _ref_path = Path(__file__).parent.parent / "src" / "microfluidics_chip" / "stage2_correction" / "reference_selection.py"
    _spec = importlib.util.spec_from_file_location("stage2_reference_selection", _ref_path)
    if _spec is None or _spec.loader is None:
        raise RuntimeError(f"Failed to load reference_selection module: {_ref_path}")
    _ref_mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_ref_mod)
    ReferenceSelectionError = _ref_mod.ReferenceSelectionError
    apply_reference_sanity_check = _ref_mod.apply_reference_sanity_check
    build_ref_stack_9ch = _ref_mod.build_ref_stack_9ch
    geometry_gate_no_template = _ref_mod.geometry_gate_no_template
    select_reference_indices_geometry = _ref_mod.select_reference_indices_geometry


def _safe_float(v: Any, default: float = float("nan")) -> float:
    try:
        x = float(v)
        if math.isfinite(x):
            return x
    except Exception:
        pass
    return default


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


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


def _choose_val_chips(chips: Sequence[str], val_ratio: float, seed: int) -> List[str]:
    chips = sorted(set(chips))
    if not chips:
        return []
    rng = random.Random(int(seed))
    chips_shuffled = chips[:]
    rng.shuffle(chips_shuffled)
    if len(chips_shuffled) == 1:
        return chips_shuffled
    n_val = int(round(len(chips_shuffled) * float(val_ratio)))
    n_val = max(1, min(len(chips_shuffled) - 1, n_val))
    return sorted(chips_shuffled[:n_val])


def _sample_chamber_ids(run_dir: Path, fallback_from_disk: bool = True) -> List[str]:
    meta = _read_json(run_dir / "stage1_metadata.json")
    output = meta.get("output", {}) if isinstance(meta, dict) else {}
    chamber_ids = output.get("chamber_ids", [])
    if isinstance(chamber_ids, list) and chamber_ids:
        return [str(x) for x in chamber_ids]
    if not fallback_from_disk:
        return []
    pred_dir = run_dir / "slices_pred"
    if not pred_dir.exists():
        return []
    names = sorted([p.stem for p in pred_dir.glob("*.png")])
    return names


def _build_rows(
    run_root: Path,
    pass_rows: Sequence[Dict[str, Any]],
    rmse_max: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []

    for pr in pass_rows:
        chip_id = str(pr.get("chip_id", "")).strip()
        sample_id = str(pr.get("sample_id", "")).strip()
        if not chip_id or not sample_id:
            continue

        rmse = _safe_float(pr.get("rmse_px"))
        if math.isfinite(rmse_max) and math.isfinite(rmse) and rmse > rmse_max:
            dropped.append(
                {
                    "chip_id": chip_id,
                    "sample_id": sample_id,
                    "reason": f"rmse>{rmse_max}",
                    "rmse_px": rmse,
                }
            )
            continue

        run_dir = run_root / chip_id / sample_id
        pred_dir = run_dir / "slices_pred"
        gt_dir = run_dir / "slices_gt"
        if not pred_dir.exists() or not gt_dir.exists():
            dropped.append(
                {
                    "chip_id": chip_id,
                    "sample_id": sample_id,
                    "reason": "missing_slices_dir",
                    "rmse_px": rmse,
                }
            )
            continue

        chamber_ids = _sample_chamber_ids(run_dir)
        if not chamber_ids:
            dropped.append(
                {
                    "chip_id": chip_id,
                    "sample_id": sample_id,
                    "reason": "missing_chamber_ids",
                    "rmse_px": rmse,
                }
            )
            continue

        missing = False
        for cid in chamber_ids:
            in_path = pred_dir / f"{cid}.png"
            tgt_path = gt_dir / f"{cid}.png"
            if not in_path.exists() or not tgt_path.exists():
                missing = True
                break
        if missing:
            dropped.append(
                {
                    "chip_id": chip_id,
                    "sample_id": sample_id,
                    "reason": "missing_slice_png",
                    "rmse_px": rmse,
                }
            )
            continue

        model = str(pr.get("transform_model", ""))
        inliers = int(_safe_float(pr.get("inliers"), default=-1))
        crop_radius = int(_safe_float(pr.get("crop_radius_px"), default=-1))
        slice_size = int(_safe_float(pr.get("slice_size_px"), default=-1))

        for cid in chamber_ids:
            in_path = pred_dir / f"{cid}.png"
            tgt_path = gt_dir / f"{cid}.png"
            rows.append(
                {
                    "chip_id": chip_id,
                    "sample_id": sample_id,
                    "run_dir": str(run_dir.resolve()),
                    "chamber_id": str(cid),
                    "input_slice_path": str(in_path.resolve()),
                    "target_slice_path": str(tgt_path.resolve()),
                    "transform_model": model,
                    "rmse_px": rmse if math.isfinite(rmse) else None,
                    "inliers": inliers if inliers >= 0 else None,
                    "crop_radius_px": crop_radius if crop_radius >= 0 else None,
                    "slice_size_px": slice_size if slice_size >= 0 else None,
                }
            )

    return rows, dropped


def _load_resize_norm(path: Path, image_size: int) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    if int(image_size) > 0 and (img.shape[0] != int(image_size) or img.shape[1] != int(image_size)):
        img = cv2.resize(img, (int(image_size), int(image_size)), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def _safe_int_0_11(value: Any) -> Optional[int]:
    try:
        x = int(value)
    except Exception:
        return None
    if 0 <= x < 12:
        return x
    return None


def _points_array(points: Any, n_expected: int = 12) -> Optional[np.ndarray]:
    try:
        arr = np.asarray(points, dtype=np.float32)
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < n_expected:
        return None
    return arr[:n_expected]


def _extract_centers_from_stage1_meta(stage1_meta: Dict[str, Any]) -> Optional[np.ndarray]:
    centers = _points_array(stage1_meta.get("slice_centers_px"), n_expected=12)
    if centers is not None:
        return centers

    qm = stage1_meta.get("quality_metrics", {}) if isinstance(stage1_meta.get("quality_metrics"), dict) else {}
    for key in ("slice_centers_px", "slice_centers_aligned", "canonical_points", "projected_raw_points", "fitted_points_raw"):
        centers = _points_array(qm.get(key), n_expected=12)
        if centers is not None:
            return centers

    # stage1_blank_gate_align 兼容：由 detections.gt + gt_order_indices 组装
    output = stage1_meta.get("output", {}) if isinstance(stage1_meta.get("output"), dict) else {}
    detections = stage1_meta.get("detections", {}) if isinstance(stage1_meta.get("detections"), dict) else {}
    gt_det = detections.get("gt")
    gt_order = output.get("gt_order_indices")
    if isinstance(gt_det, list) and isinstance(gt_order, list) and len(gt_det) >= 12 and len(gt_order) >= 12:
        gt_points: List[List[float]] = []
        for d in gt_det:
            if not isinstance(d, dict):
                return None
            center = d.get("center")
            if not isinstance(center, list) or len(center) < 2:
                return None
            gt_points.append([float(center[0]), float(center[1])])
        if len(gt_points) >= 12:
            ordered: List[List[float]] = []
            for idx in gt_order[:12]:
                i = int(idx)
                if not (0 <= i < len(gt_points)):
                    return None
                ordered.append(gt_points[i])
            return np.asarray(ordered, dtype=np.float32)

    return None


def _extract_blank_index_from_stage1_meta(
    stage1_meta: Dict[str, Any],
    chamber_id_order: Sequence[str],
) -> Optional[int]:
    candidates = [
        stage1_meta.get("blank_index"),
        stage1_meta.get("blank_id_pred"),
    ]
    output = stage1_meta.get("output", {}) if isinstance(stage1_meta.get("output"), dict) else {}
    candidates.extend(
        [
            output.get("blank_index"),
            output.get("blank_id_pred"),
            output.get("blank_idx"),
        ]
    )
    qm = stage1_meta.get("quality_metrics", {}) if isinstance(stage1_meta.get("quality_metrics"), dict) else {}
    candidates.extend(
        [
            qm.get("blank_index"),
            qm.get("blank_id_pred"),
            qm.get("blank_idx"),
            qm.get("blank_selected_index"),
        ]
    )
    for v in candidates:
        idx = _safe_int_0_11(v)
        if idx is not None:
            return idx

    # 最后回退：按 chamber_id 名称定位 BLANK
    for i, cid in enumerate(chamber_id_order):
        if str(cid).upper() == "BLANK":
            return int(i)
    return None


def _build_npz_from_rows(
    rows: Sequence[Dict[str, Any]],
    out_npz: Path,
    image_size: int,
    include_blank: bool,
    reference_mode: str,
    ref_perp_thr_ratio: float,
    ref_ring_inner_ratio: float,
    ref_ring_outer_ratio: float,
    ref_intensity_margin: float,
    ref_weak_delta_tol: float,
    gate_outlier_k_mad: float,
    gate_max_radius_ratio: float,
    gate_radial_cluster_balance_tol: int,
    gate_min_cluster_sep_ratio: float,
    fail_on_reference_unresolved: bool,
) -> Dict[str, Any]:
    if str(reference_mode).strip().lower() != "stack":
        raise RuntimeError(
            f"Unsupported reference_mode='{reference_mode}'. "
            "Only 'stack' is allowed."
        )

    # group rows by sample, preserving stage1 slice order
    by_sample: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_sample[(str(r["chip_id"]), str(r["sample_id"]))].append(r)

    target_in: List[np.ndarray] = []
    ref_in: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    chip_ids: List[str] = []
    sample_ids: List[str] = []
    chamber_ids: List[str] = []
    input_paths: List[str] = []
    target_paths: List[str] = []
    ref_blank_index: List[int] = []
    ref_indices: List[List[int]] = []
    ref_confident: List[int] = []
    ref_confidence_level: List[str] = []
    ref_reason: List[str] = []
    gate_passes: List[int] = []
    gate_reasons: List[str] = []
    chip_centers: List[List[float]] = []
    perp_thr_used: List[float] = []

    dropped_invalid_sample = 0
    dropped_read_fail = 0
    dropped_reference_unresolved = 0
    dropped_gate_fail = 0
    gate_reason_counter: Dict[str, int] = defaultdict(int)

    for (chip_id, sample_id), sample_rows in by_sample.items():
        # 保持原行顺序，不做 chamber_id 排序（避免破坏 detection_order 对齐）
        sample_rows_ordered = list(sample_rows)
        chamber_order = [str(r.get("chamber_id", "")) for r in sample_rows_ordered]
        run_dir = Path(str(sample_rows_ordered[0].get("run_dir", "")).strip())
        stage1_meta = _read_json(run_dir / "stage1_metadata.json") if run_dir.exists() else {}

        input_imgs: List[np.ndarray] = []
        target_imgs: List[np.ndarray] = []
        for r in sample_rows_ordered:
            in_path = Path(str(r["input_slice_path"]))
            tgt_path = Path(str(r["target_slice_path"]))
            try:
                in_img = _load_resize_norm(in_path, image_size=image_size)
                tgt_img = _load_resize_norm(tgt_path, image_size=image_size)
            except Exception:
                dropped_read_fail += 1
                input_imgs = []
                target_imgs = []
                break
            input_imgs.append(in_img)
            target_imgs.append(tgt_img)

        if len(input_imgs) < 12 or len(target_imgs) < 12:
            dropped_invalid_sample += 1
            continue

        input_stack = np.stack(input_imgs[:12], axis=0).astype(np.float32)
        centers = _extract_centers_from_stage1_meta(stage1_meta)
        blank_idx = _extract_blank_index_from_stage1_meta(stage1_meta, chamber_order[:12])
        if centers is None:
            dropped_invalid_sample += 1
            gate_reason_counter["missing_centers"] = int(gate_reason_counter.get("missing_centers", 0) + 1)
            continue

        gate = geometry_gate_no_template(
            centers=centers,
            pitch_px=None,
            outlier_k_mad=float(gate_outlier_k_mad),
            max_radius_ratio=float(gate_max_radius_ratio),
            radial_cluster_balance_tol=int(gate_radial_cluster_balance_tol),
            min_cluster_sep_ratio=float(gate_min_cluster_sep_ratio),
        )
        if not bool(gate.get("gate_pass", False)):
            dropped_gate_fail += 1
            reason = str(gate.get("gate_reason", "gate_fail"))
            gate_reason_counter[reason] = int(gate_reason_counter.get(reason, 0) + 1)
            continue

        selection: Optional[Dict[str, Any]] = None
        if blank_idx is not None:
            try:
                selection = select_reference_indices_geometry(
                    centers=centers,
                    blank_index=int(blank_idx),
                    pitch_px=None,
                    perp_thr_ratio=float(ref_perp_thr_ratio),
                )
                if selection.get("reason") == "ok":
                    selection = apply_reference_sanity_check(
                        chamber_slices=input_stack,
                        selection=selection,
                        ring_inner_ratio=float(ref_ring_inner_ratio),
                        ring_outer_ratio=float(ref_ring_outer_ratio),
                        intensity_margin=float(ref_intensity_margin),
                        weak_delta_tol=float(ref_weak_delta_tol),
                        fallback_on_fail=False,
                    )
                else:
                    b = int(selection["blank_index"])
                    selection["reference_indices"] = [b, b, b]
                    selection["reference_confident"] = False
                    selection["reference_confidence_level"] = "fallback"
                    selection["reason"] = "geometry_unresolved_blank_only"
                    selection["intensity_stats"] = None
                    selection["chip_center_px"] = gate.get("chip_center_px")
            except ReferenceSelectionError:
                selection = None

        if selection is None:
            if blank_idx is None:
                dropped_reference_unresolved += 1
                if bool(fail_on_reference_unresolved):
                    raise RuntimeError(
                        f"Reference selection unresolved for {chip_id}/{sample_id}: blank_index missing"
                    )
                # 最后回退：样本内第一个 BLANK 或 0
                fallback_blank = 0
                for i, cid in enumerate(chamber_order[:12]):
                    if str(cid).upper() == "BLANK":
                        fallback_blank = int(i)
                        break
            else:
                fallback_blank = int(blank_idx)
            selection = {
                "blank_index": int(fallback_blank),
                "reference_indices": [int(fallback_blank)] * 3,
                "reference_confident": False,
                "reference_confidence_level": "fallback",
                "reason": "reference_unresolved_blank_only",
                "candidate_count": 0,
                "pitch_px": float("nan"),
                "perp_thr_px": float("nan"),
                "intensity_stats": None,
                "chip_center_px": gate.get("chip_center_px"),
            }

        ref_stack = build_ref_stack_9ch(
            chamber_slices=input_stack,
            reference_indices=selection["reference_indices"],
        )
        ref_set = {int(x) for x in selection["reference_indices"]}

        for idx, r in enumerate(sample_rows_ordered[:12]):
            chamber = str(r["chamber_id"])
            if (not include_blank) and chamber.upper() == "BLANK":
                continue
            # 训练样本默认不监督 reference 三个腔室（blank/ref2/ref1）
            if idx in ref_set:
                if include_blank and chamber.upper() == "BLANK":
                    pass
                else:
                    continue

            target_in.append(input_stack[idx])
            ref_in.append(ref_stack)
            labels.append(target_imgs[idx])
            chip_ids.append(chip_id)
            sample_ids.append(sample_id)
            chamber_ids.append(chamber)
            input_paths.append(str(r["input_slice_path"]))
            target_paths.append(str(r["target_slice_path"]))
            ref_blank_index.append(int(selection["blank_index"]))
            ref_indices.append([int(x) for x in selection["reference_indices"]])
            ref_confident.append(1 if bool(selection.get("reference_confident", False)) else 0)
            ref_confidence_level.append(str(selection.get("reference_confidence_level", "fallback")))
            ref_reason.append(str(selection.get("reason", "unknown")))
            gate_passes.append(1 if bool(gate.get("gate_pass", True)) else 0)
            gate_reasons.append(str(gate.get("gate_reason", "ok")))
            cc = selection.get("chip_center_px", gate.get("chip_center_px", [float("nan"), float("nan")]))
            if not isinstance(cc, list) or len(cc) < 2:
                cc = [float("nan"), float("nan")]
            chip_centers.append([float(cc[0]), float(cc[1])])
            perp_thr_used.append(float(selection.get("perp_thr_px", float("nan"))))

    if not target_in:
        raise RuntimeError(f"No valid samples for npz export: {out_npz}")

    arr_target = np.stack(target_in, axis=0).astype(np.float32)
    arr_ref = np.stack(ref_in, axis=0).astype(np.float32)
    arr_labels = np.stack(labels, axis=0).astype(np.float32)
    arr_ref_indices = np.asarray(ref_indices, dtype=np.int32)
    level_counter = Counter(ref_confidence_level)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        target_in=arr_target,
        ref_in=arr_ref,
        labels=arr_labels,
        chip_id=np.asarray(chip_ids),
        sample_id=np.asarray(sample_ids),
        chamber_id=np.asarray(chamber_ids),
        input_slice_path=np.asarray(input_paths),
        target_slice_path=np.asarray(target_paths),
        blank_index=np.asarray(ref_blank_index, dtype=np.int32),
        reference_indices=arr_ref_indices,
        reference_confident=np.asarray(ref_confident, dtype=np.uint8),
        reference_confidence_level=np.asarray(ref_confidence_level),
        reference_reason=np.asarray(ref_reason),
        gate_pass=np.asarray(gate_passes, dtype=np.uint8),
        gate_reason=np.asarray(gate_reasons),
        chip_center_px=np.asarray(chip_centers, dtype=np.float32),
        perp_thr_used=np.asarray(perp_thr_used, dtype=np.float32),
    )
    return {
        "n_pairs": int(arr_target.shape[0]),
        "shape_target": [int(x) for x in arr_target.shape],
        "shape_ref": [int(x) for x in arr_ref.shape],
        "shape_labels": [int(x) for x in arr_labels.shape],
        "reference_confidence_counts": dict(level_counter),
        "reference_confidence_ratio": {
            "confident": float(level_counter.get("confident", 0) / arr_target.shape[0]),
            "weak": float(level_counter.get("weak", 0) / arr_target.shape[0]),
            "fallback": float(level_counter.get("fallback", 0) / arr_target.shape[0]),
            "confident_plus_weak": float(
                (level_counter.get("confident", 0) + level_counter.get("weak", 0)) / arr_target.shape[0]
            ),
        },
        "dropped_invalid_sample": int(dropped_invalid_sample),
        "dropped_read_fail": int(dropped_read_fail),
        "dropped_reference_unresolved": int(dropped_reference_unresolved),
        "dropped_gate_fail": int(dropped_gate_fail),
        "gate_fail_reasons": dict(sorted(gate_reason_counter.items())),
        "include_blank": bool(include_blank),
        "reference_mode": str(reference_mode),
        "ref_perp_thr_ratio": float(ref_perp_thr_ratio),
        "ref_ring_inner_ratio": float(ref_ring_inner_ratio),
        "ref_ring_outer_ratio": float(ref_ring_outer_ratio),
        "ref_intensity_margin": float(ref_intensity_margin),
        "ref_weak_delta_tol": float(ref_weak_delta_tol),
        "gate_outlier_k_mad": float(gate_outlier_k_mad),
        "gate_max_radius_ratio": float(gate_max_radius_ratio),
        "gate_radial_cluster_balance_tol": int(gate_radial_cluster_balance_tol),
        "gate_min_cluster_sep_ratio": float(gate_min_cluster_sep_ratio),
        "fail_on_reference_unresolved": bool(fail_on_reference_unresolved),
        "image_size": int(image_size),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage2 train/val indexes from stage1_blank_gate_align pass outputs.")
    parser.add_argument("--run-root", type=Path, required=True, help="Root dir of stage1_blank_gate_align run.")
    parser.add_argument("--pass-csv", type=Path, default=None, help="Default: <run-root>/pass.csv")
    parser.add_argument("--output-root", type=Path, default=None, help="Default: <run-root>/stage2_dataset")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-by-chip", action="store_true", help="Split train/val by chip id.")
    parser.add_argument("--rmse-max", type=float, default=float("inf"), help="Optional quality filter, e.g. 20.")
    parser.add_argument("--export-npz", action="store_true", help="Export stage2 npz files (target_in/ref_in/labels).")
    parser.add_argument("--npz-image-size", type=int, default=128, help="Resize slices to fixed size for npz export.")
    parser.add_argument("--include-blank", action="store_true", help="Include BLANK chamber in npz export.")
    parser.add_argument(
        "--reference-mode",
        choices=["stack"],
        default="stack",
        help="Reference construction mode (only 'stack' is allowed).",
    )
    parser.add_argument("--ref-perp-thr-ratio", type=float, default=0.35, help="Geometry axis perp threshold ratio.")
    parser.add_argument("--ref-ring-inner-ratio", type=float, default=0.25, help="Ring ROI inner ratio.")
    parser.add_argument("--ref-ring-outer-ratio", type=float, default=0.48, help="Ring ROI outer ratio.")
    parser.add_argument("--ref-intensity-margin", type=float, default=0.0, help="Reference brightness margin over blank.")
    parser.add_argument("--ref-weak-delta-tol", type=float, default=0.03, help="Weak confidence tolerance below blank.")
    parser.add_argument("--gate-outlier-k-mad", type=float, default=5.0, help="Geometry gate outlier threshold (k*MAD).")
    parser.add_argument("--gate-max-radius-ratio", type=float, default=2.5, help="Geometry gate max(r)/median(r) threshold.")
    parser.add_argument("--gate-radial-cluster-balance-tol", type=int, default=2, help="Geometry gate radial cluster balance tolerance.")
    parser.add_argument("--gate-min-cluster-sep-ratio", type=float, default=0.12, help="Geometry gate min radial cluster separation ratio.")
    parser.add_argument(
        "--fail-on-reference-unresolved",
        action="store_true",
        help="Fail instead of blank-only fallback when reference cannot be resolved.",
    )
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    pass_csv = args.pass_csv.resolve() if args.pass_csv is not None else (run_root / "pass.csv")
    output_root = args.output_root.resolve() if args.output_root is not None else (run_root / "stage2_dataset")
    output_root.mkdir(parents=True, exist_ok=True)

    pass_rows = _read_csv_rows(pass_csv)
    if not pass_rows:
        raise RuntimeError(f"No rows in pass csv: {pass_csv}")

    all_rows, dropped_rows = _build_rows(run_root=run_root, pass_rows=pass_rows, rmse_max=float(args.rmse_max))
    if not all_rows:
        raise RuntimeError("No valid paired slice rows after filtering.")

    if bool(args.split_by_chip):
        chips = [str(r["chip_id"]) for r in all_rows]
        val_chips = set(_choose_val_chips(chips=chips, val_ratio=float(args.val_ratio), seed=int(args.seed)))
        train_rows = [r for r in all_rows if str(r["chip_id"]) not in val_chips]
        val_rows = [r for r in all_rows if str(r["chip_id"]) in val_chips]
    else:
        rng = random.Random(int(args.seed))
        rows = all_rows[:]
        rng.shuffle(rows)
        n_val = int(round(len(rows) * float(args.val_ratio)))
        n_val = max(1, min(len(rows) - 1, n_val)) if len(rows) > 1 else len(rows)
        val_rows = rows[:n_val]
        train_rows = rows[n_val:]
        val_chips = sorted(set(str(r["chip_id"]) for r in val_rows))

    _write_csv(output_root / "stage2_all_index.csv", all_rows)
    _write_csv(output_root / "stage2_train_index.csv", train_rows)
    _write_csv(output_root / "stage2_val_index.csv", val_rows)
    _write_csv(output_root / "dropped_samples.csv", dropped_rows)

    npz_info: Dict[str, Any] = {}
    if bool(args.export_npz):
        npz_all = _build_npz_from_rows(
            rows=all_rows,
            out_npz=output_root / "stage2_all_pairs.npz",
            image_size=int(args.npz_image_size),
            include_blank=bool(args.include_blank),
            reference_mode=str(args.reference_mode),
            ref_perp_thr_ratio=float(args.ref_perp_thr_ratio),
            ref_ring_inner_ratio=float(args.ref_ring_inner_ratio),
            ref_ring_outer_ratio=float(args.ref_ring_outer_ratio),
            ref_intensity_margin=float(args.ref_intensity_margin),
            ref_weak_delta_tol=float(args.ref_weak_delta_tol),
            gate_outlier_k_mad=float(args.gate_outlier_k_mad),
            gate_max_radius_ratio=float(args.gate_max_radius_ratio),
            gate_radial_cluster_balance_tol=int(args.gate_radial_cluster_balance_tol),
            gate_min_cluster_sep_ratio=float(args.gate_min_cluster_sep_ratio),
            fail_on_reference_unresolved=bool(args.fail_on_reference_unresolved),
        )
        npz_train = _build_npz_from_rows(
            rows=train_rows,
            out_npz=output_root / "stage2_train_pairs.npz",
            image_size=int(args.npz_image_size),
            include_blank=bool(args.include_blank),
            reference_mode=str(args.reference_mode),
            ref_perp_thr_ratio=float(args.ref_perp_thr_ratio),
            ref_ring_inner_ratio=float(args.ref_ring_inner_ratio),
            ref_ring_outer_ratio=float(args.ref_ring_outer_ratio),
            ref_intensity_margin=float(args.ref_intensity_margin),
            ref_weak_delta_tol=float(args.ref_weak_delta_tol),
            gate_outlier_k_mad=float(args.gate_outlier_k_mad),
            gate_max_radius_ratio=float(args.gate_max_radius_ratio),
            gate_radial_cluster_balance_tol=int(args.gate_radial_cluster_balance_tol),
            gate_min_cluster_sep_ratio=float(args.gate_min_cluster_sep_ratio),
            fail_on_reference_unresolved=bool(args.fail_on_reference_unresolved),
        )
        npz_val = _build_npz_from_rows(
            rows=val_rows,
            out_npz=output_root / "stage2_val_pairs.npz",
            image_size=int(args.npz_image_size),
            include_blank=bool(args.include_blank),
            reference_mode=str(args.reference_mode),
            ref_perp_thr_ratio=float(args.ref_perp_thr_ratio),
            ref_ring_inner_ratio=float(args.ref_ring_inner_ratio),
            ref_ring_outer_ratio=float(args.ref_ring_outer_ratio),
            ref_intensity_margin=float(args.ref_intensity_margin),
            ref_weak_delta_tol=float(args.ref_weak_delta_tol),
            gate_outlier_k_mad=float(args.gate_outlier_k_mad),
            gate_max_radius_ratio=float(args.gate_max_radius_ratio),
            gate_radial_cluster_balance_tol=int(args.gate_radial_cluster_balance_tol),
            gate_min_cluster_sep_ratio=float(args.gate_min_cluster_sep_ratio),
            fail_on_reference_unresolved=bool(args.fail_on_reference_unresolved),
        )
        npz_info = {
            "all": npz_all,
            "train": npz_train,
            "val": npz_val,
            "files": {
                "all": str((output_root / "stage2_all_pairs.npz").resolve()),
                "train": str((output_root / "stage2_train_pairs.npz").resolve()),
                "val": str((output_root / "stage2_val_pairs.npz").resolve()),
            },
        }

    per_chip_samples: Dict[str, int] = defaultdict(int)
    for r in pass_rows:
        per_chip_samples[str(r.get("chip_id", ""))] += 1
    per_chip_pairs: Dict[str, int] = defaultdict(int)
    for r in all_rows:
        per_chip_pairs[str(r["chip_id"])] += 1

    rmse_vals = [float(r["rmse_px"]) for r in all_rows if r.get("rmse_px") is not None and math.isfinite(float(r["rmse_px"]))]
    summary = {
        "run_root": str(run_root),
        "pass_csv": str(pass_csv),
        "output_root": str(output_root),
        "split_by_chip": bool(args.split_by_chip),
        "val_ratio": float(args.val_ratio),
        "seed": int(args.seed),
        "rmse_max": float(args.rmse_max),
        "n_pass_samples_input": int(len(pass_rows)),
        "n_dropped_samples": int(len(dropped_rows)),
        "n_pairs_all": int(len(all_rows)),
        "n_pairs_train": int(len(train_rows)),
        "n_pairs_val": int(len(val_rows)),
        "val_chips": sorted(list(val_chips)),
        "per_chip_samples": dict(sorted(per_chip_samples.items())),
        "per_chip_pairs": dict(sorted(per_chip_pairs.items())),
        "rmse_mean": float(np.mean(rmse_vals)) if rmse_vals else None,
        "rmse_median": float(np.median(rmse_vals)) if rmse_vals else None,
        "rmse_p90": float(np.percentile(rmse_vals, 90)) if rmse_vals else None,
        "npz_export": npz_info,
    }
    _write_json_path = output_root / "dataset_summary.json"
    _write_json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[INFO] pass samples input: {summary['n_pass_samples_input']}")
    print(f"[INFO] dropped samples: {summary['n_dropped_samples']}")
    print(f"[INFO] pairs all/train/val: {summary['n_pairs_all']}/{summary['n_pairs_train']}/{summary['n_pairs_val']}")
    print(f"[INFO] stage2_train_index.csv: {output_root / 'stage2_train_index.csv'}")
    print(f"[INFO] stage2_val_index.csv: {output_root / 'stage2_val_index.csv'}")


if __name__ == "__main__":
    main()
