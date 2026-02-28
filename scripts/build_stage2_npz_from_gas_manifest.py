#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ARM_ORDER = ["reaction_arm_1", "reaction_arm_2", "reaction_arm_3"]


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
            d["source_path"] = str(d.get("source_path", "")).strip()
            for k in ["bbox_x", "bbox_y", "bbox_w", "bbox_h", "chamber_index_in_arm", "class_id"]:
                try:
                    d[k] = int(float(str(d.get(k, "0") or "0")))
                except Exception:
                    d[k] = 0
            rows.append(d)
    return rows


def _load_stage1_affine(path: Path) -> np.ndarray:
    obj = json.loads(path.read_text(encoding="utf-8"))
    m = np.asarray(obj["transform_params"]["matrix"], dtype=np.float32)
    if m.shape != (2, 3):
        raise ValueError(f"invalid matrix shape: {m.shape}, path={path}")
    h = np.eye(3, dtype=np.float32)
    h[:2, :] = m
    return h


def _warp_gt_to_dirty(gt_bgr: np.ndarray, h_gt_to_dirty: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
    h, w = out_hw
    return cv2.warpAffine(
        gt_bgr,
        h_gt_to_dirty[:2, :].astype(np.float32),
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _crop_reflect_square_resize(
    img: np.ndarray,
    bbox_xywh: Tuple[int, int, int, int],
    out_hw: Tuple[int, int],
    margin_scale: float,
) -> np.ndarray:
    x, y, w, h = bbox_xywh
    h_img, w_img = img.shape[:2]
    cx = float(x) + 0.5 * float(w)
    cy = float(y) + 0.5 * float(h)
    side = float(max(1.0, max(float(w), float(h)) * float(margin_scale)))
    x1 = cx - 0.5 * side
    y1 = cy - 0.5 * side
    x2 = cx + 0.5 * side
    y2 = cy + 0.5 * side

    ix1 = int(np.floor(x1))
    iy1 = int(np.floor(y1))
    ix2 = int(np.ceil(x2))
    iy2 = int(np.ceil(y2))

    pad_l = max(0, -ix1)
    pad_t = max(0, -iy1)
    pad_r = max(0, ix2 - w_img)
    pad_b = max(0, iy2 - h_img)

    if pad_l or pad_t or pad_r or pad_b:
        work = cv2.copyMakeBorder(
            img,
            pad_t,
            pad_b,
            pad_l,
            pad_r,
            borderType=cv2.BORDER_REFLECT_101,
        )
    else:
        work = img

    nx1 = ix1 + pad_l
    ny1 = iy1 + pad_t
    nx2 = ix2 + pad_l
    ny2 = iy2 + pad_t
    patch = work[ny1:ny2, nx1:nx2]
    if patch.size == 0:
        patch = np.zeros((max(2, out_hw[0]), max(2, out_hw[1]), 3), dtype=np.uint8)
    out = cv2.resize(patch, (int(out_hw[1]), int(out_hw[0])), interpolation=cv2.INTER_LINEAR)
    return out


def _draw_overlay(
    dirty_bgr: np.ndarray,
    gt_aligned_bgr: np.ndarray,
    frame_rows: Sequence[Dict[str, Any]],
    out_path: Path,
    title: str,
) -> None:
    _ensure_dir(out_path.parent)
    colors = {
        "reference": "#D9D9D9",
        "reaction_arm_1": "#FF9F1C",
        "reaction_arm_2": "#E71D36",
        "reaction_arm_3": "#2EC4B6",
    }
    dirty_rgb = cv2.cvtColor(dirty_bgr, cv2.COLOR_BGR2RGB)
    gt_rgb = cv2.cvtColor(gt_aligned_bgr, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    ax[0].imshow(dirty_rgb)
    ax[0].set_title("dirty + GAS boxes")
    ax[0].axis("off")
    ax[1].imshow(gt_rgb)
    ax[1].set_title("gt_aligned + same GAS boxes")
    ax[1].axis("off")
    for i, r in enumerate(frame_rows):
        c = colors.get(str(r.get("arm_id", "")), "#999999")
        x, y, w, h = int(r["bbox_x"]), int(r["bbox_y"]), int(r["bbox_w"]), int(r["bbox_h"])
        for a in ax:
            rect = plt.Rectangle((x, y), w, h, fill=False, linewidth=1.8, edgecolor=c)
            a.add_patch(rect)
            a.text(
                x,
                max(0, y - 3),
                f"{i+1}",
                color=c,
                fontsize=6,
                bbox=dict(facecolor="black", alpha=0.35, pad=1),
            )
    fig.suptitle(title, fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_pair_mosaic(
    dirty_bgr: np.ndarray,
    gt_aligned_bgr: np.ndarray,
    rows: Sequence[Dict[str, Any]],
    out_path: Path,
    title: str,
    out_hw: Tuple[int, int],
    margin_scale: float,
) -> None:
    _ensure_dir(out_path.parent)
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), constrained_layout=True)
    for ridx in range(3):
        for cidx in range(4):
            ax = axes[ridx][cidx]
            if cidx == 0:
                arm = "reference"
            else:
                arm = ARM_ORDER[cidx - 1]
            rr = [
                r
                for r in rows
                if str(r.get("arm_id", "")) == arm and int(r.get("chamber_index_in_arm", 0) or 0) == (ridx + 1)
            ]
            if rr:
                r = rr[0]
                b = (int(r["bbox_x"]), int(r["bbox_y"]), int(r["bbox_w"]), int(r["bbox_h"]))
                d = _crop_reflect_square_resize(dirty_bgr, b, out_hw=out_hw, margin_scale=margin_scale)
                g = _crop_reflect_square_resize(gt_aligned_bgr, b, out_hw=out_hw, margin_scale=margin_scale)
                pair = np.concatenate([d, g], axis=1)
            else:
                pair = np.zeros((out_hw[0], out_hw[1] * 2, 3), dtype=np.uint8)
            ax.imshow(cv2.cvtColor(pair, cv2.COLOR_BGR2RGB))
            ax.axis("off")
            if ridx == 0:
                ax.set_title(arm, fontsize=9)
            if cidx == 0:
                ax.set_ylabel(f"idx{ridx+1}", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_dataset(args: argparse.Namespace) -> None:
    manifest_rows = _read_manifest(Path(args.manifest_csv))
    if not manifest_rows:
        raise RuntimeError(f"manifest empty: {args.manifest_csv}")

    chip_filter = set(args.chips) if args.chips else None
    by_frame: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in manifest_rows:
        chip = str(r.get("chip_id", ""))
        frame = str(r.get("frame_id", ""))
        if not chip or not frame:
            continue
        if chip_filter is not None and chip not in chip_filter:
            continue
        by_frame[(chip, frame)].append(r)

    frame_keys = sorted(by_frame.keys())
    if int(args.max_frames) > 0:
        frame_keys = frame_keys[: int(args.max_frames)]

    target_list: List[np.ndarray] = []
    ref_list: List[np.ndarray] = []
    label_list: List[np.ndarray] = []

    trace_chip_id: List[str] = []
    trace_frame_id: List[str] = []
    trace_arm_id: List[str] = []
    trace_chamber_index: List[int] = []
    trace_chamber_global_id: List[str] = []
    trace_gt_index: List[int] = []
    trace_is_augmented: List[int] = []

    frame_summary_rows: List[Dict[str, Any]] = []
    sample_rows: List[Dict[str, Any]] = []
    skip_reasons: Counter[str] = Counter()

    raw_root = Path(args.raw_root)
    processed_root = Path(args.processed_root)
    out_hw = (int(args.slice_h), int(args.slice_w))
    margin_scale = float(args.crop_margin_scale)

    vis_overlay_dir = Path(args.out_dir) / "review_pack" / "overlays_stage1lite_manifest"
    vis_mosaic_dir = Path(args.out_dir) / "review_pack" / "pair_mosaics_stage1lite_manifest"

    for chip, frame in frame_keys:
        rows = by_frame[(chip, frame)]
        rows = sorted(
            rows,
            key=lambda z: (
                0 if str(z.get("arm_id", "")) == "reference" else 1,
                str(z.get("arm_id", "")),
                int(z.get("chamber_index_in_arm", 0)),
            ),
        )

        dirty_path = raw_root / chip / f"{frame}.jpg"
        gt_path = raw_root / chip / "gt.jpg"
        md_path = processed_root / chip / "pred" / frame / "stage1_metadata.json"
        mg_path = processed_root / chip / "gt" / "gt" / "stage1_metadata.json"

        if not dirty_path.exists() or not gt_path.exists():
            reason = "RAW_IMAGE_MISSING"
            skip_reasons[reason] += 1
            frame_summary_rows.append(
                {"chip_id": chip, "frame_id": frame, "status": "SKIP", "skip_reason": reason, "n_exported": 0}
            )
            continue
        if not md_path.exists() or not mg_path.exists():
            reason = "STAGE1_MATRIX_MISSING"
            skip_reasons[reason] += 1
            frame_summary_rows.append(
                {"chip_id": chip, "frame_id": frame, "status": "SKIP", "skip_reason": reason, "n_exported": 0}
            )
            continue

        dirty_bgr = cv2.imread(str(dirty_path), cv2.IMREAD_COLOR)
        gt_bgr = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
        if dirty_bgr is None or gt_bgr is None:
            reason = "RAW_IMAGE_READ_FAIL"
            skip_reasons[reason] += 1
            frame_summary_rows.append(
                {"chip_id": chip, "frame_id": frame, "status": "SKIP", "skip_reason": reason, "n_exported": 0}
            )
            continue

        try:
            md = _load_stage1_affine(md_path)
            mg = _load_stage1_affine(mg_path)
            h_map = np.linalg.inv(mg) @ md  # dirty_raw -> gt_raw
            h_gt_to_dirty = np.linalg.inv(h_map)  # gt_raw -> dirty_raw
        except Exception as e:
            reason = f"STAGE1_MATRIX_INVALID:{type(e).__name__}"
            skip_reasons[reason] += 1
            frame_summary_rows.append(
                {"chip_id": chip, "frame_id": frame, "status": "SKIP", "skip_reason": reason, "n_exported": 0}
            )
            continue

        gt_aligned = _warp_gt_to_dirty(gt_bgr, h_gt_to_dirty, out_hw=dirty_bgr.shape[:2])

        refs = [r for r in rows if str(r.get("arm_id", "")) == "reference"]
        reacts = [r for r in rows if str(r.get("arm_id", "")) in ARM_ORDER]
        refs = sorted(refs, key=lambda z: int(z.get("chamber_index_in_arm", 0)))
        reacts = sorted(
            reacts,
            key=lambda z: (ARM_ORDER.index(str(z.get("arm_id", ""))), int(z.get("chamber_index_in_arm", 0))),
        )

        complete_ref = [int(r.get("chamber_index_in_arm", 0)) for r in refs] == [1, 2, 3]
        complete_react = len(reacts) == 9 and all(
            sum(
                1
                for r in reacts
                if str(r.get("arm_id", "")) == arm and int(r.get("chamber_index_in_arm", 0)) == idx
            )
            == 1
            for arm in ARM_ORDER
            for idx in (1, 2, 3)
        )
        if bool(args.require_complete_frame) and (not complete_ref or not complete_react):
            reason = "INCOMPLETE_ARM_INDEX_SET"
            skip_reasons[reason] += 1
            frame_summary_rows.append(
                {"chip_id": chip, "frame_id": frame, "status": "SKIP", "skip_reason": reason, "n_exported": 0}
            )
            continue

        # Build reference 9ch from dirty.
        ref_crops: List[np.ndarray] = []
        for r in refs[:3]:
            b = (int(r["bbox_x"]), int(r["bbox_y"]), int(r["bbox_w"]), int(r["bbox_h"]))
            ref_crops.append(_crop_reflect_square_resize(dirty_bgr, b, out_hw=out_hw, margin_scale=margin_scale))
        if len(ref_crops) != 3:
            reason = "REFERENCE_CROP_FAIL"
            skip_reasons[reason] += 1
            frame_summary_rows.append(
                {"chip_id": chip, "frame_id": frame, "status": "SKIP", "skip_reason": reason, "n_exported": 0}
            )
            continue
        ref_stack = np.concatenate(ref_crops, axis=2).astype(np.float32) / 255.0  # H,W,9

        exported = 0
        for ridx, r in enumerate(reacts):
            b = (int(r["bbox_x"]), int(r["bbox_y"]), int(r["bbox_w"]), int(r["bbox_h"]))
            signal = _crop_reflect_square_resize(dirty_bgr, b, out_hw=out_hw, margin_scale=margin_scale).astype(np.float32) / 255.0
            target = _crop_reflect_square_resize(gt_aligned, b, out_hw=out_hw, margin_scale=margin_scale).astype(np.float32) / 255.0
            if signal.shape != (out_hw[0], out_hw[1], 3) or target.shape != (out_hw[0], out_hw[1], 3):
                continue

            target_list.append(signal)  # NOTE: stage2 contract target_in means dirty signal input
            ref_list.append(ref_stack)
            label_list.append(target)  # NOTE: labels means GT target

            trace_chip_id.append(chip)
            trace_frame_id.append(frame)
            trace_arm_id.append(str(r.get("arm_id", "")))
            trace_chamber_index.append(int(r.get("chamber_index_in_arm", 0)))
            trace_chamber_global_id.append(str(r.get("chamber_global_id", "")))
            trace_gt_index.append(int(ridx))
            trace_is_augmented.append(0)

            sample_rows.append(
                {
                    "chip_id": chip,
                    "frame_id": frame,
                    "arm_id": str(r.get("arm_id", "")),
                    "chamber_index_in_arm": int(r.get("chamber_index_in_arm", 0)),
                    "chamber_global_id": str(r.get("chamber_global_id", "")),
                    "bbox_x": int(r["bbox_x"]),
                    "bbox_y": int(r["bbox_y"]),
                    "bbox_w": int(r["bbox_w"]),
                    "bbox_h": int(r["bbox_h"]),
                    "source_path": str(r.get("source_path", "")),
                    "match_method": str(r.get("match_method", "")),
                    "transform_type": str(r.get("transform_type", "")),
                    "max_abs_signal_target": float(np.max(np.abs(signal - target))),
                }
            )
            exported += 1

        frame_summary_rows.append(
            {"chip_id": chip, "frame_id": frame, "status": "OK", "skip_reason": "", "n_exported": exported}
        )

        # lightweight review visualizations
        if int(args.max_vis_per_chip) > 0:
            chip_ok_count = sum(
                1 for rr in frame_summary_rows if rr["chip_id"] == chip and rr["status"] == "OK"
            )
            if chip_ok_count <= int(args.max_vis_per_chip):
                _draw_overlay(
                    dirty_bgr=dirty_bgr,
                    gt_aligned_bgr=gt_aligned,
                    frame_rows=rows,
                    out_path=vis_overlay_dir / f"{chip}_{frame}_overlay_stage1lite_manifest.png",
                    title=f"{chip}/{frame} | GT warped by stage1 affine, boxes from GAS manifest",
                )
                _save_pair_mosaic(
                    dirty_bgr=dirty_bgr,
                    gt_aligned_bgr=gt_aligned,
                    rows=rows,
                    out_path=vis_mosaic_dir / f"{chip}_{frame}_mosaic_stage1lite_manifest.png",
                    title=f"{chip}/{frame} | dirty(left) vs gt_aligned(right), same chamber bbox",
                    out_hw=out_hw,
                    margin_scale=margin_scale,
                )

    if not target_list:
        raise RuntimeError("No exported samples. Check manifest coverage / matrix existence / frame completeness.")

    target_in = np.asarray(target_list, dtype=np.float32)
    ref_in = np.asarray(ref_list, dtype=np.float32)
    labels = np.asarray(label_list, dtype=np.float32)
    trace_gt_index_arr = np.asarray(trace_gt_index, dtype=np.int32)
    trace_is_augmented_arr = np.asarray(trace_is_augmented, dtype=np.uint8)
    trace_chamber_index_arr = np.asarray(trace_chamber_index, dtype=np.int32)

    out_npz = Path(args.out_npz)
    _ensure_dir(out_npz.parent)
    np.savez_compressed(
        out_npz,
        target_in=target_in,
        ref_in=ref_in,
        labels=labels,
        trace_chip_id=np.asarray(trace_chip_id),
        trace_frame_id=np.asarray(trace_frame_id),
        trace_arm_id=np.asarray(trace_arm_id),
        trace_chamber_index_in_arm=trace_chamber_index_arr,
        trace_chamber_global_id=np.asarray(trace_chamber_global_id),
        trace_gt_index=trace_gt_index_arr,
        trace_is_augmented=trace_is_augmented_arr,
    )

    out_root = Path(args.out_dir)
    _ensure_dir(out_root)
    frame_csv = out_root / "frame_build_status.csv"
    sample_csv = out_root / "sample_index.csv"
    with frame_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["chip_id", "frame_id", "status", "skip_reason", "n_exported"])
        w.writeheader()
        w.writerows(frame_summary_rows)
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
        "n_frames_ok": int(sum(1 for r in frame_summary_rows if r["status"] == "OK")),
        "n_frames_skipped": int(sum(1 for r in frame_summary_rows if r["status"] != "OK")),
        "skip_reasons": {k: int(v) for k, v in skip_reasons.items()},
        "n_samples": int(target_in.shape[0]),
        "shape_target_in": [int(x) for x in target_in.shape],
        "shape_ref_in": [int(x) for x in ref_in.shape],
        "shape_labels": [int(x) for x in labels.shape],
        "chips": sorted(set(trace_chip_id)),
        "slice_hw": [int(out_hw[0]), int(out_hw[1])],
        "crop_margin_scale": float(margin_scale),
        "note": "Channel order follows cv2 BGR convention for compatibility with existing stage2 datasets.",
    }
    (out_root / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"frame_status_csv: {frame_csv}")
    print(f"sample_index_csv: {sample_csv}")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build Stage2 NPZ from GAS manifest using stage1 affine alignment.")
    p.add_argument("--manifest-csv", type=str, required=True)
    p.add_argument("--raw-root", type=str, default="data/stage2_correction/microfluidics_v2/raw")
    p.add_argument("--processed-root", type=str, default="data/processed")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--out-npz", type=str, required=True)
    p.add_argument("--chips", nargs="*", default=[])
    p.add_argument("--max-frames", type=int, default=0, help="0 means all frames.")
    p.add_argument("--slice-h", type=int, default=96)
    p.add_argument("--slice-w", type=int, default=96)
    p.add_argument("--crop-margin-scale", type=float, default=1.15)
    p.add_argument("--require-complete-frame", action="store_true", default=True)
    p.add_argument("--max-vis-per-chip", type=int, default=4)
    return p


if __name__ == "__main__":
    build_dataset(_parser().parse_args())
