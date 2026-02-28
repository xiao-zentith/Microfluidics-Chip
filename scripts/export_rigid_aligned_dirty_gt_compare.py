#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ARM_ORDER = ["reference", "reaction_arm_1", "reaction_arm_2", "reaction_arm_3"]
ARM_COLOR = {
    "reference": (240, 240, 240),  # white
    "reaction_arm_1": (255, 165, 0),  # orange
    "reaction_arm_2": (255, 64, 64),  # red
    "reaction_arm_3": (64, 220, 180),  # cyan-green
}


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _load_pairing_row(processed_root: Path, chip_id: str, frame_id: str) -> Optional[Dict[str, str]]:
    p = processed_root / chip_id / "pairing" / "paired_index.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(p.open("r", encoding="utf-8")))
    for r in rows:
        if str(r.get("sample_id", "")).strip() == frame_id:
            return r
    return None


def _load_manifest_rows(manifest_csv: Path) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    with manifest_csv.open("r", encoding="utf-8", newline="") as f:
        rr = csv.DictReader(f)
        for r in rr:
            d: Dict[str, object] = dict(r)
            if not d.get("frame_id") and d.get("image_id"):
                d["frame_id"] = str(d["image_id"]).replace(".jpg", "")
            for k in ["bbox_x", "bbox_y", "bbox_w", "bbox_h", "chamber_index_in_arm"]:
                try:
                    d[k] = int(float(str(d.get(k, "0") or "0")))
                except Exception:
                    d[k] = 0
            cgid = str(d.get("chamber_global_id", ""))
            try:
                local_idx = int(cgid.split(":")[-1])
            except Exception:
                local_idx = 0
            d["chamber_local_index"] = local_idx
            d["chamber_pred_idx"] = local_idx - 1
            out.append(d)
    return out


def _load_frame_rows(manifest_rows: List[Dict[str, object]], chip_id: str, frame_id: str) -> List[Dict[str, object]]:
    return [r for r in manifest_rows if str(r.get("chip_id", "")) == chip_id and str(r.get("frame_id", "")) == frame_id]


def _rotate_image(img: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    c = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(c, angle_deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _try_ecc_alignment(src_bgr: np.ndarray, dst_bgr: np.ndarray) -> Tuple[bool, Optional[np.ndarray], Optional[float], str]:
    src = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    dst = cv2.cvtColor(dst_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-6)
    try:
        cc, warp = cv2.findTransformECC(dst, src, warp, cv2.MOTION_EUCLIDEAN, criteria, None, 1)
        return True, warp, float(cc), "OK"
    except cv2.error as e:
        return False, None, None, f"ECC_FAIL:{e.__class__.__name__}"


def _warp_to_dst(src_bgr: np.ndarray, warp: np.ndarray, dst_shape_hw: Tuple[int, int]) -> np.ndarray:
    h, w = dst_shape_hw
    return cv2.warpAffine(
        src_bgr,
        warp,
        (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT,
    )


def _draw_boxes(
    img_bgr: np.ndarray,
    rows: List[Dict[str, object]],
    show_text: bool = False,
    thickness: int = 2,
) -> np.ndarray:
    out = img_bgr.copy()
    for r in rows:
        x = int(r.get("bbox_x", 0))
        y = int(r.get("bbox_y", 0))
        w = int(r.get("bbox_w", 0))
        h = int(r.get("bbox_h", 0))
        arm = str(r.get("arm_id", "unknown"))
        color = ARM_COLOR.get(arm, (128, 128, 128))
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
        if show_text:
            idx = int(r.get("chamber_index_in_arm", 0) or 0)
            label = f"{arm}:{idx}"
            cv2.putText(
                out,
                label,
                (x, max(15, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
    return out


def _to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _crop_safe(img: np.ndarray, x: int, y: int, w: int, h: int, pad: int = 2) -> np.ndarray:
    hh, ww = img.shape[:2]
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(ww, x + w + pad)
    y1 = min(hh, y + h + pad)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((16, 16, 3), dtype=np.uint8)
    return img[y0:y1, x0:x1]


def _save_overlay_panel(
    chip_id: str,
    frame_id: str,
    dirty_boxed: np.ndarray,
    gt_boxed: np.ndarray,
    out_path: Path,
    angle_raw: int,
    angle_used: int,
    ecc_cc: Optional[float],
) -> None:
    _ensure_dir(out_path.parent)
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    ax[0].imshow(_to_rgb(dirty_boxed))
    ax[0].set_title("dirty + GAS boxes")
    ax[0].axis("off")
    ax[1].imshow(_to_rgb(gt_boxed))
    ax[1].set_title("gt_aligned + GAS boxes")
    ax[1].axis("off")
    cc_text = f"{ecc_cc:.4f}" if ecc_cc is not None and np.isfinite(ecc_cc) else "nan"
    fig.suptitle(f"{chip_id}/{frame_id} | paired_angle={angle_raw} | used_angle={angle_used} | ecc_cc={cc_text}", fontsize=11)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_identity_mosaic(
    chip_id: str,
    frame_id: str,
    rows: List[Dict[str, object]],
    dirty_bgr: np.ndarray,
    gt_aligned_bgr: np.ndarray,
    out_path: Path,
) -> None:
    _ensure_dir(out_path.parent)
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), constrained_layout=True)
    for ridx in range(3):
        for cidx, arm in enumerate(ARM_ORDER):
            ax = axes[ridx][cidx]
            rr = [
                r
                for r in rows
                if str(r.get("arm_id", "")) == arm and int(r.get("chamber_index_in_arm", 0) or 0) == (ridx + 1)
            ]
            if not rr:
                pair = np.zeros((24, 48, 3), dtype=np.uint8)
            else:
                r = rr[0]
                x = int(r.get("bbox_x", 0))
                y = int(r.get("bbox_y", 0))
                w = int(r.get("bbox_w", 0))
                h = int(r.get("bbox_h", 0))
                d = _crop_safe(dirty_bgr, x, y, w, h, pad=2)
                g = _crop_safe(gt_aligned_bgr, x, y, w, h, pad=2)
                # pad to same size before concat
                hh = max(d.shape[0], g.shape[0])
                ww_d = d.shape[1]
                ww_g = g.shape[1]
                d_pad = np.zeros((hh, ww_d, 3), dtype=np.uint8)
                g_pad = np.zeros((hh, ww_g, 3), dtype=np.uint8)
                d_pad[: d.shape[0], : d.shape[1]] = d
                g_pad[: g.shape[0], : g.shape[1]] = g
                pair = np.concatenate([d_pad, g_pad], axis=1)
            ax.imshow(_to_rgb(pair))
            ax.axis("off")
            if ridx == 0:
                ax.set_title(arm.replace("reaction_", "arm_"), fontsize=9)
            if cidx == 0:
                ax.set_ylabel(f"idx{ridx+1}", fontsize=9)
    fig.suptitle(f"{chip_id}/{frame_id} | dirty(left) vs gt_aligned(right) by arm+index", fontsize=11)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _parse_frames_arg(frames: Sequence[str]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for x in frames:
        t = str(x).strip()
        if not t:
            continue
        if ":" not in t:
            continue
        chip, frame = t.split(":", 1)
        out.append((chip.strip(), frame.strip()))
    return out


def _parse_frames_csv(frames_csv: Path) -> List[Tuple[str, str]]:
    rows = list(csv.DictReader(frames_csv.open("r", encoding="utf-8", newline="")))
    out: List[Tuple[str, str]] = []
    seen = set()
    for r in rows:
        chip = str(r.get("chip_id", "")).strip()
        frame = str(r.get("frame_id", "")).strip()
        if not chip or not frame:
            continue
        key = (chip, frame)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def run(args: argparse.Namespace) -> None:
    manifest_path = Path(args.manifest_csv)
    raw_root = Path(args.raw_root)
    processed_root = Path(args.processed_root)
    out_dir = Path(args.out_dir)
    overlay_dir = out_dir / "overlays_rigid_aligned"
    mosaic_dir = out_dir / "identity_pair_mosaics"
    _ensure_dir(overlay_dir)
    _ensure_dir(mosaic_dir)

    manifest_rows = _load_manifest_rows(manifest_path)

    if args.frames_csv:
        frames = _parse_frames_csv(Path(args.frames_csv))
    elif args.frames:
        frames = _parse_frames_arg(args.frames)
    else:
        frames = sorted({(str(r.get("chip_id", "")), str(r.get("frame_id", ""))) for r in manifest_rows})

    rows_out: List[Dict[str, object]] = []
    for chip_id, frame_id in frames:
        sub = _load_frame_rows(manifest_rows, chip_id, frame_id)
        if not sub:
            rows_out.append(
                {
                    "chip_id": chip_id,
                    "frame_id": frame_id,
                    "status": "MANIFEST_ROWS_MISSING",
                    "pairing_status": "",
                    "paired_angle": "",
                    "used_angle": "",
                    "ecc_cc": "",
                    "overlay_path": "",
                    "mosaic_path": "",
                }
            )
            continue
        dirty_path = raw_root / chip_id / f"{frame_id}.jpg"
        gt_path = raw_root / chip_id / "gt.jpg"
        if not dirty_path.exists() or not gt_path.exists():
            rows_out.append(
                {
                    "chip_id": chip_id,
                    "frame_id": frame_id,
                    "status": "RAW_IMAGE_MISSING",
                    "pairing_status": "",
                    "paired_angle": "",
                    "used_angle": "",
                    "ecc_cc": "",
                    "overlay_path": "",
                    "mosaic_path": "",
                }
            )
            continue
        pairing = _load_pairing_row(processed_root, chip_id, frame_id)
        if pairing is None:
            rows_out.append(
                {
                    "chip_id": chip_id,
                    "frame_id": frame_id,
                    "status": "PAIRING_ROW_MISSING",
                    "pairing_status": "",
                    "paired_angle": "",
                    "used_angle": "",
                    "ecc_cc": "",
                    "overlay_path": "",
                    "mosaic_path": "",
                }
            )
            continue
        paired_success = int(float(pairing.get("paired_success", "0") or 0)) == 1
        if not paired_success:
            rows_out.append(
                {
                    "chip_id": chip_id,
                    "frame_id": frame_id,
                    "status": "PAIRED_FAIL",
                    "pairing_status": "FAIL",
                    "paired_angle": pairing.get("chosen_orientation", ""),
                    "used_angle": "",
                    "ecc_cc": "",
                    "overlay_path": "",
                    "mosaic_path": "",
                }
            )
            continue

        dirty_bgr = cv2.imread(str(dirty_path), cv2.IMREAD_COLOR)
        gt_bgr = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
        if dirty_bgr is None or gt_bgr is None:
            rows_out.append(
                {
                    "chip_id": chip_id,
                    "frame_id": frame_id,
                    "status": "RAW_IMAGE_READ_FAIL",
                    "pairing_status": "OK",
                    "paired_angle": pairing.get("chosen_orientation", ""),
                    "used_angle": "",
                    "ecc_cc": "",
                    "overlay_path": "",
                    "mosaic_path": "",
                }
            )
            continue

        try:
            angle_raw = int(float(pairing.get("chosen_orientation", "0") or 0))
        except Exception:
            angle_raw = 0
        candidates = [angle_raw, (-angle_raw) % 360]
        best = None
        for ang in candidates:
            gt_rot = _rotate_image(gt_bgr, float(ang))
            ok, warp, cc, _ = _try_ecc_alignment(gt_rot, dirty_bgr)
            if not ok or warp is None:
                continue
            if best is None or (cc is not None and cc > best[0]):
                best = (float(cc), int(ang), warp, gt_rot)

        if best is None:
            rows_out.append(
                {
                    "chip_id": chip_id,
                    "frame_id": frame_id,
                    "status": "ECC_ALIGN_FAIL",
                    "pairing_status": "OK",
                    "paired_angle": angle_raw,
                    "used_angle": "",
                    "ecc_cc": "",
                    "overlay_path": "",
                    "mosaic_path": "",
                }
            )
            continue

        ecc_cc, angle_used, warp, gt_rot = best
        gt_aligned = _warp_to_dst(gt_rot, warp, dirty_bgr.shape[:2])

        dirty_boxed = _draw_boxes(dirty_bgr, sub, show_text=False)
        gt_boxed = _draw_boxes(gt_aligned, sub, show_text=False)
        overlay_path = overlay_dir / f"{chip_id}_{frame_id}_rigid_overlay.png"
        mosaic_path = mosaic_dir / f"{chip_id}_{frame_id}_identity_mosaic.png"
        _save_overlay_panel(chip_id, frame_id, dirty_boxed, gt_boxed, overlay_path, angle_raw, angle_used, ecc_cc)
        _save_identity_mosaic(chip_id, frame_id, sub, dirty_bgr, gt_aligned, mosaic_path)

        rows_out.append(
            {
                "chip_id": chip_id,
                "frame_id": frame_id,
                "status": "OK",
                "pairing_status": "OK",
                "paired_angle": angle_raw,
                "used_angle": angle_used,
                "ecc_cc": ecc_cc,
                "overlay_path": str(overlay_path),
                "mosaic_path": str(mosaic_path),
            }
        )

    out_csv = out_dir / "rigid_aligned_compare_manifest.csv"
    cols = ["chip_id", "frame_id", "status", "pairing_status", "paired_angle", "used_angle", "ecc_cc", "overlay_path", "mosaic_path"]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows_out)
    ok = sum(1 for r in rows_out if r["status"] == "OK")
    print(
        {
            "n_frames": len(rows_out),
            "n_ok": ok,
            "n_fail": len(rows_out) - ok,
            "manifest": str(out_csv),
            "overlay_dir": str(overlay_dir),
            "mosaic_dir": str(mosaic_dir),
        }
    )


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export rigid-aligned dirty/gt compares with identity-by-arm mosaics.")
    p.add_argument("--manifest-csv", type=str, required=True, help="GAS physics manifest CSV")
    p.add_argument("--raw-root", type=str, default="data/stage2_correction/microfluidics_v2/raw")
    p.add_argument("--processed-root", type=str, default="data/processed")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument(
        "--frames",
        nargs="*",
        default=[],
        help="Optional subset in format chip006:dirty_01 chip008:dirty_03 ...",
    )
    p.add_argument("--frames-csv", type=str, default="", help="Optional CSV with chip_id,frame_id columns.")
    return p


if __name__ == "__main__":
    run(_parser().parse_args())
