#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _load_subset_frames(subset_manifest_csv: Path) -> List[Tuple[str, str]]:
    rows = list(csv.DictReader(subset_manifest_csv.open("r", encoding="utf-8")))
    seen = set()
    out: List[Tuple[str, str]] = []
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
    return sorted(out, key=lambda z: (z[0], z[1]))


def _load_pairing_table(processed_root: Path, chip_id: str) -> List[Dict[str, str]]:
    p = processed_root / chip_id / "pairing" / "paired_index.csv"
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _pick_pair_row(pair_rows: List[Dict[str, str]], frame_id: str) -> Optional[Dict[str, str]]:
    for r in pair_rows:
        if str(r.get("sample_id", "")).strip() == frame_id:
            return r
    return None


def _parse_mapping_list(text: str) -> List[int]:
    try:
        arr = ast.literal_eval(str(text))
    except Exception:
        return []
    if not isinstance(arr, list):
        return []
    out: List[int] = []
    for x in arr:
        try:
            out.append(int(x))
        except Exception:
            return []
    return out


def _load_slices(processed_root: Path, chip_id: str, frame_id: str) -> Tuple[np.ndarray, np.ndarray]:
    pred_npz = processed_root / chip_id / "pred" / frame_id / "chamber_slices.npz"
    gt_npz = processed_root / chip_id / "gt" / "gt" / "chamber_slices.npz"
    if not pred_npz.exists() or not gt_npz.exists():
        raise FileNotFoundError(f"Missing slices npz for {chip_id}/{frame_id}")
    pred = np.load(pred_npz)["slices"]
    gt = np.load(gt_npz)["slices"]
    if pred.shape[0] < 12 or gt.shape[0] < 12:
        raise RuntimeError(f"Invalid slices shape for {chip_id}/{frame_id}: pred={pred.shape}, gt={gt.shape}")
    return pred[:12], gt[:12]


def _make_panel(
    pred: np.ndarray,
    gt: np.ndarray,
    mapping: List[int],
    title: str,
    out_path: Path,
) -> None:
    # 3x4 grid, each cell = [dirty | gt(matched by mapping)]
    fig, axes = plt.subplots(3, 4, figsize=(14, 9), constrained_layout=True)
    for i in range(12):
        r, c = divmod(i, 4)
        ax = axes[r][c]
        gidx = int(mapping[i]) if i < len(mapping) else i
        gidx = max(0, min(11, gidx))
        pair = np.concatenate([pred[i], gt[gidx]], axis=1)
        ax.imshow(np.clip(pair, 0, 255).astype(np.uint8))
        ax.axis("off")
        ax.set_title(f"p{i} -> g{gidx}", fontsize=8)
    fig.suptitle(title, fontsize=10)
    _ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    processed_root = Path(args.processed_root)
    subset_manifest = Path(args.subset_manifest)
    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)

    frames = _load_subset_frames(subset_manifest)
    if args.max_per_chip > 0:
        by_chip: Dict[str, List[str]] = {}
        for chip, frame in frames:
            by_chip.setdefault(chip, []).append(frame)
        frames = []
        for chip in sorted(by_chip.keys()):
            for frame in sorted(by_chip[chip])[: int(args.max_per_chip)]:
                frames.append((chip, frame))

    manifest_rows: List[Dict[str, object]] = []
    for chip_id, frame_id in frames:
        pair_rows = _load_pairing_table(processed_root, chip_id)
        if not pair_rows:
            manifest_rows.append(
                {
                    "chip_id": chip_id,
                    "frame_id": frame_id,
                    "status": "PAIRING_TABLE_MISSING",
                    "chosen_orientation": "",
                    "margin": "",
                    "panel_path": "",
                }
            )
            continue
        rr = _pick_pair_row(pair_rows, frame_id)
        if rr is None:
            manifest_rows.append(
                {
                    "chip_id": chip_id,
                    "frame_id": frame_id,
                    "status": "PAIRING_ROW_MISSING",
                    "chosen_orientation": "",
                    "margin": "",
                    "panel_path": "",
                }
            )
            continue
        if int(float(rr.get("paired_success", "0") or 0)) != 1:
            manifest_rows.append(
                {
                    "chip_id": chip_id,
                    "frame_id": frame_id,
                    "status": "PAIRED_FAIL",
                    "chosen_orientation": rr.get("chosen_orientation", ""),
                    "margin": rr.get("margin", ""),
                    "panel_path": "",
                }
            )
            continue

        mapping = _parse_mapping_list(rr.get("mapping_pred_to_gt", ""))
        if len(mapping) != 12:
            manifest_rows.append(
                {
                    "chip_id": chip_id,
                    "frame_id": frame_id,
                    "status": "MAPPING_INVALID",
                    "chosen_orientation": rr.get("chosen_orientation", ""),
                    "margin": rr.get("margin", ""),
                    "panel_path": "",
                }
            )
            continue

        try:
            pred, gt = _load_slices(processed_root, chip_id, frame_id)
        except Exception:
            manifest_rows.append(
                {
                    "chip_id": chip_id,
                    "frame_id": frame_id,
                    "status": "SLICES_MISSING_OR_INVALID",
                    "chosen_orientation": rr.get("chosen_orientation", ""),
                    "margin": rr.get("margin", ""),
                    "panel_path": "",
                }
            )
            continue

        panel_path = out_dir / f"{chip_id}_{frame_id}_rigid_pair_panel.png"
        margin_raw = rr.get("margin", "")
        try:
            margin_val = float(margin_raw)
        except Exception:
            margin_val = float("nan")
        title = (
            f"{chip_id}/{frame_id} | rigid pairing orientation={rr.get('chosen_orientation', '')}"
            + (f" | margin={margin_val:.4f}" if np.isfinite(margin_val) else "")
        )
        _make_panel(pred, gt, mapping, title, panel_path)
        manifest_rows.append(
            {
                "chip_id": chip_id,
                "frame_id": frame_id,
                "status": "OK",
                "chosen_orientation": rr.get("chosen_orientation", ""),
                "margin": rr.get("margin", ""),
                "panel_path": str(panel_path),
            }
        )

    out_csv = out_dir / "rigid_compare_manifest.csv"
    cols = ["chip_id", "frame_id", "status", "chosen_orientation", "margin", "panel_path"]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(manifest_rows)

    ok = sum(1 for r in manifest_rows if r["status"] == "OK")
    print(
        {
            "n_frames_requested": len(frames),
            "n_ok": ok,
            "n_fail": len(manifest_rows) - ok,
            "out_dir": str(out_dir),
            "manifest": str(out_csv),
        }
    )


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export rigid dirty-vs-gt chamber comparison panels using Stage1 pairing.")
    p.add_argument("--subset-manifest", type=str, required=True, help="GAS manifest CSV (frame source list).")
    p.add_argument("--processed-root", type=str, default="data/processed")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--max-per-chip", type=int, default=0, help="0 means all frames in subset.")
    return p


if __name__ == "__main__":
    run(_parser().parse_args())
