#!/usr/bin/env python3
"""
Build Stage2 paired index from Stage1 PASS samples.

Pipeline:
1) Read stage1_pass.csv
2) Group by chip and run offline_orientation_pairing.py (0/90/180/270)
3) Drop low-margin samples
4) Export stage2_train_index.csv / stage2_val_index.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


ORDER_FALLBACK: Tuple[str, ...] = (
    "R1", "R2", "R3",
    "D1", "D2", "D3",
    "L1", "L2", "L3",
    "U1", "U2", "U3",
)


def _safe_float(v: Any, default: float = float("nan")) -> float:
    try:
        x = float(v)
        if np.isfinite(x):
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
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [dict(r) for r in reader]


def _load_stage1_pass(stage1_pass_csv: Path) -> List[Dict[str, Any]]:
    rows = _read_csv_rows(stage1_pass_csv)
    out: List[Dict[str, Any]] = []
    for r in rows:
        chip_id = str(r.get("chip_id", "")).strip()
        sample_id = str(r.get("sample_id", "")).strip()
        slice_dir = Path(str(r.get("slice_dir", "")).strip())
        npz_path = Path(str(r.get("npz_path", "")).strip())
        if not chip_id or not sample_id:
            continue
        if not npz_path.exists():
            continue
        sample_dir = npz_path.parent
        out.append(
            {
                "chip_id": chip_id,
                "sample_id": sample_id,
                "image_path": str(r.get("image_path", "")),
                "slice_dir": str(slice_dir),
                "npz_path": str(npz_path),
                "sample_dir": str(sample_dir),
            }
        )
    out.sort(key=lambda x: (x["chip_id"], x["sample_id"]))
    return out


def _candidate_chip_dirs(gt_root: Path, chip_id: str) -> List[Path]:
    cands = [
        gt_root / chip_id,
        gt_root / chip_id.lower(),
        gt_root / chip_id.upper(),
        gt_root / chip_id.replace("Chip", "chip"),
        gt_root / chip_id.replace("chip", "Chip"),
    ]
    uniq: List[Path] = []
    seen: set[str] = set()
    for c in cands:
        k = str(c)
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    return uniq


def _find_gt_run_dir(gt_root: Path, chip_id: str) -> Optional[Path]:
    dirs: List[Path] = []
    for chip_dir in _candidate_chip_dirs(gt_root, chip_id):
        if not chip_dir.exists():
            continue
        if (chip_dir / "chamber_slices.npz").exists():
            dirs.append(chip_dir)
        for p in sorted(chip_dir.rglob("chamber_slices.npz")):
            dirs.append(p.parent)

    if not dirs:
        return None

    # deterministic preference: path contains "gt" first, else shortest path depth, then lexicographic
    dirs_uniq = sorted(set(dirs), key=lambda p: str(p))
    dirs_uniq.sort(
        key=lambda p: (
            0 if "gt" in str(p).lower() else 1,
            len(p.parts),
            str(p),
        )
    )
    return dirs_uniq[0]


def _load_npz_slices(npz_path: Path) -> np.ndarray:
    with np.load(npz_path) as payload:
        if "slices" in payload:
            arr = payload["slices"]
        else:
            arr = payload[payload.files[0]]
    arr = np.asarray(arr)
    if arr.ndim != 4 or arr.shape[0] < 12:
        raise RuntimeError(f"Invalid slices npz: {npz_path}, shape={arr.shape}")
    return arr[:12]


def _load_chamber_ids(run_dir: Path, n_slices: int = 12) -> List[str]:
    meta = _read_json(run_dir / "stage1_metadata.json")

    # new gated stage1 format
    out_blk = meta.get("output", {}) if isinstance(meta.get("output"), dict) else {}
    ids = out_blk.get("chamber_id_order")
    if isinstance(ids, list) and len(ids) >= n_slices:
        return [str(x) for x in ids[:n_slices]]

    # fallback: existing metadata fields
    if isinstance(meta.get("chamber_id_order"), list) and len(meta["chamber_id_order"]) >= n_slices:
        return [str(x) for x in meta["chamber_id_order"][:n_slices]]

    qm = meta.get("quality_metrics", {}) if isinstance(meta.get("quality_metrics"), dict) else {}
    tpl = qm.get("template_ids")
    if isinstance(tpl, list) and len(tpl) >= n_slices:
        return [str(x) for x in tpl[:n_slices]]

    return [str(x) for x in ORDER_FALLBACK[:n_slices]]


def _ensure_slice_pngs(run_dir: Path) -> Tuple[List[Path], List[str]]:
    npz_path = run_dir / "chamber_slices.npz"
    slices = _load_npz_slices(npz_path)
    n = int(slices.shape[0])
    ids = _load_chamber_ids(run_dir=run_dir, n_slices=n)
    if len(ids) < n:
        ids = ids + [f"S{i}" for i in range(len(ids), n)]

    out_dir = run_dir / "slices"
    out_dir.mkdir(parents=True, exist_ok=True)

    idx_paths: List[Path] = []
    for i in range(n):
        sid = str(ids[i])
        p = out_dir / f"{sid}.png"
        if not p.exists():
            cv2.imwrite(str(p), slices[i])
        idx_paths.append(p)
    return idx_paths, ids


def _safe_link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    try:
        os.symlink(src, dst)
    except Exception:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def _parse_mapping(text: str) -> List[int]:
    try:
        arr = json.loads(text)
        if isinstance(arr, list):
            return [int(x) for x in arr]
    except Exception:
        pass
    return []


def _split_train_val(
    pairs: Sequence[Dict[str, Any]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    keys = sorted({(str(r["chip_id"]), str(r["sample_id"])) for r in pairs})
    rnd = random.Random(int(seed))
    rnd.shuffle(keys)
    n_val = int(round(len(keys) * float(val_ratio)))
    n_val = max(0, min(len(keys), n_val))
    val_keys = set(keys[:n_val])

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    for r in pairs:
        k = (str(r["chip_id"]), str(r["sample_id"]))
        rr = dict(r)
        if k in val_keys:
            rr["split"] = "val"
            val_rows.append(rr)
        else:
            rr["split"] = "train"
            train_rows.append(rr)
    return train_rows, val_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage2 index from Stage1 PASS + Stage1.5 pairing")
    parser.add_argument("--stage1-pass-csv", type=Path, required=True)
    parser.add_argument("--gt-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pairing-margin-thr", type=float, default=0.10)
    parser.add_argument("--pairing-reference-arm-weight", type=float, default=1.5)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    parser.add_argument(
        "--offline-pairing-script",
        type=Path,
        default=Path("scripts/offline_orientation_pairing.py"),
    )
    parser.add_argument("--key-cases-limit", type=int, default=30)
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    pass_rows = _load_stage1_pass(args.stage1_pass_csv.resolve())
    if not pass_rows:
        raise RuntimeError("No valid rows found in stage1_pass.csv")

    gt_root = args.gt_root.resolve()
    if not gt_root.exists():
        raise FileNotFoundError(f"gt_root not found: {gt_root}")

    offline_script = args.offline_pairing_script.resolve()
    if not offline_script.exists():
        raise FileNotFoundError(f"offline pairing script not found: {offline_script}")

    by_chip: Dict[str, List[Dict[str, Any]]] = {}
    for r in pass_rows:
        by_chip.setdefault(str(r["chip_id"]), []).append(r)

    all_pairs: List[Dict[str, Any]] = []
    pairing_fail_rows: List[Dict[str, Any]] = []
    pairing_summary_rows: List[Dict[str, Any]] = []

    temp_root = output_root / "_pairing_temp"
    if temp_root.exists() and not args.keep_temp:
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True, exist_ok=True)

    for chip_id in sorted(by_chip.keys()):
        chip_rows = sorted(by_chip[chip_id], key=lambda r: str(r["sample_id"]))
        gt_dir = _find_gt_run_dir(gt_root=gt_root, chip_id=chip_id)
        if gt_dir is None:
            for r in chip_rows:
                pairing_fail_rows.append(
                    {
                        "chip_id": chip_id,
                        "sample_id": str(r["sample_id"]),
                        "reason": "gt_not_found",
                        "margin": float("nan"),
                        "chosen_orientation": None,
                        "score_best": float("nan"),
                        "score_second": float("nan"),
                    }
                )
            pairing_summary_rows.append(
                {
                    "chip_id": chip_id,
                    "n_pass_samples": int(len(chip_rows)),
                    "n_pair_samples": 0,
                    "n_pair_success": 0,
                    "paired_success_rate": float("nan"),
                    "margin_p50": float("nan"),
                    "margin_p90": float("nan"),
                    "fail_reason": "gt_not_found",
                }
            )
            continue

        chip_temp = temp_root / chip_id
        pred_root = chip_temp / "pred"
        gt_stage_root = chip_temp / "gt"
        pair_out = output_root / "pairing" / chip_id
        pred_root.mkdir(parents=True, exist_ok=True)
        gt_stage_root.mkdir(parents=True, exist_ok=True)
        pair_out.mkdir(parents=True, exist_ok=True)

        sample_to_dir: Dict[str, Path] = {}
        for r in chip_rows:
            sample_id = str(r["sample_id"])
            run_dir = Path(str(r["sample_dir"])).resolve()
            if not (run_dir / "chamber_slices.npz").exists():
                continue
            sample_to_dir[sample_id] = run_dir
            _safe_link_or_copy(run_dir, pred_root / sample_id)

        if not sample_to_dir:
            pairing_summary_rows.append(
                {
                    "chip_id": chip_id,
                    "n_pass_samples": int(len(chip_rows)),
                    "n_pair_samples": 0,
                    "n_pair_success": 0,
                    "paired_success_rate": float("nan"),
                    "margin_p50": float("nan"),
                    "margin_p90": float("nan"),
                    "fail_reason": "no_valid_pred_npz",
                }
            )
            continue

        gt_alias = gt_stage_root / "gt"
        _safe_link_or_copy(gt_dir.resolve(), gt_alias)

        cmd = [
            str(args.python_bin),
            str(offline_script),
            "--pred-root",
            str(pred_root),
            "--gt-root",
            str(gt_stage_root),
            "--output-dir",
            str(pair_out),
            "--single-gt",
            "--margin-thr",
            str(float(args.pairing_margin_thr)),
            "--reference-arm-weight",
            str(float(args.pairing_reference_arm_weight)),
            "--key-cases-limit",
            str(int(args.key_cases_limit)),
        ]
        subprocess.run(cmd, check=True)

        paired_rows = _read_csv_rows(pair_out / "paired_index.csv")
        paired_fail = _read_csv_rows(pair_out / "pairing_failures.csv")
        pair_summary = _read_json(pair_out / "pairing_summary.json")

        gt_png_paths, gt_ids = _ensure_slice_pngs(gt_dir)

        n_pair_success = 0
        margins_success: List[float] = []
        for pr in paired_rows:
            sample_id = str(pr.get("sample_id", ""))
            if sample_id not in sample_to_dir:
                continue
            run_dir = sample_to_dir[sample_id]
            pred_png_paths, pred_ids = _ensure_slice_pngs(run_dir)

            chosen_orientation = int(_safe_float(pr.get("chosen_orientation"), default=-1))
            score_best = _safe_float(pr.get("score_best"))
            score_second = _safe_float(pr.get("score_second"))
            margin = _safe_float(pr.get("margin"))
            paired_success = int(_safe_float(pr.get("paired_success"), default=0)) == 1
            mapping = _parse_mapping(str(pr.get("mapping_pred_to_gt", "[]")))

            if not paired_success:
                pairing_fail_rows.append(
                    {
                        "chip_id": chip_id,
                        "sample_id": sample_id,
                        "reason": "low_margin",
                        "margin": margin,
                        "chosen_orientation": chosen_orientation,
                        "score_best": score_best,
                        "score_second": score_second,
                    }
                )
                continue

            if len(mapping) < 12:
                pairing_fail_rows.append(
                    {
                        "chip_id": chip_id,
                        "sample_id": sample_id,
                        "reason": "invalid_mapping_len",
                        "margin": margin,
                        "chosen_orientation": chosen_orientation,
                        "score_best": score_best,
                        "score_second": score_second,
                    }
                )
                continue

            n_pair_success += 1
            if np.isfinite(margin):
                margins_success.append(float(margin))

            for pred_idx in range(12):
                gt_idx = int(mapping[pred_idx])
                if not (0 <= gt_idx < 12):
                    continue
                in_path = pred_png_paths[pred_idx] if pred_idx < len(pred_png_paths) else None
                tgt_path = gt_png_paths[gt_idx] if gt_idx < len(gt_png_paths) else None
                if in_path is None or tgt_path is None:
                    continue

                pred_cid = str(pred_ids[pred_idx]) if pred_idx < len(pred_ids) else str(pred_idx)
                gt_cid = str(gt_ids[gt_idx]) if gt_idx < len(gt_ids) else str(gt_idx)

                all_pairs.append(
                    {
                        "chip_id": chip_id,
                        "sample_id": sample_id,
                        "orientation": int(chosen_orientation),
                        "margin": float(margin),
                        "pred_index": int(pred_idx),
                        "gt_index": int(gt_idx),
                        "pred_chamber_id": pred_cid,
                        "gt_chamber_id": gt_cid,
                        "chamber_id": gt_cid,
                        "input_slice_path": str(in_path.resolve()),
                        "target_slice_path": str(tgt_path.resolve()),
                    }
                )

        for fr in paired_fail:
            pairing_fail_rows.append(
                {
                    "chip_id": chip_id,
                    "sample_id": str(fr.get("sample_id", "")),
                    "reason": str(fr.get("reason", "pairing_failure")),
                    "margin": float("nan"),
                    "chosen_orientation": None,
                    "score_best": float("nan"),
                    "score_second": float("nan"),
                }
            )

        pairing_summary_rows.append(
            {
                "chip_id": chip_id,
                "n_pass_samples": int(len(chip_rows)),
                "n_pair_samples": int(pair_summary.get("n_total", len(paired_rows))),
                "n_pair_success": int(pair_summary.get("n_success", n_pair_success)),
                "paired_success_rate": _safe_float(pair_summary.get("paired_success_rate")),
                "margin_p50": _safe_float(pair_summary.get("margin_p50")),
                "margin_p90": _safe_float(pair_summary.get("margin_p90")),
                "margin_thr": float(args.pairing_margin_thr),
                "gt_dir": str(gt_dir),
                "pair_out": str(pair_out),
            }
        )

    train_rows, val_rows = _split_train_val(
        pairs=all_pairs,
        val_ratio=float(args.val_ratio),
        seed=int(args.seed),
    )

    _write_csv(output_root / "stage2_all_index.csv", all_pairs)
    _write_csv(output_root / "stage2_train_index.csv", train_rows)
    _write_csv(output_root / "stage2_val_index.csv", val_rows)
    _write_csv(output_root / "pairing_fail.csv", pairing_fail_rows)
    _write_csv(output_root / "pairing_summary.csv", pairing_summary_rows)

    summary = {
        "n_pass_samples": int(len(pass_rows)),
        "n_pair_rows": int(len(all_pairs)),
        "n_train_rows": int(len(train_rows)),
        "n_val_rows": int(len(val_rows)),
        "n_pair_fail": int(len(pairing_fail_rows)),
        "pairing_margin_thr": float(args.pairing_margin_thr),
        "val_ratio": float(args.val_ratio),
        "stage1_pass_csv": str(args.stage1_pass_csv.resolve()),
        "gt_root": str(gt_root),
        "output_root": str(output_root),
    }
    _write_json(output_root / "build_summary.json", summary)

    if not args.keep_temp and temp_root.exists():
        shutil.rmtree(temp_root)

    print(
        f"[INFO] pass_samples={summary['n_pass_samples']} pair_rows={summary['n_pair_rows']} "
        f"train={summary['n_train_rows']} val={summary['n_val_rows']}"
    )
    print(f"[INFO] stage2_train_index.csv: {output_root / 'stage2_train_index.csv'}")
    print(f"[INFO] stage2_val_index.csv: {output_root / 'stage2_val_index.csv'}")
    print(f"[INFO] pairing_fail.csv: {output_root / 'pairing_fail.csv'}")


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
