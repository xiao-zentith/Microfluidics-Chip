#!/usr/bin/env python3
"""
Summarize Stage2 ablation runs into one CSV table.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        x = float(v)
        if not np.isfinite(x):
            return None
        return x
    except Exception:
        return None


def _find_roi_metrics_summary(run_dir: Path) -> Optional[Path]:
    direct = [
        run_dir / "roi_metrics_summary.json",
        run_dir / "eval" / "roi_metrics_summary.json",
    ]
    for p in direct:
        if p.exists():
            return p

    candidates = sorted(run_dir.glob("**/roi_metrics_summary.json"))
    if candidates:
        return candidates[0]
    return None


def _extract_best_epoch(history: Dict[str, Any]) -> int:
    vals = history.get("val_psnr_roi")
    if isinstance(vals, list) and len(vals) > 0:
        arr = np.asarray(vals, dtype=np.float64)
        if np.any(np.isfinite(arr)):
            return int(np.nanargmax(arr)) + 1
    return 1


def _at_epoch(history: Dict[str, Any], key: str, epoch_1based: int) -> Optional[float]:
    vals = history.get(key)
    if not isinstance(vals, list):
        return None
    idx = int(epoch_1based) - 1
    if idx < 0 or idx >= len(vals):
        return None
    return _safe_float(vals[idx])


def _iter_run_dirs(runs_root: Path) -> List[Path]:
    out: List[Path] = []
    for cfg in sorted(runs_root.glob("**/run_config.json")):
        run_dir = cfg.parent
        if (run_dir / "metrics_history.json").exists():
            out.append(run_dir)
    return out


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize Stage2 ablation runs.")
    parser.add_argument("--runs-root", type=Path, required=True, help="Root directory containing run subdirs")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path")
    args = parser.parse_args()

    runs_root = args.runs_root.resolve()
    run_dirs = _iter_run_dirs(runs_root)
    rows: List[Dict[str, Any]] = []

    for run_dir in run_dirs:
        cfg = _read_json(run_dir / "run_config.json")
        hist = _read_json(run_dir / "metrics_history.json")

        best_epoch = _extract_best_epoch(hist)
        best_val_psnr_roi = _at_epoch(hist, "val_psnr_roi", best_epoch)

        loss_cfg = cfg.get("loss", {})
        row: Dict[str, Any] = {
            "run_dir": str(run_dir),
            "loss_preset": loss_cfg.get("preset"),
            "lambda_cos": loss_cfg.get("lambda_cos_effective"),
            "lambda_ratio": loss_cfg.get("lambda_ratio_effective"),
            "lambda_logratio": loss_cfg.get("lambda_logratio_effective"),
            "ratio_eps": loss_cfg.get("ratio_eps"),
            "ratio_weight_mode": loss_cfg.get("ratio_weight_mode"),
            "ratio_gamma": loss_cfg.get("ratio_gamma"),
            "ratio_valid_min_g": loss_cfg.get("ratio_valid_min_g"),
            "best_epoch": int(best_epoch),
            "best_val_psnr_roi": best_val_psnr_roi,
            "best_val_loss_pseudoratio": _at_epoch(hist, "val_loss_pseudoratio", best_epoch),
            "best_val_loss_logratio": _at_epoch(hist, "val_loss_logratio", best_epoch),
            "best_val_ratio_valid_fraction": _at_epoch(hist, "val_ratio_valid_fraction", best_epoch),
            "best_val_logratio_valid_fraction": _at_epoch(hist, "val_logratio_valid_fraction", best_epoch),
        }

        roi_summary_path = _find_roi_metrics_summary(run_dir)
        if roi_summary_path is not None and roi_summary_path.exists():
            roi = _read_json(roi_summary_path)
            rg = roi.get("rg_ratio", {})
            row["roi_metrics_summary_path"] = str(roi_summary_path)
            row["rg_rel_err_p50"] = (((rg.get("rel_err") or {}).get("p50")) if isinstance(rg, dict) else None)
            row["rg_rel_err_p95"] = (((rg.get("rel_err") or {}).get("p95")) if isinstance(rg, dict) else None)
            row["rg_abs_err_p95"] = (((rg.get("abs_err") or {}).get("p95")) if isinstance(rg, dict) else None)
        else:
            row["roi_metrics_summary_path"] = None
            row["rg_rel_err_p50"] = None
            row["rg_rel_err_p95"] = None
            row["rg_abs_err_p95"] = None

        rows.append(row)

    _write_csv(args.output.resolve(), rows)
    print(f"[INFO] Found runs: {len(run_dirs)}")
    print(f"[INFO] Summary CSV: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
