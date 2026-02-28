#!/usr/bin/env python3
"""
Build chip008 main comparison table after channel mapping fix.

This script compares:
- old RG metrics from a previous summary table
- new RG metrics from eval_channel_fixed outputs
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _safe_float(v: Any, default: float = float("nan")) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_old_table(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            tag = str(row.get("run_tag", "")).strip()
            if tag:
                out[tag] = dict(row)
    return out


def _compute_rg_stats(per_sample_path: Path) -> Dict[str, float]:
    vals_abs: List[float] = []
    vals_rel: List[float] = []
    if not per_sample_path.exists():
        return {
            "RG_abs_err_p50_valid": float("nan"),
            "RG_abs_err_p95_valid": float("nan"),
            "AE_p95": float("nan"),
            "RE_p95": float("nan"),
            "PassRate@5%": float("nan"),
            "PassRate@10%": float("nan"),
        }
    with per_sample_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            a = _safe_float(row.get("RG_abs_err_valid", float("nan")))
            b = _safe_float(row.get("RG_rel_err_valid", float("nan")))
            if np.isfinite(a):
                vals_abs.append(a)
            if np.isfinite(b):
                vals_rel.append(b)
    abs_arr = np.asarray(vals_abs, dtype=np.float64)
    rel_arr = np.asarray(vals_rel, dtype=np.float64)
    out = {
        "RG_abs_err_p50_valid": float(np.percentile(abs_arr, 50)) if abs_arr.size > 0 else float("nan"),
        "RG_abs_err_p95_valid": float(np.percentile(abs_arr, 95)) if abs_arr.size > 0 else float("nan"),
        "AE_p95": float(np.percentile(abs_arr, 95)) if abs_arr.size > 0 else float("nan"),
        "RE_p95": float(np.percentile(rel_arr, 95)) if rel_arr.size > 0 else float("nan"),
        "PassRate@5%": float(np.mean(rel_arr <= 0.05)) if rel_arr.size > 0 else float("nan"),
        "PassRate@10%": float(np.mean(rel_arr <= 0.10)) if rel_arr.size > 0 else float("nan"),
    }
    return out


def _infer_model_family(summary: Dict[str, Any], run_tag: str) -> str:
    mf = str(summary.get("model_family", "")).strip().lower()
    if mf:
        return mf
    tag = run_tag.lower()
    if "no_correction" in tag:
        return "no_correction"
    if "ccm_smallres" in tag:
        return "ccm_smallres_v1"
    if "ccm" in tag:
        return "ccm_affine_v1"
    if "residual" in tag:
        return "residual"
    return "unknown"


def _get_summary_paths(run_dir: Path) -> Dict[str, Path]:
    eval_fixed = run_dir / "eval_channel_fixed_r2g1"
    if eval_fixed.exists():
        return {
            "summary": eval_fixed / "roi_metrics_summary.json",
            "per_sample": eval_fixed / "roi_metrics_per_sample.csv",
        }
    # no_correction baseline may write directly under run directory
    return {
        "summary": run_dir / "roi_metrics_summary.json",
        "per_sample": run_dir / "roi_metrics_per_sample.csv",
    }


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def _write_md(path: Path, rows: List[Dict[str, Any]], cols: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for row in rows:
        vals = []
        for c in cols:
            v = row.get(c, "")
            if isinstance(v, float):
                if np.isnan(v):
                    vals.append("nan")
                else:
                    vals.append(f"{v:.6g}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build chip008 channel-fixed main comparison table.")
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="Run directories.")
    parser.add_argument("--old-table", type=Path, required=True, help="Old comparison table csv.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    args = parser.parse_args()

    old_rows = _read_old_table(args.old_table)
    out_rows: List[Dict[str, Any]] = []

    for run_dir in args.runs:
        run_dir = run_dir.resolve()
        run_tag = run_dir.name
        p = _get_summary_paths(run_dir)
        if not p["summary"].exists():
            raise FileNotFoundError(f"Missing summary for run {run_dir}: {p['summary']}")
        summary = _read_json(p["summary"])
        per_stats = _compute_rg_stats(p["per_sample"])

        old = old_rows.get(run_tag, {})
        old_p95 = _safe_float(old.get("RG_abs_err_p95_valid", float("nan")))
        old_p50 = _safe_float(old.get("RG_abs_err_p50_valid", float("nan")))

        new_p95 = _safe_float(summary.get("rg_focus_metrics", {}).get("RG_abs_err_p95_valid", per_stats["RG_abs_err_p95_valid"]))
        new_p50 = _safe_float(summary.get("rg_focus_metrics", {}).get("RG_abs_err_p50_valid", per_stats["RG_abs_err_p50_valid"]))

        row = {
            "model_family": _infer_model_family(summary, run_tag),
            "run_tag": run_tag,
            "channel_mapping": str(summary.get("channel_mapping", {}).get("mapping_desc", "R=ch0,G=ch1")),
            "RG_abs_err_p95_valid_new": new_p95,
            "RG_abs_err_p50_valid_new": new_p50,
            "RG_abs_err_p95_valid_old": old_p95,
            "RG_abs_err_p50_valid_old": old_p50,
            "RG_p95_delta_new_minus_old": (new_p95 - old_p95) if np.isfinite(new_p95) and np.isfinite(old_p95) else float("nan"),
            "RG_p50_delta_new_minus_old": (new_p50 - old_p50) if np.isfinite(new_p50) and np.isfinite(old_p50) else float("nan"),
            "RG_p95_ratio_new_over_old": (new_p95 / old_p95) if np.isfinite(new_p95) and np.isfinite(old_p95) and abs(old_p95) > 1e-12 else float("nan"),
            "frac_psnr_delta_lt_0": _safe_float(summary.get("do_no_harm", {}).get("frac_psnr_delta_lt_0", float("nan"))),
            "frac_psnr_delta_lt_5": _safe_float(summary.get("do_no_harm", {}).get("frac_psnr_delta_lt_5", float("nan"))),
            "psnr_delta_p5": _safe_float(summary.get("do_no_harm", {}).get("psnr_delta_p5", float("nan"))),
            "psnr_delta_min": _safe_float(summary.get("do_no_harm", {}).get("psnr_delta_min", float("nan"))),
            "psnr_delta_median": _safe_float(summary.get("do_no_harm", {}).get("psnr_delta_median", float("nan"))),
            "roi_psnr_after": _safe_float(summary.get("metrics", {}).get("psnr_roi_after", {}).get("mean", float("nan"))),
            "AE_p95": per_stats["AE_p95"],
            "RE_p95": per_stats["RE_p95"],
            "PassRate@5%": per_stats["PassRate@5%"],
            "PassRate@10%": per_stats["PassRate@10%"],
            "health_status": str(old.get("health_status", "")),
            "pool_executed_mode": str(old.get("pool_executed_mode", old.get("label_shuffle_pool_executed_mode", ""))),
            "pool_executed_strategy": str(old.get("pool_executed_strategy", old.get("label_pool_sample_strategy", ""))),
            "source_eval_path_new": str(p["summary"]),
        }
        out_rows.append(row)

    out_rows.sort(key=lambda r: str(r["run_tag"]))
    cols = [
        "model_family",
        "run_tag",
        "channel_mapping",
        "RG_abs_err_p95_valid_new",
        "RG_abs_err_p50_valid_new",
        "RG_abs_err_p95_valid_old",
        "RG_abs_err_p50_valid_old",
        "RG_p95_delta_new_minus_old",
        "RG_p50_delta_new_minus_old",
        "RG_p95_ratio_new_over_old",
        "frac_psnr_delta_lt_0",
        "frac_psnr_delta_lt_5",
        "psnr_delta_p5",
        "psnr_delta_min",
        "psnr_delta_median",
        "roi_psnr_after",
        "AE_p95",
        "RE_p95",
        "PassRate@5%",
        "PassRate@10%",
        "health_status",
        "pool_executed_mode",
        "pool_executed_strategy",
        "source_eval_path_new",
    ]

    out_csv = args.out_dir / "stage2_chip008_main_table_channel_fixed.csv"
    out_md = args.out_dir / "stage2_chip008_main_table_channel_fixed.md"
    _write_csv(out_csv, out_rows, cols)
    _write_md(out_md, out_rows, cols)
    print(f"[INFO] wrote {out_csv}")
    print(f"[INFO] wrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
