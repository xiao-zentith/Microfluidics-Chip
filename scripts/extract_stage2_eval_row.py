#!/usr/bin/env python3
"""
Extract one normalized summary row from Stage2 eval outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np


def _safe_get(d: Dict[str, Any], *keys: str, default: float = float("nan")) -> float:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    try:
        return float(cur)
    except Exception:
        return default


def _p50_valid(per_sample_csv: Path) -> float:
    if not per_sample_csv.exists():
        return float("nan")
    with per_sample_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "RG_abs_err_valid" not in reader.fieldnames:
            return float("nan")
        vals = []
        for r in reader:
            try:
                vals.append(float(r.get("RG_abs_err_valid", "nan")))
            except Exception:
                vals.append(float("nan"))
    x = np.asarray(vals, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.percentile(x, 50))


def main() -> int:
    p = argparse.ArgumentParser(description="Extract normalized row from Stage2 eval summary/per-sample outputs")
    p.add_argument("--summary-json", type=Path, required=True)
    p.add_argument("--per-sample-csv", type=Path, required=True)
    p.add_argument("--model-family", type=str, required=True)
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--lambda-delta", type=float, default=float("nan"))
    p.add_argument("--source-eval-path", type=str, default="")
    p.add_argument("--output-csv", type=Path, required=True)
    args = p.parse_args()

    s = json.loads(args.summary_json.read_text(encoding="utf-8"))
    rg_p50 = _p50_valid(args.per_sample_csv)
    row = {
        "model_family": str(args.model_family),
        "run_tag": str(args.run_tag),
        "lambda_delta": float(args.lambda_delta),
        "roi_psnr_after": _safe_get(s, "metrics", "psnr_roi_after", "mean"),
        "RG_abs_err_p95_valid": _safe_get(s, "rg_focus_metrics", "RG_abs_err_p95_valid"),
        "RG_abs_err_p50_valid": rg_p50,
        "frac_psnr_delta_lt_0": _safe_get(s, "do_no_harm", "frac_psnr_delta_lt_0"),
        "frac_psnr_delta_lt_5": _safe_get(s, "do_no_harm", "frac_psnr_delta_lt_5"),
        "psnr_delta_min": _safe_get(s, "do_no_harm", "psnr_delta_min"),
        "psnr_delta_p5": _safe_get(s, "do_no_harm", "psnr_delta_p5"),
        "psnr_delta_median": _safe_get(s, "do_no_harm", "psnr_delta_median"),
        "frac_psnr_delta_gt_0": _safe_get(s, "do_no_harm", "frac_psnr_delta_gt_0"),
        "delta_abs_mean_roi": _safe_get(s, "do_no_harm", "delta_abs_mean_roi", "mean"),
        "source_eval_path": str(args.source_eval_path or args.summary_json.resolve()),
    }
    out = args.output_csv.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    print(f"[INFO] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
