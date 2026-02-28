#!/usr/bin/env python3
"""
R/G -> concentration error propagation (v0, auxiliary diagnostic).

This script is intentionally simple and lightweight:
  C = k * (R/G) + b
  AE = |C_pred - C_gt|
  RE = |C_pred - C_gt| / max(|C_gt|, eps)

It is an engineering aid for scale intuition, not a final acceptance criterion.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np


def _infer_run_tag(path: Path) -> str:
    p = path.resolve()
    if p.name == "roi_metrics_per_sample.csv" and p.parent.name == "eval":
        return p.parent.parent.name
    if p.name == "roi_metrics_per_sample.csv":
        return p.parent.name
    return p.stem


def _infer_model_family(run_tag: str, source_path: Path) -> str:
    t = run_tag.lower()
    s = str(source_path).lower()
    if "no_correction" in t or "no_correction" in s:
        return "no_correction"
    if "ccm" in t or "ccm_affine" in t or "ccm_affine" in s:
        return "ccm_affine_v1"
    if "residual" in t or "mode_residual" in t:
        return "residual"
    if "direct" in t or "mode_direct" in t:
        return "direct"
    return "unknown"


def _quantile(arr: np.ndarray, q: float) -> float:
    x = np.asarray(arr, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.percentile(x, q))


def _mean(arr: np.ndarray) -> float:
    x = np.asarray(arr, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.mean(x))


def _load_table(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        names = reader.fieldnames or []
    if "rg_ratio_pred" not in names or "rg_ratio_gt" not in names:
        raise RuntimeError(f"{csv_path}: required columns missing. Need rg_ratio_pred and rg_ratio_gt.")
    return rows


def _to_float(v: object) -> float:
    try:
        return float(v)
    except Exception:
        return float("nan")


def main() -> int:
    p = argparse.ArgumentParser(description="Stage2 R/G->concentration error propagation v0.")
    p.add_argument("--inputs", type=Path, nargs="+", required=True, help="Input roi_metrics_per_sample.csv files")
    p.add_argument("--labels", type=str, nargs="*", default=None, help="Optional run tags, same length as --inputs")
    p.add_argument("--k", type=float, default=1.0, help="Linear calibration slope in C=k*(R/G)+b")
    p.add_argument("--b", type=float, default=0.0, help="Linear calibration intercept in C=k*(R/G)+b")
    p.add_argument("--eps", type=float, default=1e-8, help="Denominator stabilization for RE")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory")
    args = p.parse_args()

    inputs: List[Path] = [x.resolve() for x in args.inputs]
    if args.labels is not None and len(args.labels) > 0 and len(args.labels) != len(inputs):
        raise RuntimeError("--labels length must match --inputs length.")

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    k = float(args.k)
    b = float(args.b)
    eps = float(max(args.eps, 1e-16))

    all_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    for i, csv_path in enumerate(inputs):
        if not csv_path.exists():
            raise FileNotFoundError(f"Input not found: {csv_path}")
        run_tag = (args.labels[i] if args.labels and i < len(args.labels) else _infer_run_tag(csv_path))
        rows = _load_table(csv_path)
        rg_pred = np.asarray([_to_float(r.get("rg_ratio_pred", "nan")) for r in rows], dtype=np.float64)
        rg_gt = np.asarray([_to_float(r.get("rg_ratio_gt", "nan")) for r in rows], dtype=np.float64)
        c_pred = k * rg_pred + b
        c_gt = k * rg_gt + b
        ae = np.abs(c_pred - c_gt)
        re = ae / np.maximum(np.abs(c_gt), eps)

        model_family = _infer_model_family(str(run_tag), csv_path)

        has_global = len(rows) > 0 and "global_index" in rows[0]
        has_local = len(rows) > 0 and "index" in rows[0]
        for j in range(len(rows)):
            if has_global:
                sample_idx = int(_to_float(rows[j].get("global_index", j)))
            elif has_local:
                sample_idx = int(_to_float(rows[j].get("index", j)))
            else:
                sample_idx = int(j)
            all_rows.append(
                {
                    "model_family": model_family,
                    "run_tag": str(run_tag),
                    "source_path": str(csv_path),
                    "sample_index": sample_idx,
                    "rg_ratio_pred": _to_float(rg_pred[j]),
                    "rg_ratio_gt": _to_float(rg_gt[j]),
                    "C_pred": _to_float(c_pred[j]),
                    "C_gt": _to_float(c_gt[j]),
                    "AE": _to_float(ae[j]),
                    "RE": _to_float(re[j]),
                }
            )

        valid_ae = ae[np.isfinite(ae)]
        valid_re = re[np.isfinite(re)]
        n = int(len(rows))
        summary_rows.append(
            {
                "model_family": model_family,
                "run_tag": str(run_tag),
                "source_path": str(csv_path),
                "n_samples": n,
                "k": k,
                "b": b,
                "eps": eps,
                "AE_mean": _mean(valid_ae),
                "AE_p50": _quantile(valid_ae, 50),
                "AE_p95": _quantile(valid_ae, 95),
                "RE_mean": _mean(valid_re),
                "RE_p50": _quantile(valid_re, 50),
                "RE_p95": _quantile(valid_re, 95),
                "PassRate@5%": float(np.mean(valid_re <= 0.05)) if valid_re.size > 0 else float("nan"),
                "PassRate@10%": float(np.mean(valid_re <= 0.10)) if valid_re.size > 0 else float("nan"),
            }
        )

    per_sample_path = out_dir / "rg2conc_v0_per_sample.csv"
    summary_path = out_dir / "rg2conc_v0_summary.csv"
    meta_path = out_dir / "rg2conc_v0_meta.json"
    note_path = out_dir / "README_v0.txt"

    if all_rows:
        with per_sample_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
    else:
        per_sample_path.write_text("", encoding="utf-8")

    if summary_rows:
        with summary_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    else:
        summary_path.write_text("", encoding="utf-8")
    meta = {
        "version": "v0",
        "equation": "C = k*(R/G) + b",
        "k": k,
        "b": b,
        "eps": eps,
        "n_inputs": len(inputs),
        "inputs": [str(x) for x in inputs],
        "note": "Auxiliary diagnostic only; do not treat as final engineering acceptance criterion.",
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    note_path.write_text(
        "v0 auxiliary diagnostic only. Use for scale intuition and threshold discussion, not final acceptance.\n",
        encoding="utf-8",
    )

    print(f"[INFO] wrote per-sample: {per_sample_path}")
    print(f"[INFO] wrote summary:    {summary_path}")
    print(f"[INFO] wrote meta:       {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
