#!/usr/bin/env python3
"""
Merge A/B/C (+existing CCM/Residual) outputs into a unified decision table.
Pure stdlib CSV implementation (no pandas dependency).
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List


def _infer_model_family(run_tag: str, mode: str = "") -> str:
    t = str(run_tag).lower()
    m = str(mode).lower()
    if "no_correction" in t:
        return "no_correction"
    if "ccm" in t:
        return "ccm_affine_v1"
    if "residual" in t or m == "residual":
        return "residual"
    if "direct" in t or m == "direct":
        return "direct"
    return "unknown"


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def _normalize_metric_rows(path: Path) -> List[Dict[str, object]]:
    rows = _read_csv(path)
    out: List[Dict[str, object]] = []
    for r in rows:
        run_tag = r.get("run_tag") or r.get("run") or path.stem
        mode = r.get("mode", "")
        model_family = r.get("model_family") or _infer_model_family(str(run_tag), str(mode))
        rec: Dict[str, object] = {
            "run_tag": str(run_tag),
            "model_family": str(model_family),
            "source_table": str(path),
        }
        mappings = {
            "roi_psnr_after": ["roi_psnr_after"],
            "RG_abs_err_p95_valid": ["RG_abs_err_p95_valid", "rg_abs_err_p95_valid"],
            "RG_abs_err_p50_valid": ["RG_abs_err_p50_valid"],
            "frac_psnr_delta_lt_0": ["frac_psnr_delta_lt_0", "frac_lt0"],
            "frac_psnr_delta_lt_5": ["frac_psnr_delta_lt_5"],
            "psnr_delta_p5": ["psnr_delta_p5"],
            "psnr_delta_min": ["psnr_delta_min"],
            "psnr_delta_median": ["psnr_delta_median"],
            "frac_psnr_delta_gt_0": ["frac_psnr_delta_gt_0", "frac_gt0"],
            "delta_abs_mean_roi": ["delta_abs_mean_roi"],
            "source_eval_path": ["source_eval_path", "source_path"],
            "lambda_delta": ["lambda_delta"],
            "best_epoch": ["best_epoch"],
        }
        for dst, srcs in mappings.items():
            val = None
            for s in srcs:
                if s in r and r[s] not in ("", None):
                    val = r[s]
                    break
            if val is not None:
                rec[dst] = val
        out.append(rec)
    return out


def _merge_rg2conc(records: List[Dict[str, object]], rg2conc_path: Path) -> List[Dict[str, object]]:
    rg_rows = _read_csv(rg2conc_path)
    idx: Dict[tuple, Dict[str, str]] = {}
    for r in rg_rows:
        key = (str(r.get("run_tag", "")), str(r.get("model_family", "")))
        idx[key] = r
    for rec in records:
        key = (str(rec.get("run_tag", "")), str(rec.get("model_family", "")))
        rr = idx.get(key)
        if rr is None:
            continue
        for k in ["AE_p50", "AE_p95", "RE_p50", "RE_p95", "PassRate@5%", "PassRate@10%"]:
            if k in rr and rr[k] not in ("", None):
                rec[k] = rr[k]
    return records


def _write_csv(path: Path, rows: List[Dict[str, object]], ordered_cols: List[str]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = [c for c in ordered_cols if any(c in r for r in rows)]
    for r in rows:
        for k in r.keys():
            if k not in cols:
                cols.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _write_md(path: Path, rows: List[Dict[str, object]], ordered_cols: List[str]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = [c for c in ordered_cols if any(c in r for r in rows)]
    for r in rows:
        for k in r.keys():
            if k not in cols:
                cols.append(k)
    lines: List[str] = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c, "")
            try:
                fv = float(v)
                if math.isnan(fv):
                    vals.append("nan")
                else:
                    vals.append(f"{fv:.6g}")
            except Exception:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description="Build unified chip008 phase decision table.")
    p.add_argument("--metric-csv", type=Path, action="append", required=True, help="Input metric summary CSV (repeatable)")
    p.add_argument("--rg2conc-summary", type=Path, default=None, help="Optional rg2conc_v0_summary.csv")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, object]] = []
    for c in args.metric_csv:
        cp = c.resolve()
        if not cp.exists():
            raise FileNotFoundError(f"Missing metric csv: {cp}")
        records.extend(_normalize_metric_rows(cp))

    if args.rg2conc_summary is not None and args.rg2conc_summary.exists():
        records = _merge_rg2conc(records, args.rg2conc_summary.resolve())

    ordered_cols = [
        "model_family",
        "run_tag",
        "roi_psnr_after",
        "RG_abs_err_p95_valid",
        "RG_abs_err_p50_valid",
        "frac_psnr_delta_lt_0",
        "frac_psnr_delta_lt_5",
        "psnr_delta_p5",
        "psnr_delta_min",
        "psnr_delta_median",
        "frac_psnr_delta_gt_0",
        "delta_abs_mean_roi",
        "AE_p95",
        "RE_p95",
        "source_eval_path",
        "source_table",
    ]
    csv_out = out_dir / "stage2_chip008_phase_decision_table.csv"
    md_out = out_dir / "stage2_chip008_phase_decision_table.md"
    _write_csv(csv_out, records, ordered_cols)
    _write_md(md_out, records, ordered_cols)
    print(f"[INFO] wrote {csv_out}")
    print(f"[INFO] wrote {md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

