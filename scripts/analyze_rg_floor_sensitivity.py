#!/usr/bin/env python3
"""
Analyze RG denominator floor sensitivity from roi_metrics_per_sample.csv files.

This is analysis-only. It does not modify model outputs.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _safe_float(v: Any, default: float = float("nan")) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _parse_floors(s: str) -> List[float]:
    vals = []
    for x in str(s).split(","):
        t = x.strip()
        if not t:
            continue
        vals.append(float(t))
    if not vals:
        raise ValueError("No floors parsed")
    if 0.0 not in vals:
        vals = [0.0] + vals
    vals = sorted(set(vals))
    return vals


def _infer_run_tag(path: Path) -> str:
    # .../<run>/eval*/roi_metrics_per_sample.csv -> run
    p = path.resolve()
    parts = list(p.parts)
    if len(parts) >= 3 and parts[-1] == "roi_metrics_per_sample.csv":
        if parts[-2].startswith("eval"):
            return parts[-3]
    return p.stem


def _infer_model_family(run_tag: str) -> str:
    t = run_tag.lower()
    if "no_correction" in t:
        return "no_correction"
    if "ccm_smallres" in t:
        return "ccm_smallres_v1"
    if "ccm" in t:
        return "ccm_affine_v1"
    if "residual" in t:
        return "residual"
    if "direct" in t:
        return "direct"
    return "unknown"


def _read_rows(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            out.append(dict(row))
    return out


def _valid_stats(x: np.ndarray) -> Dict[str, float]:
    z = np.asarray(x, dtype=np.float64)
    z = z[np.isfinite(z)]
    if z.size == 0:
        return {"mean": float("nan"), "p50": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(z)),
        "p50": float(np.percentile(z, 50)),
        "p95": float(np.percentile(z, 95)),
        "max": float(np.max(z)),
    }


def _compute_floor_metrics(
    rows: List[Dict[str, Any]],
    *,
    floor: float,
    eps: float,
    rg_min_g: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(rows)
    abs_err = np.full((n,), np.nan, dtype=np.float64)
    rel_err = np.full((n,), np.nan, dtype=np.float64)
    g_pred = np.full((n,), np.nan, dtype=np.float64)
    valid_mask = np.zeros((n,), dtype=bool)
    for i, row in enumerate(rows):
        rp = _safe_float(row.get("r_mean_pred", float("nan")))
        gp = _safe_float(row.get("g_mean_pred", float("nan")))
        rg = _safe_float(row.get("r_mean_gt", float("nan")))
        gg = _safe_float(row.get("g_mean_gt", float("nan")))
        g_pred[i] = gp
        if not (np.isfinite(rp) and np.isfinite(gp) and np.isfinite(rg) and np.isfinite(gg)):
            continue
        rg_pred = rp / (max(gp, floor) + eps)
        rg_gt = rg / (max(gg, floor) + eps)
        ae = abs(rg_pred - rg_gt)
        abs_err[i] = ae
        if gg >= rg_min_g:
            valid_mask[i] = True
            rel_err[i] = ae / (abs(rg_gt) + eps)
    return abs_err, rel_err, g_pred, valid_mask


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze RG denominator floor sensitivity.")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True, help="roi_metrics_per_sample.csv files")
    parser.add_argument("--labels", nargs="*", default=None, help="Optional labels aligned with inputs")
    parser.add_argument("--floors", type=str, default="0.0,0.01,0.02", help="Comma-separated floors")
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--rg-min-g", type=float, default=0.02)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.labels is not None and len(args.labels) not in (0, len(args.inputs)):
        raise RuntimeError("--labels length must match --inputs")

    floors = _parse_floors(args.floors)
    topk = int(max(1, args.topk))

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, Any]] = []
    per_rows: List[Dict[str, Any]] = []
    tail_rows: List[Dict[str, Any]] = []

    for i_input, in_csv in enumerate(args.inputs):
        rows = _read_rows(in_csv.resolve())
        run_tag = (args.labels[i_input] if args.labels and len(args.labels) == len(args.inputs) else _infer_run_tag(in_csv))
        model_family = _infer_model_family(str(run_tag))
        if len(rows) == 0:
            continue

        floor_metrics: Dict[float, Dict[str, Any]] = {}
        for floor in floors:
            abs_err, rel_err, g_pred, valid_mask = _compute_floor_metrics(
                rows,
                floor=float(floor),
                eps=float(args.eps),
                rg_min_g=float(args.rg_min_g),
            )
            floor_metrics[floor] = {
                "abs_err": abs_err,
                "rel_err": rel_err,
                "g_pred": g_pred,
                "valid_mask": valid_mask,
            }

        base = floor_metrics[0.0]
        valid_base = base["valid_mask"]
        abs_base_valid = base["abs_err"][valid_base]
        base_idx_valid = np.where(valid_base)[0]
        topk_idx: np.ndarray
        if abs_base_valid.size > 0:
            order = np.argsort(-abs_base_valid)
            topk_sel = order[: min(topk, order.size)]
            topk_idx = base_idx_valid[topk_sel]
        else:
            topk_idx = np.asarray([], dtype=np.int64)

        for floor in floors:
            m = floor_metrics[floor]
            abs_err = m["abs_err"]
            rel_err = m["rel_err"]
            valid = m["valid_mask"]
            g_pred = m["g_pred"]

            abs_valid = abs_err[valid]
            rel_valid = rel_err[valid]
            s_abs = _valid_stats(abs_valid)
            s_rel = _valid_stats(rel_valid)

            if topk_idx.size > 0:
                topk_abs_floor = abs_err[topk_idx]
                topk_abs_base = base["abs_err"][topk_idx]
                topk_delta = topk_abs_floor - topk_abs_base
                topk_mean = float(np.nanmean(topk_abs_floor))
                topk_delta_mean = float(np.nanmean(topk_delta))
                topk_g_pred = g_pred[topk_idx]
                overlap_lt_0p02 = int(np.sum(topk_g_pred < 0.02))
                overlap_lt_0p01 = int(np.sum(topk_g_pred < 0.01))
            else:
                topk_abs_floor = np.asarray([], dtype=np.float64)
                topk_abs_base = np.asarray([], dtype=np.float64)
                topk_mean = float("nan")
                topk_delta_mean = float("nan")
                overlap_lt_0p02 = 0
                overlap_lt_0p01 = 0

            p95_base = _valid_stats(base["abs_err"][base["valid_mask"]])["p95"]
            p50_base = _valid_stats(base["abs_err"][base["valid_mask"]])["p50"]

            summary_rows.append(
                {
                    "model_family": model_family,
                    "run_tag": run_tag,
                    "source_path": str(in_csv.resolve()),
                    "rg_min_g": float(args.rg_min_g),
                    "rg_denom_floor": float(floor),
                    "n_samples": int(len(rows)),
                    "n_valid": int(np.sum(valid)),
                    "RG_abs_err_p50_valid": s_abs["p50"],
                    "RG_abs_err_p95_valid": s_abs["p95"],
                    "RG_rel_err_p95_valid": s_rel["p95"],
                    "RG_abs_err_p50_delta_vs_floor0": (
                        s_abs["p50"] - p50_base if np.isfinite(s_abs["p50"]) and np.isfinite(p50_base) else float("nan")
                    ),
                    "RG_abs_err_p95_delta_vs_floor0": (
                        s_abs["p95"] - p95_base if np.isfinite(s_abs["p95"]) and np.isfinite(p95_base) else float("nan")
                    ),
                    "topk": int(topk),
                    "topk_abs_err_mean": topk_mean,
                    "topk_abs_err_delta_mean_vs_floor0": topk_delta_mean,
                    "topk_overlap_g_pred_lt_0p02": overlap_lt_0p02,
                    "topk_overlap_g_pred_lt_0p01": overlap_lt_0p01,
                    "g_pred_lt_0p02_count": int(np.sum(g_pred < 0.02)),
                    "g_pred_lt_0p01_count": int(np.sum(g_pred < 0.01)),
                }
            )

            for j, row in enumerate(rows):
                per_rows.append(
                    {
                        "model_family": model_family,
                        "run_tag": run_tag,
                        "source_path": str(in_csv.resolve()),
                        "index": int(j),
                        "rg_denom_floor": float(floor),
                        "rg_min_g": float(args.rg_min_g),
                        "g_mean_pred": _safe_float(row.get("g_mean_pred", float("nan"))),
                        "g_mean_gt": _safe_float(row.get("g_mean_gt", float("nan"))),
                        "RG_abs_err_valid_floor": abs_err[j] if valid[j] else float("nan"),
                        "RG_rel_err_valid_floor": rel_err[j] if valid[j] else float("nan"),
                        "valid": int(valid[j]),
                    }
                )

            for rank, idx in enumerate(topk_idx.tolist()):
                tail_rows.append(
                    {
                        "model_family": model_family,
                        "run_tag": run_tag,
                        "source_path": str(in_csv.resolve()),
                        "rg_denom_floor": float(floor),
                        "topk_rank": int(rank + 1),
                        "index": int(idx),
                        "abs_err_floor0": float(base["abs_err"][idx]),
                        "abs_err_floor": float(abs_err[idx]),
                        "abs_err_delta": float(abs_err[idx] - base["abs_err"][idx]),
                        "g_mean_pred": float(g_pred[idx]),
                        "g_pred_lt_0p02": int(float(g_pred[idx]) < 0.02),
                        "g_pred_lt_0p01": int(float(g_pred[idx]) < 0.01),
                    }
                )

    _write_csv(out_dir / "rg_floor_sensitivity_summary.csv", summary_rows)
    _write_csv(out_dir / "rg_floor_sensitivity_per_sample.csv", per_rows)
    _write_csv(out_dir / "rg_floor_tail_change.csv", tail_rows)
    print(f"[INFO] wrote {out_dir / 'rg_floor_sensitivity_summary.csv'}")
    print(f"[INFO] wrote {out_dir / 'rg_floor_sensitivity_per_sample.csv'}")
    print(f"[INFO] wrote {out_dir / 'rg_floor_tail_change.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
