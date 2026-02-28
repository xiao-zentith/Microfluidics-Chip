#!/usr/bin/env python3
"""
Build chip008 loss-alignment decision table from Stage2 run directories.

This script is intentionally strict about audit comparability:
- pool metrics must come from pool_farthest execution path
- audit row is aligned to best_epoch using nearest <= best first
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _safe_float(v: Any, default: float = float("nan")) -> float:
    try:
        x = float(v)
        return x
    except Exception:
        return float(default)


def _stats(a: np.ndarray) -> Dict[str, float]:
    x = np.asarray(a, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {k: float("nan") for k in ("mean", "p50", "p95", "max")}
    return {
        "mean": float(np.mean(x)),
        "p50": float(np.percentile(x, 50)),
        "p95": float(np.percentile(x, 95)),
        "max": float(np.max(x)),
    }


def _read_summary(summary_path: Path) -> Dict[str, Any]:
    return json.loads(summary_path.read_text(encoding="utf-8"))


def _read_per_sample(per_sample_path: Path) -> Dict[str, float]:
    if not per_sample_path.exists():
        return {"RG_abs_err_p50_valid": float("nan")}
    vals: List[float] = []
    with per_sample_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        if r.fieldnames is None or "RG_abs_err_valid" not in r.fieldnames:
            return {"RG_abs_err_p50_valid": float("nan")}
        for row in r:
            vals.append(_safe_float(row.get("RG_abs_err_valid", float("nan"))))
    x = np.asarray(vals, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"RG_abs_err_p50_valid": float("nan")}
    return {"RG_abs_err_p50_valid": float(np.percentile(x, 50))}


def _read_best_epoch(run_dir: Path) -> Optional[int]:
    metrics = run_dir / "metrics_history.json"
    if not metrics.exists():
        return None
    try:
        d = json.loads(metrics.read_text(encoding="utf-8"))
        best = d.get("best_epoch", None)
        if best is None:
            return None
        return int(best)
    except Exception:
        return None


def _read_audit_trends(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rec = dict(row)
            rec["epoch"] = int(float(rec.get("epoch", "nan")))
            rows.append(rec)
    return rows


def _pick_audit_row(rows: List[Dict[str, Any]], best_epoch: Optional[int]) -> Tuple[Optional[Dict[str, Any]], str]:
    if not rows:
        return None, "NO_AUDIT_ROWS"
    if best_epoch is None:
        return rows[-1], "NO_BEST_EPOCH_USE_LAST"
    le = [r for r in rows if int(r.get("epoch", -1)) <= int(best_epoch)]
    if le:
        le.sort(key=lambda r: int(r["epoch"]))
        return le[-1], "LE_BEST"
    rows_sorted = sorted(rows, key=lambda r: int(r["epoch"]))
    return rows_sorted[0], "GE_ONLY"


def _read_audit_metrics(path: Path) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        t = line.strip()
        if not t:
            continue
        try:
            rec = json.loads(t)
            ep = int(rec.get("epoch", -1))
            if ep > 0:
                out[ep] = rec
        except Exception:
            continue
    return out


def _infer_model_family(run_dir: Path, summary: Dict[str, Any]) -> str:
    mf = str(summary.get("model_family", "") or "").strip().lower()
    mode = str(summary.get("model_output_mode", "") or "").strip().lower()
    if mf == "no_correction":
        return "no_correction"
    if mf == "ccm_affine_v1":
        return "ccm_affine_v1"
    if mode in ("residual", "direct"):
        return mode
    if mf and mf not in ("ref_unet",):
        return mf
    tag = run_dir.name.lower()
    if "ccm" in tag:
        return "ccm_affine_v1"
    if "residual" in tag:
        return "residual"
    if "direct" in tag:
        return "direct"
    if "no_correction" in tag:
        return "no_correction"
    return "unknown"


def _health(
    *,
    delta_farthest: float,
    delta_pool: float,
    pool_mode_ok: bool,
    farthest_warn_thr: float = 2.5,
    pool_collapse_thr: float = 8.0,
) -> Tuple[str, str]:
    if not pool_mode_ok:
        return "Incomparable", "POOL_NOT_FARTHEST"
    if np.isfinite(delta_farthest) and np.isfinite(delta_pool):
        if delta_farthest < farthest_warn_thr and delta_pool < pool_collapse_thr:
            return "NotHealthy", "FARTHEST_AND_POOL_WEAK"
        if delta_farthest < farthest_warn_thr and delta_pool >= pool_collapse_thr:
            return "Borderline", "FARTHEST_WEAK_POOL_OK"
        return "Healthy", "OK"
    return "Incomparable", "MISSING_AUDIT_DELTAS"


def _build_row(run_dir: Path) -> Dict[str, Any]:
    summary_path = run_dir / "eval" / "roi_metrics_summary.json"
    per_sample_path = run_dir / "eval" / "roi_metrics_per_sample.csv"
    if not summary_path.exists():
        # no-correction path may not be train run
        summary_path = run_dir / "roi_metrics_summary.json"
        per_sample_path = run_dir / "roi_metrics_per_sample.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing eval summary: {summary_path}")

    summary = _read_summary(summary_path)
    per = _read_per_sample(per_sample_path)
    model_family = _infer_model_family(run_dir, summary)
    run_tag = run_dir.name

    psnr_after = _safe_float(summary.get("metrics", {}).get("psnr_roi_after", {}).get("mean", float("nan")))
    rg_p95 = _safe_float(summary.get("rg_focus_metrics", {}).get("RG_abs_err_p95_valid", float("nan")))
    frac_lt0 = _safe_float(summary.get("do_no_harm", {}).get("frac_psnr_delta_lt_0", float("nan")))
    frac_lt5 = _safe_float(summary.get("do_no_harm", {}).get("frac_psnr_delta_lt_5", float("nan")))
    frac_gt0 = _safe_float(summary.get("do_no_harm", {}).get("frac_psnr_delta_gt_0", float("nan")))
    p5 = _safe_float(summary.get("do_no_harm", {}).get("psnr_delta_p5", float("nan")))
    pmin = _safe_float(summary.get("do_no_harm", {}).get("psnr_delta_min", float("nan")))
    pmed = _safe_float(summary.get("do_no_harm", {}).get("psnr_delta_median", float("nan")))
    delta_abs = _safe_float(summary.get("do_no_harm", {}).get("delta_abs_mean_roi", {}).get("mean", float("nan")))

    best_epoch = _read_best_epoch(run_dir)
    audit_trends_path = run_dir / "audit_trends.csv"
    audit_metrics_path = run_dir / "audit_metrics.jsonl"
    delta_farthest = float("nan")
    delta_pool = float("nan")
    pool_mode_tag = ""
    pool_executed_mode = ""
    pool_strategy = ""
    health_status = "Incomparable"
    health_reason = "NO_AUDIT"
    audit_align_rule = "NONE"

    if audit_trends_path.exists():
        rows = _read_audit_trends(audit_trends_path)
        pick, audit_align_rule = _pick_audit_row(rows, best_epoch)
        if pick is not None:
            ep = int(pick.get("epoch", -1))
            delta_farthest = _safe_float(pick.get("delta_shuffle_farthest", float("nan")))
            delta_pool = _safe_float(pick.get("delta_shuffle_pool", float("nan")))
            pool_strategy = str(pick.get("label_pool_sample_strategy", "") or "")
            pool_mode_tag = str(pick.get("label_shuffle_pool_mode_tag", "") or "")

            metrics_idx = _read_audit_metrics(audit_metrics_path)
            rec = metrics_idx.get(ep, {})
            pool_executed_mode = str(rec.get("label_shuffle_pool_executed_mode", "") or "")
            if not pool_executed_mode:
                # legacy fallback from trends tag
                pool_executed_mode = pool_mode_tag

            pool_mode_ok = (
                (pool_executed_mode == "cross_chip_pool_farthest")
                or (pool_executed_mode == "cross_chip_pool" and pool_strategy == "farthest")
            )
            health_status, health_reason = _health(
                delta_farthest=delta_farthest,
                delta_pool=delta_pool,
                pool_mode_ok=pool_mode_ok,
            )
    else:
        health_status, health_reason = ("Incomparable", "NO_AUDIT_TRENDS")

    return {
        "model_family": model_family,
        "run_tag": run_tag,
        "best_epoch": best_epoch if best_epoch is not None else "",
        "audit_align_rule": audit_align_rule,
        "roi_psnr_after": psnr_after,
        "RG_abs_err_p95_valid": rg_p95,
        "RG_abs_err_p50_valid": per.get("RG_abs_err_p50_valid", float("nan")),
        "frac_psnr_delta_lt_0": frac_lt0,
        "frac_psnr_delta_lt_5": frac_lt5,
        "psnr_delta_p5": p5,
        "psnr_delta_min": pmin,
        "psnr_delta_median": pmed,
        "frac_psnr_delta_gt_0": frac_gt0,
        "delta_abs_mean_roi": delta_abs,
        "delta_farthest": delta_farthest,
        "delta_pool_farthest": delta_pool,
        "label_shuffle_pool_executed_mode": pool_executed_mode,
        "label_pool_sample_strategy": pool_strategy,
        "health_status": health_status,
        "health_reason": health_reason,
        "source_eval_path": str(summary_path),
    }


def _write_csv(path: Path, rows: List[Dict[str, Any]], cols: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _write_md(path: Path, rows: List[Dict[str, Any]], cols: List[str]) -> None:
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                vals.append("nan" if math.isnan(v) else f"{v:.6g}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description="Build chip008 loss alignment table from run dirs.")
    p.add_argument("--run-dirs", type=Path, nargs="+", required=True, help="Run dirs (each containing eval outputs)")
    p.add_argument("--rg2conc-summary", type=Path, default=None, help="Optional rg2conc_v0_summary.csv to merge AE/RE stats")
    p.add_argument("--output-csv", type=Path, required=True)
    p.add_argument("--output-md", type=Path, required=True)
    p.add_argument(
        "--include-only-healthy",
        action="store_true",
        help="Only keep health_status=Healthy rows in main output (others still in *_all copy).",
    )
    args = p.parse_args()

    rows = [_build_row(rd.resolve()) for rd in args.run_dirs]
    rows.sort(key=lambda x: (str(x.get("model_family", "")), str(x.get("run_tag", ""))))

    if args.rg2conc_summary is not None and args.rg2conc_summary.exists():
        with args.rg2conc_summary.open("r", encoding="utf-8", newline="") as f:
            rr = list(csv.DictReader(f))
        by_tag: Dict[str, Dict[str, str]] = {}
        by_pair: Dict[Tuple[str, str], Dict[str, str]] = {}
        for r in rr:
            t = str(r.get("run_tag", "") or "").strip()
            m = str(r.get("model_family", "") or "").strip()
            if t:
                by_tag[t] = r
            if t and m:
                by_pair[(t, m)] = r
        for row in rows:
            tag = str(row.get("run_tag", "")).strip()
            mf = str(row.get("model_family", "")).strip()
            hit = by_pair.get((tag, mf), by_tag.get(tag))
            if not hit:
                continue
            for k in ("AE_p50", "AE_p95", "RE_p50", "RE_p95", "PassRate@5%", "PassRate@10%"):
                if k in hit and hit[k] not in ("", None):
                    row[k] = hit[k]

    cols = [
        "model_family",
        "run_tag",
        "best_epoch",
        "audit_align_rule",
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
        "delta_farthest",
        "delta_pool_farthest",
        "label_shuffle_pool_executed_mode",
        "label_pool_sample_strategy",
        "AE_p50",
        "AE_p95",
        "RE_p50",
        "RE_p95",
        "PassRate@5%",
        "PassRate@10%",
        "health_status",
        "health_reason",
        "source_eval_path",
    ]

    all_csv = args.output_csv.with_name(args.output_csv.stem + "_all.csv")
    all_md = args.output_md.with_name(args.output_md.stem + "_all.md")
    _write_csv(all_csv.resolve(), rows, cols)
    _write_md(all_md.resolve(), rows, cols)

    if args.include_only_healthy:
        keep = [r for r in rows if str(r.get("health_status", "")) == "Healthy"]
    else:
        keep = rows

    _write_csv(args.output_csv.resolve(), keep, cols)
    _write_md(args.output_md.resolve(), keep, cols)

    print(f"[INFO] wrote {args.output_csv.resolve()}")
    print(f"[INFO] wrote {args.output_md.resolve()}")
    print(f"[INFO] wrote {all_csv.resolve()}")
    print(f"[INFO] wrote {all_md.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
