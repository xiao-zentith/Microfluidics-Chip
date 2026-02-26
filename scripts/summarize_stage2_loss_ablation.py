#!/usr/bin/env python3
"""Summarize Stage2 loss ablation runs with locked health criteria (v322.1)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _safe_float(v: Any, default: float = float("nan")) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else float(default)
    except Exception:
        return float(default)


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except Exception:
        return int(default)


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _collect_run_dirs(runs_root: Path) -> List[Path]:
    out: List[Path] = []
    for cfg in sorted(runs_root.rglob("run_config.json")):
        rd = cfg.parent
        if (rd / "metrics_history.json").exists() and (rd / "audit_trends.csv").exists():
            out.append(rd)
    return out


def _find_eval_summary(run_dir: Path) -> Optional[Path]:
    direct = [
        run_dir / "eval" / "roi_metrics_summary.json",
        run_dir / "roi_metrics_summary.json",
    ]
    for p in direct:
        if p.exists():
            return p
    candidates = []
    for p in sorted(run_dir.glob("**/roi_metrics_summary.json")):
        if "audit_eval" in p.as_posix():
            continue
        candidates.append(p)
    return candidates[0] if candidates else None


def _extract_fold_id(run_cfg: Dict[str, Any], run_dir: Path) -> str:
    path_text = str((((run_cfg.get("paths") or {}).get("val_npz")) or ""))
    m = re.search(r"val_(chip\d+)", path_text)
    if m:
        return str(m.group(1))
    m2 = re.search(r"(chip\d+)", run_dir.as_posix())
    if m2:
        return str(m2.group(1))
    return "unknown_fold"


def _extract_best(metrics: Dict[str, Any]) -> Tuple[int, float, float]:
    best_epoch = _safe_int(metrics.get("best_epoch"), 0)
    best_psnr_roi = _safe_float(metrics.get("best_psnr_roi"), float("nan"))
    best_psnr_full_at_best = _safe_float(metrics.get("best_psnr_full_at_best"), float("nan"))
    if best_epoch > 0:
        return best_epoch, best_psnr_roi, best_psnr_full_at_best
    vals = metrics.get("val_psnr_roi", [])
    if isinstance(vals, list) and vals:
        arr = [_safe_float(x) for x in vals]
        best_idx = max(range(len(arr)), key=lambda i: arr[i] if math.isfinite(arr[i]) else float("-inf"))
        be = int(best_idx + 1)
        bp = float(arr[best_idx])
        full_vals = metrics.get("val_psnr_full", metrics.get("val_psnr", []))
        bf = _safe_float(full_vals[best_idx]) if isinstance(full_vals, list) and best_idx < len(full_vals) else float("nan")
        return be, bp, bf
    return 0, float("nan"), float("nan")


def _read_audit_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            row2 = dict(row)
            row2["epoch"] = _safe_int(row.get("epoch"), 0)
            rows.append(row2)
    return rows


def _read_audit_metrics_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if not t:
                continue
            try:
                out.append(json.loads(t))
            except Exception:
                continue
    return out


def _pick_audit_metrics_record(records: List[Dict[str, Any]], epoch: int, tag: str) -> Optional[Dict[str, Any]]:
    if not records:
        return None
    for r in records:
        if str(r.get("tag", "")) == str(tag):
            return r
    for r in records:
        if _safe_int(r.get("epoch"), -1) == int(epoch):
            return r
    return None


def _pick_audit_row(rows: List[Dict[str, Any]], best_epoch: int) -> Tuple[Optional[Dict[str, Any]], str]:
    if not rows:
        return None, "missing"
    if best_epoch <= 0:
        return rows[-1], "fallback_last"
    le: Optional[Dict[str, Any]] = None
    ge: Optional[Dict[str, Any]] = None
    for r in rows:
        ep = _safe_int(r.get("epoch"), 0)
        if ep <= best_epoch and (le is None or ep > _safe_int(le.get("epoch"), 0)):
            le = r
        if ep >= best_epoch and (ge is None or ep < _safe_int(ge.get("epoch"), 0)):
            ge = r
    if le is not None:
        return le, "max_epoch_le_best"
    if ge is not None:
        return ge, "min_epoch_ge_best"
    return rows[-1], "fallback_last"


def _health_status(
    *,
    delta_farthest: float,
    delta_pool_farthest: float,
    pool_farthest_valid: bool,
    rg_min_g_used: float,
    expected_rg_min_g: float,
    farthest_warn_threshold_db: float,
    pool_collapse_threshold_db: float,
    audit_row_found: bool,
) -> Tuple[str, str, str]:
    reasons: List[str] = []
    pool_check = "SKIPPED"

    if not audit_row_found:
        reasons.append("MISSING_AUDIT_ROW")
    if not math.isfinite(delta_farthest):
        reasons.append("MISSING_DELTA_FARTHEST")
    if not pool_farthest_valid:
        reasons.append("POOL_NOT_FARTHEST")
    if not math.isfinite(rg_min_g_used) or abs(rg_min_g_used - expected_rg_min_g) > 1e-9:
        reasons.append("RG_MIN_G_MISMATCH")

    if reasons:
        return "Incomparable", ";".join(reasons), pool_check

    pool_check = "PASS" if (delta_pool_farthest >= pool_collapse_threshold_db) else "FAIL"
    if delta_farthest < farthest_warn_threshold_db and delta_pool_farthest < pool_collapse_threshold_db:
        return "NotHealthy", "FARTHEST_LT_2P5_AND_POOL_LT_8", pool_check
    if delta_farthest < farthest_warn_threshold_db and delta_pool_farthest >= pool_collapse_threshold_db:
        return "Borderline", "FARTHEST_LT_2P5_BUT_POOL_GE_8", pool_check
    return "Healthy", "OK", pool_check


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


def _effect_size(rows: List[Dict[str, Any]]) -> None:
    by_fold: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_fold.setdefault(str(r.get("fold_id", "unknown_fold")), []).append(r)

    for fold, items in by_fold.items():
        baseline: Optional[Dict[str, Any]] = None
        for r in items:
            if (
                str(r.get("loss_preset")) == "baseline"
                and abs(_safe_float(r.get("lambda_ratio_effective"), 0.0)) < 1e-12
                and abs(_safe_float(r.get("lambda_logratio_effective"), 0.0)) < 1e-12
                and abs(_safe_float(r.get("lambda_rgmean_effective"), 0.0)) < 1e-12
            ):
                if baseline is None or _safe_float(r.get("best_psnr_roi"), float("-inf")) > _safe_float(
                    baseline.get("best_psnr_roi"), float("-inf")
                ):
                    baseline = r
        if baseline is None:
            for r in items:
                r["d_best_psnr_roi_vs_baseline"] = float("nan")
                r["d_RG_abs_err_mean_valid_vs_baseline"] = float("nan")
                r["d_RG_abs_err_p95_valid_vs_baseline"] = float("nan")
                r["d_delta_farthest_vs_baseline"] = float("nan")
                r["effect_size_baseline_found"] = 0
            continue

        b_psnr = _safe_float(baseline.get("best_psnr_roi"))
        b_rg_mean = _safe_float(baseline.get("RG_abs_err_mean_valid"))
        b_rg_p95 = _safe_float(baseline.get("RG_abs_err_p95_valid"))
        b_df = _safe_float(baseline.get("delta_shuffle_farthest"))
        for r in items:
            r["d_best_psnr_roi_vs_baseline"] = _safe_float(r.get("best_psnr_roi")) - b_psnr
            r["d_RG_abs_err_mean_valid_vs_baseline"] = _safe_float(r.get("RG_abs_err_mean_valid")) - b_rg_mean
            r["d_RG_abs_err_p95_valid_vs_baseline"] = _safe_float(r.get("RG_abs_err_p95_valid")) - b_rg_p95
            r["d_delta_farthest_vs_baseline"] = _safe_float(r.get("delta_shuffle_farthest")) - b_df
            r["effect_size_baseline_found"] = 1


def _apply_ratio_debug_comparability(rows: List[Dict[str, Any]]) -> None:
    ref_eps = float("nan")
    ref_mask = ""
    ref_radius = 0
    for r in rows:
        eps = _safe_float(r.get("ratio_eps_used"), float("nan"))
        mask = str(r.get("ratio_mask_effective_used", "")).strip().lower()
        radius = _safe_int(r.get("ratio_roi_radius_used"), 0)
        if math.isfinite(eps) and mask:
            ref_eps = float(eps)
            ref_mask = str(mask)
            ref_radius = int(radius)
            break

    for r in rows:
        reasons: List[str] = []
        eps = _safe_float(r.get("ratio_eps_used"), float("nan"))
        mask = str(r.get("ratio_mask_effective_used", "")).strip().lower()
        radius = _safe_int(r.get("ratio_roi_radius_used"), 0)

        if not math.isfinite(ref_eps) or not ref_mask:
            reasons.append("MISSING_RATIO_DEBUG_REFERENCE")
        else:
            if (not math.isfinite(eps)) or abs(eps - ref_eps) > 1e-12:
                reasons.append("EPS_MISMATCH")
            if mask != ref_mask:
                reasons.append("MASK_MISMATCH")
            if mask == "roi" and ref_mask == "roi" and int(radius) != int(ref_radius):
                reasons.append("ROI_RADIUS_MISMATCH")

        comparable = 1 if len(reasons) == 0 else 0
        r["ratio_debug_comparable"] = int(comparable)
        r["ratio_debug_incomparable_reason"] = ("OK" if comparable else ";".join(reasons))
        if not comparable:
            prev = str(r.get("health_reason", "")).strip()
            merged_reason = ";".join([x for x in [prev, r["ratio_debug_incomparable_reason"]] if x and x != "OK"])
            r["health_status"] = "Incomparable"
            r["health_reason"] = merged_reason if merged_reason else r["ratio_debug_incomparable_reason"]


def main() -> int:
    p = argparse.ArgumentParser(description="Summarize Stage2 loss ablation runs (v322.1).")
    p.add_argument("--runs-root", type=Path, required=True, help="Root directory containing run subdirs.")
    p.add_argument("--output-csv", type=Path, required=True, help="Output ablation table CSV.")
    p.add_argument("--output-json", type=Path, default=None, help="Optional JSON mirror.")
    p.add_argument("--expected-rg-min-g", type=float, default=0.02, help="Expected rg_min_g for comparability.")
    p.add_argument("--farthest-warn-threshold-db", type=float, default=2.5, help="Farthest warning threshold.")
    p.add_argument("--pool-collapse-threshold-db", type=float, default=8.0, help="Pool collapse threshold.")
    args = p.parse_args()

    run_dirs = _collect_run_dirs(args.runs_root.resolve())
    rows: List[Dict[str, Any]] = []

    for rd in run_dirs:
        run_cfg = _read_json(rd / "run_config.json")
        metrics = _read_json(rd / "metrics_history.json")
        best_epoch, best_psnr_roi, best_psnr_full_at_best = _extract_best(metrics)

        audit_rows = _read_audit_rows(rd / "audit_trends.csv")
        audit_row, audit_pick_rule = _pick_audit_row(audit_rows, best_epoch)

        process_flags = ""
        delta_farthest = float("nan")
        delta_pool_raw = float("nan")
        delta_pool_farthest = float("nan")
        pool_executed_mode = ""
        pool_sample_strategy = ""
        pool_farthest_valid = False
        audit_epoch_used = float("nan")
        if audit_row is not None:
            process_flags = str(audit_row.get("flags", ""))
            delta_farthest = _safe_float(
                audit_row.get("delta_shuffle_farthest", audit_row.get("delta_shuffle_strong"))
            )
            delta_pool_raw = _safe_float(audit_row.get("delta_shuffle_pool"))
            pool_sample_strategy = str(audit_row.get("label_pool_sample_strategy", "")).strip().lower()
            audit_epoch_used = _safe_float(audit_row.get("epoch"))
            audit_metrics_records = _read_audit_metrics_jsonl(rd / "audit_metrics.jsonl")
            picked_metrics = _pick_audit_metrics_record(
                records=audit_metrics_records,
                epoch=_safe_int(audit_row.get("epoch"), 0),
                tag=str(audit_row.get("tag", "")),
            )
            if picked_metrics is not None:
                pool_executed_mode = str(picked_metrics.get("label_shuffle_pool_executed_mode", "")).strip().lower()
                pool_sample_strategy = str(
                    picked_metrics.get("label_pool_sample_strategy", pool_sample_strategy)
                ).strip().lower()
            pool_farthest_valid = bool(
                math.isfinite(delta_pool_raw)
                and pool_executed_mode
                and (
                    pool_executed_mode == "cross_chip_pool_farthest"
                    or (pool_executed_mode == "cross_chip_pool" and pool_sample_strategy == "farthest")
                )
            )
            if pool_farthest_valid:
                delta_pool_farthest = float(delta_pool_raw)

        eval_path = _find_eval_summary(rd)
        eval_summary: Dict[str, Any] = {}
        if eval_path is not None and eval_path.exists():
            eval_summary = _read_json(eval_path)
        rg_focus = dict(eval_summary.get("rg_focus_metrics", {}) or {})
        roi_focus = dict(eval_summary.get("roi_before_after_focus", {}) or {})
        ratio_debug = dict(eval_summary.get("ratio_debug", {}) or {})
        ratio_denom_suggest = dict(ratio_debug.get("denom_min_suggest", {}) or {})
        rg_min_g_used = _safe_float(eval_summary.get("rg_min_g"), float("nan"))

        health_status, health_reason, pool_collapse_check = _health_status(
            delta_farthest=delta_farthest,
            delta_pool_farthest=delta_pool_farthest,
            pool_farthest_valid=pool_farthest_valid,
            rg_min_g_used=rg_min_g_used,
            expected_rg_min_g=float(args.expected_rg_min_g),
            farthest_warn_threshold_db=float(args.farthest_warn_threshold_db),
            pool_collapse_threshold_db=float(args.pool_collapse_threshold_db),
            audit_row_found=(audit_row is not None),
        )

        loss_cfg = dict((run_cfg.get("loss") or {}))
        row: Dict[str, Any] = {
            "run_dir": str(rd),
            "run_name": rd.name,
            "fold_id": _extract_fold_id(run_cfg, rd),
            "best_epoch": int(best_epoch),
            "best_psnr_roi": float(best_psnr_roi),
            "best_psnr_full_at_best": float(best_psnr_full_at_best),
            "stop_epoch": _safe_int(metrics.get("stop_epoch", metrics.get("final_epoch", 0))),
            "stop_reason": str(metrics.get("stop_reason", "unknown")),
            "loss_preset": loss_cfg.get("preset"),
            "lambda_cos_effective": _safe_float(loss_cfg.get("lambda_cos_effective"), float("nan")),
            "lambda_ratio_effective": _safe_float(loss_cfg.get("lambda_ratio_effective"), float("nan")),
            "lambda_logratio_effective": _safe_float(loss_cfg.get("lambda_logratio_effective"), float("nan")),
            "lambda_rgmean_effective": _safe_float(loss_cfg.get("lambda_rgmean_effective"), float("nan")),
            "ratio_mode": str(loss_cfg.get("ratio_mode", "")),
            "ratio_mask": str(loss_cfg.get("ratio_mask_input", "")),
            "ratio_mask_effective": str(loss_cfg.get("ratio_mask_effective", "")),
            "denom_min": _safe_float(loss_cfg.get("ratio_denom_min"), float("nan")),
            "audit_epoch_used": audit_epoch_used,
            "audit_pick_rule": audit_pick_rule,
            "process_flags": process_flags,
            "health_status": health_status,
            "health_reason": health_reason,
            "conclusion_primary": "health_status",
            "delta_shuffle_farthest": float(delta_farthest),
            "delta_pool_farthest": float(delta_pool_farthest),
            "delta_pool_raw": float(delta_pool_raw),
            "pool_collapse_threshold_db": float(args.pool_collapse_threshold_db),
            "pool_collapse_check": pool_collapse_check,
            "label_shuffle_pool_executed_mode": pool_executed_mode,
            "label_pool_sample_strategy": pool_sample_strategy,
            "ratio_eps_used": _safe_float(eval_summary.get("ratio_eps"), float("nan")),
            "ratio_mask_effective_used": str(eval_summary.get("ratio_mask_effective", "")),
            "ratio_roi_radius_used": _safe_int(eval_summary.get("roi_radius"), 0),
            "denom_min_suggest_p1": _safe_float(ratio_denom_suggest.get("p1"), float("nan")),
            "denom_min_suggest_p5": _safe_float(ratio_denom_suggest.get("p5"), float("nan")),
            "rg_min_g_used": float(rg_min_g_used),
            "rg_min_g_expected": float(args.expected_rg_min_g),
            "rg_valid_fraction": _safe_float(rg_focus.get("rg_valid_fraction"), float("nan")),
            "RG_abs_err_mean_valid": _safe_float(rg_focus.get("RG_abs_err_mean_valid"), float("nan")),
            "RG_abs_err_p95_valid": _safe_float(rg_focus.get("RG_abs_err_p95_valid"), float("nan")),
            "G_mean_gt_min": _safe_float(rg_focus.get("G_mean_gt_min"), float("nan")),
            "G_mean_gt_p50": _safe_float(rg_focus.get("G_mean_gt_p50"), float("nan")),
            "G_mean_gt_p95": _safe_float(rg_focus.get("G_mean_gt_p95"), float("nan")),
            "ROI_MSE_before_mean": _safe_float((((roi_focus.get("ROI_MSE_before") or {}).get("mean"))), float("nan")),
            "ROI_MSE_after_mean": _safe_float((((roi_focus.get("ROI_MSE_after") or {}).get("mean"))), float("nan")),
            "ROI_PSNR_before_mean": _safe_float((((roi_focus.get("ROI_PSNR_before") or {}).get("mean"))), float("nan")),
            "ROI_PSNR_after_mean": _safe_float((((roi_focus.get("ROI_PSNR_after") or {}).get("mean"))), float("nan")),
            "eval_summary_path": (str(eval_path) if eval_path is not None else ""),
        }
        rows.append(row)

    _effect_size(rows)
    _apply_ratio_debug_comparability(rows)
    rows.sort(key=lambda x: (str(x.get("fold_id", "")), str(x.get("run_name", ""))))
    _write_csv(args.output_csv.resolve(), rows)

    if args.output_json is not None:
        out_json = args.output_json.resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[INFO] runs={len(rows)}")
    print(f"[INFO] ablation table: {args.output_csv.resolve()}")
    if args.output_json is not None:
        print(f"[INFO] json mirror: {args.output_json.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
