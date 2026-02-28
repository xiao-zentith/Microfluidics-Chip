#!/usr/bin/env python3
"""
Summarize chip008 CCM+smallres prototype runs with fixed comparable fields.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _safe_float(v: Any, default: float = float("nan")) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_summary_path(run_dir: Path, best_epoch: Optional[int]) -> Path:
    p1 = run_dir / "eval" / "roi_metrics_summary.json"
    p2 = run_dir / "roi_metrics_summary.json"
    if p1.exists():
        return p1
    if p2.exists():
        return p2

    # Fallback for runs that only have periodic-audit eval outputs.
    cands: List[Path] = []
    if best_epoch is not None:
        cands.append(
            run_dir
            / "audit_eval"
            / f"epoch_{int(best_epoch):04d}"
            / "normal"
            / "roi_metrics_summary.json"
        )
    cands.extend(
        [
            run_dir / "audit_eval" / "epoch_best" / "normal" / "roi_metrics_summary.json",
            run_dir / "audit_eval" / "epoch_final" / "normal" / "roi_metrics_summary.json",
        ]
    )
    for p in cands:
        if p.exists():
            return p

    raise FileNotFoundError(f"Missing roi_metrics_summary.json under {run_dir}")


def _read_per_sample_p50(run_dir: Path, summary_path: Optional[Path] = None) -> float:
    p1 = run_dir / "eval" / "roi_metrics_per_sample.csv"
    p2 = run_dir / "roi_metrics_per_sample.csv"
    csv_path = p1 if p1.exists() else p2
    if not csv_path.exists() and summary_path is not None:
        cand = summary_path.parent / "roi_metrics_per_sample.csv"
        if cand.exists():
            csv_path = cand
    if not csv_path.exists():
        return float("nan")
    vals: List[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        if not r.fieldnames or "RG_abs_err_valid" not in r.fieldnames:
            return float("nan")
        for row in r:
            vals.append(_safe_float(row.get("RG_abs_err_valid"), float("nan")))
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.percentile(arr, 50))


def _read_best_epoch(run_dir: Path) -> Optional[int]:
    p = run_dir / "metrics_history.json"
    if not p.exists():
        return None
    try:
        d = _read_json(p)
        x = d.get("best_epoch", None)
        return (None if x is None else int(x))
    except Exception:
        return None


def _read_model_family_from_run_config(run_dir: Path) -> Optional[str]:
    p = run_dir / "run_config.json"
    if not p.exists():
        return None
    try:
        d = _read_json(p)
        x = str(d.get("model_family", "") or "").strip().lower()
        return x if x else None
    except Exception:
        return None


def _read_audit_rows(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rec = dict(row)
            rec["epoch"] = int(float(rec.get("epoch", "nan")))
            out.append(rec)
    return out


def _pick_audit_row(rows: List[Dict[str, Any]], best_epoch: Optional[int]) -> Tuple[Optional[Dict[str, Any]], str]:
    if not rows:
        return None, "NO_AUDIT_ROWS"
    if best_epoch is None:
        return rows[-1], "NO_BEST_EPOCH_USE_LAST"
    le = [r for r in rows if int(r.get("epoch", -1)) <= int(best_epoch)]
    if le:
        le.sort(key=lambda z: int(z["epoch"]))
        return le[-1], "LE_BEST"
    rows = sorted(rows, key=lambda z: int(z["epoch"]))
    return rows[0], "GE_ONLY"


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


def _infer_chip_id(summary: Dict[str, Any], run_tag: str) -> str:
    npz_path = str(summary.get("npz", "") or "")
    m = re.search(r"val_chip(\d+)", npz_path)
    if m:
        return f"chip{m.group(1)}"
    m2 = re.search(r"(chip\d+)", run_tag)
    if m2:
        return m2.group(1)
    return "unknown"


def _stats_dict(d: Dict[str, Any], key: str) -> Dict[str, float]:
    x = d.get(key, {})
    if not isinstance(x, dict):
        return {"mean": float("nan"), "p50": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {
        "mean": _safe_float(x.get("mean"), float("nan")),
        "p50": _safe_float(x.get("p50"), float("nan")),
        "p95": _safe_float(x.get("p95"), float("nan")),
        "max": _safe_float(x.get("max"), float("nan")),
    }


def _read_rg2conc_map(path: Optional[Path]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if path is None or not path.exists():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            mf = str(row.get("model_family", "") or "").strip()
            tag = str(row.get("run_tag", "") or "").strip()
            if mf and tag:
                out[(mf, tag)] = dict(row)
    return out


def _lookup_rg2conc(
    rg2conc_map: Dict[Tuple[str, str], Dict[str, Any]],
    *,
    model_family: str,
    run_tag: str,
) -> Optional[Dict[str, Any]]:
    key = (str(model_family), str(run_tag))
    hit = rg2conc_map.get(key, None)
    if hit is not None:
        return hit
    # Backward/compat fallback: match by run_tag only when unique.
    cands = [v for (mf, rt), v in rg2conc_map.items() if str(rt) == str(run_tag)]
    if len(cands) == 1:
        return cands[0]
    return None


def _write_csv(path: Path, rows: List[Dict[str, Any]], columns: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def _write_md(path: Path, rows: List[Dict[str, Any]], columns: List[str]) -> None:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        vals: List[str] = []
        for c in columns:
            v = row.get(c, "")
            if isinstance(v, float):
                vals.append("nan" if math.isnan(v) else f"{v:.6g}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_run_row(run_dir: Path, rg2conc_map: Dict[Tuple[str, str], Dict[str, Any]]) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    run_dir = run_dir.resolve()
    run_tag = run_dir.name
    best_epoch = _read_best_epoch(run_dir)
    summary_path = _read_summary_path(run_dir, best_epoch=best_epoch)
    summary = _read_json(summary_path)
    model_family = str(summary.get("model_family", "") or "unknown").strip().lower()
    if model_family in ("", "unknown", "none", "null"):
        from_cfg = _read_model_family_from_run_config(run_dir)
        if from_cfg:
            model_family = from_cfg
    if model_family in ("", "unknown", "none", "null"):
        tag_l = str(run_tag).lower()
        if "residual" in tag_l or "ref_unet" in tag_l:
            model_family = "ref_unet"
    chip_id = _infer_chip_id(summary, run_tag)
    rg_p50 = _read_per_sample_p50(run_dir, summary_path=summary_path)

    audit_trends = _read_audit_rows(run_dir / "audit_trends.csv")
    audit_pick, align_rule = _pick_audit_row(audit_trends, best_epoch)
    audit_metrics = _read_audit_metrics(run_dir / "audit_metrics.jsonl")

    delta_farthest = float("nan")
    delta_pool = float("nan")
    delta_signal_zero = float("nan")
    delta_ref0 = float("nan")
    pool_requested_mode = ""
    pool_executed_mode = ""
    pool_executed_strategy = ""
    health_status = "WARN"
    health_reason = "NO_AUDIT"

    if audit_pick is not None:
        epoch = int(audit_pick.get("epoch", -1))
        delta_farthest = _safe_float(audit_pick.get("delta_shuffle_farthest"), float("nan"))
        delta_pool = _safe_float(audit_pick.get("delta_shuffle_pool"), float("nan"))
        delta_signal_zero = _safe_float(audit_pick.get("delta_signal_zero"), float("nan"))
        delta_ref0 = _safe_float(audit_pick.get("delta0"), float("nan"))
        pool_executed_strategy = str(audit_pick.get("label_pool_sample_strategy", "") or "")
        rec = audit_metrics.get(epoch, {})
        pool_requested_mode = str(rec.get("label_shuffle_pool_requested_mode", "") or "")
        pool_executed_mode = str(rec.get("label_shuffle_pool_executed_mode", "") or "")
        pool_mode_ok = (
            pool_executed_mode == "cross_chip_pool_farthest"
            or (pool_executed_mode == "cross_chip_pool" and pool_executed_strategy == "farthest")
        )
        if pool_mode_ok:
            health_status, health_reason = "PASS", "OK"
        else:
            health_status, health_reason = "WARN", "POOL_MODE_NOT_FARTHEST_OR_MISSING"

    dnh = summary.get("do_no_harm", {}) or {}
    metrics = summary.get("metrics", {}) or {}
    rg_focus = summary.get("rg_focus_metrics", {}) or {}
    row = {
        "model_family": model_family,
        "run_tag": run_tag,
        "chip_id": chip_id,
        "best_epoch": (best_epoch if best_epoch is not None else ""),
        "audit_align_rule": align_rule,
        "roi_psnr_after": _safe_float((metrics.get("psnr_roi_after", {}) or {}).get("mean"), float("nan")),
        "RG_abs_err_p95_valid": _safe_float(rg_focus.get("RG_abs_err_p95_valid"), float("nan")),
        "RG_abs_err_p50_valid": rg_p50,
        "frac_psnr_delta_lt_0": _safe_float(dnh.get("frac_psnr_delta_lt_0"), float("nan")),
        "frac_psnr_delta_lt_5": _safe_float(dnh.get("frac_psnr_delta_lt_5"), float("nan")),
        "psnr_delta_p5": _safe_float(dnh.get("psnr_delta_p5"), float("nan")),
        "psnr_delta_min": _safe_float(dnh.get("psnr_delta_min"), float("nan")),
        "psnr_delta_median": _safe_float(dnh.get("psnr_delta_median"), float("nan")),
        "frac_psnr_delta_gt_0": _safe_float(dnh.get("frac_psnr_delta_gt_0"), float("nan")),
        "delta_abs_mean_roi": _safe_float((dnh.get("delta_abs_mean_roi", {}) or {}).get("mean"), float("nan")),
        "delta_farthest": delta_farthest,
        "delta_pool_farthest": delta_pool,
        "delta_signal_zero": delta_signal_zero,
        "delta_ref0": delta_ref0,
        "pool_requested_mode": pool_requested_mode,
        "pool_executed_mode": pool_executed_mode,
        "pool_executed_strategy": pool_executed_strategy,
        "health_status": health_status,
        "health_reason": health_reason,
        "source_eval_path": str(summary_path),
        "AE_p95": float("nan"),
        "RE_p95": float("nan"),
        "PassRate@5%": float("nan"),
        "PassRate@10%": float("nan"),
    }

    hit = _lookup_rg2conc(rg2conc_map, model_family=model_family, run_tag=run_tag)
    if hit is not None:
        row["AE_p95"] = _safe_float(hit.get("AE_p95"), float("nan"))
        row["RE_p95"] = _safe_float(hit.get("RE_p95"), float("nan"))
        row["PassRate@5%"] = _safe_float(hit.get("PassRate@5%"), float("nan"))
        row["PassRate@10%"] = _safe_float(hit.get("PassRate@10%"), float("nan"))

    diag: Optional[Dict[str, Any]] = None
    if model_family in ("ccm_smallres_v1", "ccm_smallres_v2"):
        ccm_stats = summary.get("ccm_stats", {}) or {}
        ccm_m = _stats_dict(ccm_stats, "m_dist_fro")
        ccm_b = _stats_dict(ccm_stats, "b_norm")
        branch = summary.get("ccm_branch_effectiveness", {}) or {}
        dsmall_abs = _stats_dict(dnh, "delta_small_abs_mean_roi")
        dsmall_l2 = _stats_dict(dnh, "delta_small_l2_mean_roi")
        psnr_gain = _stats_dict(branch, "psnr_roi_gain_final_minus_ccm_only")
        rg_gain = _stats_dict(branch, "rg_abs_err_gain_final_minus_ccm_only")
        g_guard = summary.get("ccm_guardrail", {}) or {}
        rg_p95_ccm_only = _safe_float(branch.get("rg_abs_err_p95_ccm_only"), float("nan"))
        rg_p95_final = _safe_float(branch.get("rg_abs_err_p95_final"), float("nan"))
        rg_p95_gain = _safe_float(branch.get("rg_abs_err_p95_gain_final_minus_ccm_only"), float("nan"))

        diagnosis_flag = "OK"
        if not bool(branch.get("enabled", False)):
            diagnosis_flag = "NO_CCM_ONLY_METRICS"
        elif np.isfinite(rg_p95_gain) and rg_p95_gain < -1.0:
            diagnosis_flag = "HARMFUL_SMALLRES_RG_TAIL"
        elif dsmall_abs["mean"] > 0.08 and ccm_m["mean"] < 0.08 and psnr_gain["mean"] > 0.2:
            diagnosis_flag = "RESIDUAL_DOMINATES_CCM"
        elif dsmall_abs["mean"] < 0.01 and psnr_gain["mean"] < 0.2:
            diagnosis_flag = "UNDERFIT_CCM_DOMINANT"

        diag = {
            "model_family": model_family,
            "run_tag": run_tag,
            "chip_id": chip_id,
            "delta_small_abs_mean_roi_mean": dsmall_abs["mean"],
            "delta_small_abs_mean_roi_p50": dsmall_abs["p50"],
            "delta_small_abs_mean_roi_p95": dsmall_abs["p95"],
            "delta_small_l2_mean_roi_mean": dsmall_l2["mean"],
            "delta_small_l2_mean_roi_p50": dsmall_l2["p50"],
            "delta_small_l2_mean_roi_p95": dsmall_l2["p95"],
            "ccm_m_dist_fro_mean": ccm_m["mean"],
            "ccm_m_dist_fro_p50": ccm_m["p50"],
            "ccm_m_dist_fro_p95": ccm_m["p95"],
            "ccm_b_norm_mean": ccm_b["mean"],
            "ccm_b_norm_p50": ccm_b["p50"],
            "ccm_b_norm_p95": ccm_b["p95"],
            "psnr_roi_ccm_only_mean": _safe_float((branch.get("psnr_roi_ccm_only", {}) or {}).get("mean"), float("nan")),
            "psnr_roi_final_mean": _safe_float((branch.get("psnr_roi_final", {}) or {}).get("mean"), float("nan")),
            "psnr_roi_gain_final_minus_ccm_only_mean": psnr_gain["mean"],
            "psnr_roi_gain_final_minus_ccm_only_p50": psnr_gain["p50"],
            "psnr_roi_gain_final_minus_ccm_only_p95": psnr_gain["p95"],
            "rg_abs_err_p95_ccm_only": rg_p95_ccm_only,
            "rg_abs_err_p95_final": rg_p95_final,
            "rg_abs_err_p95_gain_final_minus_ccm_only": rg_p95_gain,
            "rg_abs_err_gain_final_minus_ccm_only_mean": rg_gain["mean"],
            "g_guardrail_enabled_in_model": bool(g_guard.get("enabled_in_model", False)),
            "g_guardrail_applied_frac_mean": _safe_float((g_guard.get("g_guardrail_applied_frac", {}) or {}).get("mean"), float("nan")),
            "g_guardrail_applied_frac_p95": _safe_float((g_guard.get("g_guardrail_applied_frac", {}) or {}).get("p95"), float("nan")),
            "diagnosis_flag": diagnosis_flag,
        }

    return row, diag


def main() -> int:
    p = argparse.ArgumentParser(description="Summarize ccm_smallres prototype runs.")
    p.add_argument("--run-dirs", type=Path, nargs="+", required=True, help="Run directories to include in unified table.")
    p.add_argument("--rg2conc-summary", type=Path, default=None, help="Optional rg2conc_v0 summary CSV.")
    p.add_argument("--output-main-csv", type=Path, required=True)
    p.add_argument("--output-main-md", type=Path, required=True)
    p.add_argument("--output-diagnosis-csv", type=Path, required=True)
    p.add_argument("--output-diagnosis-md", type=Path, required=True)
    args = p.parse_args()

    rg2conc_map = _read_rg2conc_map(args.rg2conc_summary)

    main_rows: List[Dict[str, Any]] = []
    diag_rows: List[Dict[str, Any]] = []
    for rd in args.run_dirs:
        row, diag = _load_run_row(rd, rg2conc_map)
        main_rows.append(row)
        if diag is not None:
            diag_rows.append(diag)

    main_rows.sort(key=lambda r: (str(r.get("chip_id", "")), str(r.get("model_family", "")), str(r.get("run_tag", ""))))
    diag_rows.sort(key=lambda r: str(r.get("run_tag", "")))

    main_cols = [
        "model_family",
        "run_tag",
        "chip_id",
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
        "delta_signal_zero",
        "delta_ref0",
        "pool_requested_mode",
        "pool_executed_mode",
        "pool_executed_strategy",
        "health_status",
        "health_reason",
        "AE_p95",
        "RE_p95",
        "PassRate@5%",
        "PassRate@10%",
        "source_eval_path",
    ]

    diag_cols = [
        "model_family",
        "run_tag",
        "chip_id",
        "delta_small_abs_mean_roi_mean",
        "delta_small_abs_mean_roi_p50",
        "delta_small_abs_mean_roi_p95",
        "delta_small_l2_mean_roi_mean",
        "delta_small_l2_mean_roi_p50",
        "delta_small_l2_mean_roi_p95",
        "ccm_m_dist_fro_mean",
        "ccm_m_dist_fro_p50",
        "ccm_m_dist_fro_p95",
        "ccm_b_norm_mean",
        "ccm_b_norm_p50",
        "ccm_b_norm_p95",
        "psnr_roi_ccm_only_mean",
        "psnr_roi_final_mean",
        "psnr_roi_gain_final_minus_ccm_only_mean",
        "psnr_roi_gain_final_minus_ccm_only_p50",
        "psnr_roi_gain_final_minus_ccm_only_p95",
        "rg_abs_err_p95_ccm_only",
        "rg_abs_err_p95_final",
        "rg_abs_err_p95_gain_final_minus_ccm_only",
        "rg_abs_err_gain_final_minus_ccm_only_mean",
        "g_guardrail_enabled_in_model",
        "g_guardrail_applied_frac_mean",
        "g_guardrail_applied_frac_p95",
        "diagnosis_flag",
    ]

    _write_csv(args.output_main_csv.resolve(), main_rows, main_cols)
    _write_md(args.output_main_md.resolve(), main_rows, main_cols)
    _write_csv(args.output_diagnosis_csv.resolve(), diag_rows, diag_cols)
    _write_md(args.output_diagnosis_md.resolve(), diag_rows, diag_cols)

    print(f"[INFO] main table: {args.output_main_csv.resolve()}")
    print(f"[INFO] main markdown: {args.output_main_md.resolve()}")
    print(f"[INFO] diagnosis table: {args.output_diagnosis_csv.resolve()}")
    print(f"[INFO] diagnosis markdown: {args.output_diagnosis_md.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
