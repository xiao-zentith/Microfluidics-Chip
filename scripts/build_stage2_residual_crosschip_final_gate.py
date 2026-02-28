#!/usr/bin/env python3
"""
Build Residual cross-chip final-gate decision tables.

This script is intentionally strict about audit comparability:
- audit row is aligned to best_epoch via nearest <= best (fallback: nearest >= best)
- pool metric must come from farthest pool mode to be comparable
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


def _f(v: Any, default: float = float("nan")) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _safe_name(s: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_./:-]+", "_", s).strip("_")


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_per_sample_p50(path: Path) -> float:
    if not path.exists():
        return float("nan")
    vals: List[float] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        if not r.fieldnames or "RG_abs_err_valid" not in r.fieldnames:
            return float("nan")
        for row in r:
            vals.append(_f(row.get("RG_abs_err_valid", float("nan"))))
    x = np.asarray(vals, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 50)) if x.size > 0 else float("nan")


def _load_audit_trends(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rec = dict(row)
            rec["epoch"] = int(_f(rec.get("epoch", -1), -1))
            rows.append(rec)
    return rows


def _load_audit_metrics(path: Path) -> Dict[int, Dict[str, Any]]:
    idx: Dict[int, Dict[str, Any]] = {}
    if not path.exists():
        return idx
    for line in path.read_text(encoding="utf-8").splitlines():
        t = line.strip()
        if not t:
            continue
        try:
            d = json.loads(t)
            ep = int(d.get("epoch", -1))
            if ep > 0:
                idx[ep] = d
        except Exception:
            continue
    return idx


def _pick_audit_row(rows: List[Dict[str, Any]], best_epoch: Optional[int]) -> Tuple[Optional[Dict[str, Any]], str]:
    if not rows:
        return None, "NO_AUDIT"
    if best_epoch is None:
        return rows[-1], "NO_BEST_USE_LAST"
    le = [r for r in rows if int(r.get("epoch", -1)) <= int(best_epoch)]
    if le:
        le.sort(key=lambda x: int(x["epoch"]))
        return le[-1], "LE_BEST"
    ge = sorted(rows, key=lambda x: int(x["epoch"]))
    return ge[0], "GE_ONLY"


def _infer_chip_id(run_cfg: Dict[str, Any], run_dir: Path) -> str:
    val_npz = str(run_cfg.get("paths", {}).get("val_npz", "") or "")
    m = re.search(r"val_chip(\d+)", val_npz)
    if m:
        return f"chip{m.group(1)}"
    m2 = re.search(r"chip(\d+)", run_dir.name)
    if m2:
        return f"chip{m2.group(1)}"
    return "unknown"


def _candidate_id(ratio_mode: str, lambda_ratio: float, lambda_rgmean: float, lambda_delta: float) -> str:
    if ratio_mode == "pixel" and math.isclose(lambda_ratio, 0.01, rel_tol=0, abs_tol=1e-8):
        if math.isclose(lambda_delta, 0.01, rel_tol=0, abs_tol=1e-8):
            return "A"
        if math.isclose(lambda_delta, 0.02, rel_tol=0, abs_tol=1e-8):
            return "B"
    if (
        ratio_mode == "roi_mean"
        and math.isclose(lambda_rgmean, 0.02, rel_tol=0, abs_tol=1e-8)
        and math.isclose(lambda_delta, 0.01, rel_tol=0, abs_tol=1e-8)
    ):
        return "C"
    return "OTHER"


def _health(
    *,
    has_audit: bool,
    pool_mode_ok: bool,
    delta_farthest: float,
    delta_pool: float,
    farthest_warn_thr: float,
    pool_warn_thr: float,
) -> Tuple[str, str]:
    if not has_audit:
        return "FAIL", "NO_AUDIT"
    if not pool_mode_ok:
        return "FAIL", "POOL_NOT_FARTHEST"
    if not (np.isfinite(delta_farthest) and np.isfinite(delta_pool)):
        return "FAIL", "MISSING_DELTA_FIELDS"
    weak_f = delta_farthest < farthest_warn_thr
    weak_p = delta_pool < pool_warn_thr
    if weak_f or weak_p:
        reasons = []
        if weak_f:
            reasons.append("FARTHEST_WEAK")
        if weak_p:
            reasons.append("POOL_WEAK")
        return "WARN", ";".join(reasons)
    return "PASS", "OK"


def _build_row(
    run_dir: Path,
    rg2conc_map: Dict[Tuple[str, str], Dict[str, str]],
    rg2conc_by_tag: Dict[str, Dict[str, str]],
    farthest_warn_thr: float,
    pool_warn_thr: float,
) -> Dict[str, Any]:
    run_cfg_path = run_dir / "run_config.json"
    metrics_path = run_dir / "metrics_history.json"
    summary_path = run_dir / "eval" / "roi_metrics_summary.json"
    per_sample_path = run_dir / "eval" / "roi_metrics_per_sample.csv"
    trends_path = run_dir / "audit_trends.csv"
    audit_metrics_path = run_dir / "audit_metrics.jsonl"

    if not run_cfg_path.exists():
        raise FileNotFoundError(f"Missing run_config.json: {run_cfg_path}")
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing eval summary: {summary_path}")

    cfg = _read_json(run_cfg_path)
    summary = _read_json(summary_path)
    mh = _read_json(metrics_path) if metrics_path.exists() else {}

    loss_cfg = cfg.get("loss", {})
    ratio_mode = str(loss_cfg.get("ratio_mode", "") or "")
    lambda_ratio = _f(loss_cfg.get("lambda_ratio_effective", float("nan")))
    lambda_rgmean = _f(loss_cfg.get("lambda_rgmean_effective", float("nan")))
    lambda_delta = _f(loss_cfg.get("lambda_delta_effective", float("nan")))

    chip_id = _infer_chip_id(cfg, run_dir)
    run_tag = run_dir.name
    best_epoch = int(mh.get("best_epoch", -1)) if mh.get("best_epoch", None) is not None else None

    rg_p95 = _f(summary.get("rg_focus_metrics", {}).get("RG_abs_err_p95_valid", float("nan")))
    rg_p50 = _read_per_sample_p50(per_sample_path)
    roi_psnr_after = _f(summary.get("metrics", {}).get("psnr_roi_after", {}).get("mean", float("nan")))

    dnh = summary.get("do_no_harm", {})
    frac_lt0 = _f(dnh.get("frac_psnr_delta_lt_0", float("nan")))
    frac_lt5 = _f(dnh.get("frac_psnr_delta_lt_5", float("nan")))
    p5 = _f(dnh.get("psnr_delta_p5", float("nan")))
    pmin = _f(dnh.get("psnr_delta_min", float("nan")))
    pmed = _f(dnh.get("psnr_delta_median", float("nan")))
    frac_gt0 = _f(dnh.get("frac_psnr_delta_gt_0", float("nan")))
    delta_abs = dnh.get("delta_abs_mean_roi", float("nan"))
    if isinstance(delta_abs, dict):
        delta_abs = _f(delta_abs.get("mean", float("nan")))
    else:
        delta_abs = _f(delta_abs)

    audit_rows = _load_audit_trends(trends_path)
    pick, align_rule = _pick_audit_row(audit_rows, best_epoch)
    metrics_idx = _load_audit_metrics(audit_metrics_path)
    has_audit = pick is not None

    delta_farthest = float("nan")
    delta_pool = float("nan")
    delta_signal = float("nan")
    delta_ref0 = float("nan")
    pool_req = ""
    pool_exec = ""
    pool_strategy = ""
    if pick is not None:
        ep = int(pick.get("epoch", -1))
        delta_farthest = _f(pick.get("delta_shuffle_farthest", float("nan")))
        delta_pool = _f(pick.get("delta_shuffle_pool", float("nan")))
        delta_signal = _f(pick.get("delta_signal_zero", float("nan")))
        delta_ref0 = _f(pick.get("delta0", float("nan")))
        pool_strategy = str(pick.get("label_pool_sample_strategy", "") or "")

        rec = metrics_idx.get(ep, {})
        pool_req = str(rec.get("label_shuffle_pool_requested_mode", "") or "")
        pool_exec = str(rec.get("label_shuffle_pool_executed_mode", "") or "")
        if not pool_exec:
            pool_exec = str(pick.get("label_shuffle_pool_mode_tag", "") or "")

    pool_mode_ok = (
        (pool_exec == "cross_chip_pool_farthest")
        or (pool_exec == "cross_chip_pool" and pool_strategy == "farthest")
    )
    health_status, health_reason = _health(
        has_audit=has_audit,
        pool_mode_ok=pool_mode_ok,
        delta_farthest=delta_farthest,
        delta_pool=delta_pool,
        farthest_warn_thr=farthest_warn_thr,
        pool_warn_thr=pool_warn_thr,
    )

    candidate = _candidate_id(ratio_mode, lambda_ratio, lambda_rgmean, lambda_delta)
    row: Dict[str, Any] = {
        "chip_id": chip_id,
        "candidate_id": candidate,
        "model_family": "residual",
        "run_tag": run_tag,
        "ratio_mode": ratio_mode,
        "lambda_ratio": lambda_ratio,
        "lambda_rgmean": lambda_rgmean,
        "lambda_delta": lambda_delta,
        "best_epoch": best_epoch if best_epoch is not None else "",
        "audit_align_rule": align_rule,
        "roi_psnr_after": roi_psnr_after,
        "RG_abs_err_p95_valid": rg_p95,
        "RG_abs_err_p50_valid": rg_p50,
        "frac_psnr_delta_lt_0": frac_lt0,
        "frac_psnr_delta_lt_5": frac_lt5,
        "psnr_delta_p5": p5,
        "psnr_delta_min": pmin,
        "psnr_delta_median": pmed,
        "frac_psnr_delta_gt_0": frac_gt0,
        "delta_abs_mean_roi": delta_abs,
        "delta_farthest": delta_farthest,
        "delta_pool_farthest": delta_pool,
        "delta_signal_zero": delta_signal,
        "delta_ref0": delta_ref0,
        "pool_requested_mode": pool_req,
        "pool_executed_mode": pool_exec,
        "pool_executed_strategy": pool_strategy,
        "health_status": health_status,
        "health_reason": health_reason,
        "source_eval_path": str(summary_path.resolve()),
    }

    rg_hit = rg2conc_map.get((str(row["model_family"]), str(row["run_tag"])))
    if rg_hit is None:
        rg_hit = rg2conc_by_tag.get(str(row["run_tag"]))
    if rg_hit is not None:
        for k in ("AE_p95", "RE_p95", "PassRate@5%", "PassRate@10%"):
            if k in rg_hit and str(rg_hit[k]).strip() != "":
                row[k] = rg_hit[k]
    return row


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
        vals: List[str] = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                vals.append("nan" if math.isnan(v) else f"{v:.6g}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_rg2conc_summary(path: Optional[Path]) -> Tuple[Dict[Tuple[str, str], Dict[str, str]], Dict[str, Dict[str, str]]]:
    out: Dict[Tuple[str, str], Dict[str, str]] = {}
    by_tag: Dict[str, Dict[str, str]] = {}
    if path is None or (not path.exists()):
        return out, by_tag
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            mf = str(row.get("model_family", "") or "").strip()
            tag = str(row.get("run_tag", "") or "").strip()
            if mf and tag:
                out[(mf, tag)] = row
            if tag:
                by_tag[tag] = row
    return out, by_tag


def _worstcase(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_cand: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        c = str(r.get("candidate_id", "OTHER"))
        by_cand.setdefault(c, []).append(r)

    out: List[Dict[str, Any]] = []
    for cand, cand_rows in sorted(by_cand.items()):
        rg = [_f(x.get("RG_abs_err_p95_valid", float("nan"))) for x in cand_rows]
        p5 = [_f(x.get("psnr_delta_p5", float("nan"))) for x in cand_rows]
        pmin = [_f(x.get("psnr_delta_min", float("nan"))) for x in cand_rows]
        flt0 = [_f(x.get("frac_psnr_delta_lt_0", float("nan"))) for x in cand_rows]
        pass_health = sum(1 for x in cand_rows if str(x.get("health_status", "")) == "PASS")
        out.append(
            {
                "candidate_id": cand,
                "num_chips_evaluated": len(cand_rows),
                "num_chips_pass_health": pass_health,
                "worst_RG_p95": float(np.nanmax(rg)) if len(rg) else float("nan"),
                "worst_psnr_delta_p5": float(np.nanmin(p5)) if len(p5) else float("nan"),
                "worst_psnr_delta_min": float(np.nanmin(pmin)) if len(pmin) else float("nan"),
                "worst_frac_lt0": float(np.nanmax(flt0)) if len(flt0) else float("nan"),
            }
        )
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Build residual cross-chip final gate tables.")
    p.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    p.add_argument("--rg2conc-summary", type=Path, default=None)
    p.add_argument("--output-main-csv", type=Path, required=True)
    p.add_argument("--output-main-md", type=Path, required=True)
    p.add_argument("--output-all-csv", type=Path, required=True)
    p.add_argument("--output-worst-csv", type=Path, required=True)
    p.add_argument("--farthest-warn-thr", type=float, default=2.5)
    p.add_argument("--pool-warn-thr", type=float, default=8.0)
    args = p.parse_args()

    rg2conc_map, rg2conc_by_tag = _load_rg2conc_summary(args.rg2conc_summary.resolve() if args.rg2conc_summary else None)
    rows = [
        _build_row(
            rd.resolve(),
            rg2conc_map=rg2conc_map,
            rg2conc_by_tag=rg2conc_by_tag,
            farthest_warn_thr=float(args.farthest_warn_thr),
            pool_warn_thr=float(args.pool_warn_thr),
        )
        for rd in args.run_dirs
    ]
    rows.sort(key=lambda r: (str(r.get("candidate_id", "")), str(r.get("chip_id", "")), str(r.get("run_tag", ""))))

    cols = [
        "chip_id",
        "candidate_id",
        "model_family",
        "run_tag",
        "ratio_mode",
        "lambda_ratio",
        "lambda_rgmean",
        "lambda_delta",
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
        "AE_p95",
        "RE_p95",
        "PassRate@5%",
        "PassRate@10%",
        "health_status",
        "health_reason",
        "source_eval_path",
    ]

    _write_csv(args.output_all_csv.resolve(), rows, cols)

    main_rows = [r for r in rows if str(r.get("health_status", "")) == "PASS"]
    _write_csv(args.output_main_csv.resolve(), main_rows, cols)
    _write_md(args.output_main_md.resolve(), main_rows, cols)

    worst_rows = _worstcase(rows)
    worst_cols = [
        "candidate_id",
        "num_chips_pass_health",
        "num_chips_evaluated",
        "worst_RG_p95",
        "worst_psnr_delta_p5",
        "worst_psnr_delta_min",
        "worst_frac_lt0",
    ]
    _write_csv(args.output_worst_csv.resolve(), worst_rows, worst_cols)

    print(f"[INFO] wrote {args.output_main_csv.resolve()}")
    print(f"[INFO] wrote {args.output_main_md.resolve()}")
    print(f"[INFO] wrote {args.output_all_csv.resolve()}")
    print(f"[INFO] wrote {args.output_worst_csv.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
