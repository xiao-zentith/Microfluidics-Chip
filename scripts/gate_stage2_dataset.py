#!/usr/bin/env python3
"""
Hard gate for Stage2 NPZ leakage risks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from audit_npz_identity_scan import (
    TRACE_KEYS,
    _write_json,
    compute_identity_scan,
)


def _parse_tau_refcopy(spec: str, diff_rl_min_mse: np.ndarray) -> Tuple[str, float]:
    raw = str(spec).strip().lower()
    arr = np.asarray(diff_rl_min_mse, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if raw.startswith("auto:p"):
        q_text = raw.split("auto:p", 1)[1].strip()
        try:
            q = float(q_text)
        except Exception as exc:
            raise ValueError(f"Invalid --tau-refcopy {spec}: {exc}") from exc
        if not (0.0 <= q <= 100.0):
            raise ValueError(f"Invalid --tau-refcopy percentile: {q}")
        if arr.size == 0:
            return f"auto:p{q:g}", float("nan")
        return f"auto:p{q:g}", float(np.percentile(arr, q))
    try:
        return "fixed", float(raw)
    except Exception as exc:
        raise ValueError(f"Invalid --tau-refcopy {spec}: {exc}") from exc


def _stats_quantiles(values: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "p0": float("nan"),
            "p1": float("nan"),
            "p5": float("nan"),
            "p50": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
            "max": float("nan"),
        }
    return {
        "p0": float(np.percentile(arr, 0)),
        "p1": float(np.percentile(arr, 1)),
        "p5": float(np.percentile(arr, 5)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def _value_percentile(values: np.ndarray, value: float) -> float | None:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0 or (not np.isfinite(value)):
        return None
    return float(np.mean(arr <= float(value)) * 100.0)


def _scan_rows(scan: Any) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    n = int(scan.n_samples)
    for i in range(n):
        row = {
            "index": int(i),
            "diff_tl_max_abs": float(scan.diff_tl_max_abs[i]),
            "diff_tl_mse": float(scan.diff_tl_mse[i]),
            "diff_rl_min_mse": float(scan.diff_rl_min_mse[i]),
            "mse_affine_min": float(scan.mse_affine_min[i]) if np.isfinite(scan.mse_affine_min[i]) else float("nan"),
            "affine_best_slice": int(scan.affine_best_slice[i]),
            "affine_a": float(scan.affine_a[i]) if np.isfinite(scan.affine_a[i]) else float("nan"),
            "affine_b": float(scan.affine_b[i]) if np.isfinite(scan.affine_b[i]) else float("nan"),
        }
        for tk in TRACE_KEYS:
            arr = scan.traces.get(tk)
            if arr is None or i >= arr.shape[0]:
                row[tk] = ""
            else:
                v = arr[i]
                if tk in ("trace_aug_variant_id", "trace_is_augmented"):
                    try:
                        row[tk] = int(v)
                    except Exception:
                        row[tk] = -1
                else:
                    row[tk] = str(v)
        rows.append(row)
    return rows


def _pick_top(rows: List[Dict[str, Any]], key: str, k: int = 50) -> List[Dict[str, Any]]:
    return sorted(rows, key=lambda r: float(r.get(key, float("inf"))))[: int(max(1, k))]


def main() -> int:
    parser = argparse.ArgumentParser(description="Hard gate Stage2 NPZ leakage risks.")
    parser.add_argument("--npz", type=Path, action="append", required=True, help="NPZ path, can be repeated")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--identity-thr", type=float, default=1e-6)
    parser.add_argument("--allow-identity-count", type=int, default=0)
    parser.add_argument(
        "--tau-refcopy",
        type=str,
        default="1e-4",
        help="Fixed float or auto:pX (e.g., auto:p1)",
    )
    parser.add_argument("--allow-refcopy-count", type=int, default=0)
    parser.add_argument(
        "--tau-affine-refcopy",
        type=float,
        default=None,
        help="Optional affine residual threshold",
    )
    parser.add_argument("--allow-affine-count", type=int, default=0)
    parser.add_argument("--fail-on-affine-refcopy", action="store_true", default=False)
    parser.add_argument("--topk-affine", type=int, default=200)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_results: List[Dict[str, Any]] = []
    failures: List[str] = []
    suggestions: List[str] = []

    for p in args.npz:
        scan = compute_identity_scan(npz_path=p, topk_affine=int(args.topk_affine))
        rows = _scan_rows(scan)
        tau_source, tau_value = _parse_tau_refcopy(args.tau_refcopy, scan.diff_rl_min_mse)
        diff_rl_q = _stats_quantiles(scan.diff_rl_min_mse)
        tau_pct = _value_percentile(scan.diff_rl_min_mse, float(tau_value))

        near_zero_mask = scan.diff_tl_max_abs < float(args.identity_thr)
        refcopy_mask = scan.diff_rl_min_mse < float(tau_value) if np.isfinite(tau_value) else np.zeros_like(scan.diff_rl_min_mse, dtype=bool)

        near_zero_count = int(np.sum(near_zero_mask))
        refcopy_count = int(np.sum(refcopy_mask))

        affine_finite_mask = np.isfinite(scan.mse_affine_min)
        if args.tau_affine_refcopy is None:
            # Report-only mode: no threshold-based fail count by default.
            affine_mask = np.zeros_like(affine_finite_mask, dtype=bool)
        else:
            affine_mask = affine_finite_mask & (scan.mse_affine_min < float(args.tau_affine_refcopy))
        affine_count = int(np.sum(affine_mask))
        affine_rows_all = [r for r, m in zip(rows, affine_finite_mask.tolist()) if bool(m)]

        npz_res = {
            "npz_path": str(p.resolve()),
            "n_samples": int(scan.n_samples),
            "identity_threshold": float(args.identity_thr),
            "allow_identity_count": int(args.allow_identity_count),
            "near_zero_count": int(near_zero_count),
            "near_zero_ratio": float(np.mean(near_zero_mask.astype(np.float32))) if scan.n_samples > 0 else 0.0,
            "tau_refcopy_input": str(args.tau_refcopy),
            "tau_refcopy_source": str(tau_source),
            "tau_refcopy_value_used": (float(tau_value) if np.isfinite(tau_value) else None),
            "tau_refcopy_percentile": (None if tau_pct is None else float(tau_pct)),
            "diff_rl_min_mse_quantiles": diff_rl_q,
            "allow_refcopy_count": int(args.allow_refcopy_count),
            "refcopy_count": int(refcopy_count),
            "refcopy_ratio": float(np.mean(refcopy_mask.astype(np.float32))) if scan.n_samples > 0 else 0.0,
            "tau_affine_refcopy": (None if args.tau_affine_refcopy is None else float(args.tau_affine_refcopy)),
            "allow_affine_count": int(args.allow_affine_count),
            "fail_on_affine_refcopy": bool(args.fail_on_affine_refcopy),
            "affine_refcopy_count": int(affine_count),
            "identity_top_suspects": _pick_top([r for r, m in zip(rows, near_zero_mask.tolist()) if bool(m)], "diff_tl_max_abs", k=50),
            "refcopy_top_suspects": _pick_top([r for r, m in zip(rows, refcopy_mask.tolist()) if bool(m)], "diff_rl_min_mse", k=50),
            "affine_refcopy_top_suspects": _pick_top([r for r, m in zip(rows, affine_mask.tolist()) if bool(m)], "mse_affine_min", k=50),
            "affine_top_suspects_report_only": _pick_top(affine_rows_all, "mse_affine_min", k=50),
        }
        npz_results.append(npz_res)

        print(
            "[INFO] "
            f"{p.resolve()} diff_rl_min_mse quantiles: "
            f"p0={diff_rl_q['p0']:.6e} p1={diff_rl_q['p1']:.6e} "
            f"p5={diff_rl_q['p5']:.6e} p50={diff_rl_q['p50']:.6e} "
            f"p95={diff_rl_q['p95']:.6e} p99={diff_rl_q['p99']:.6e} max={diff_rl_q['max']:.6e}; "
            f"tau({tau_source})={tau_value:.6e} percentile="
            f"{('nan' if tau_pct is None else f'{tau_pct:.2f}')}"
        )

        if near_zero_count > int(args.allow_identity_count):
            failures.append(
                f"{p.resolve()}: near_zero_count={near_zero_count} > allow_identity_count={int(args.allow_identity_count)}"
            )
        if refcopy_count > int(args.allow_refcopy_count):
            failures.append(
                f"{p.resolve()}: refcopy_count={refcopy_count} > allow_refcopy_count={int(args.allow_refcopy_count)} "
                f"(tau_refcopy={tau_value})"
            )
        if bool(args.fail_on_affine_refcopy) and (affine_count > int(args.allow_affine_count)):
            failures.append(
                f"{p.resolve()}: affine_refcopy_count={affine_count} > allow_affine_count={int(args.allow_affine_count)} "
                f"(tau_affine_refcopy={args.tau_affine_refcopy})"
            )

    if failures:
        suggestions.extend(
            [
                "检查 prepare_training_data.py 的 dirty 枚举是否允许了 gt/clean 文件进入 dirty 流。",
                "启用 strict dirty==gt 数值护栏并查看 dirty_equals_gt 计数。",
                "检查 split 与 trace 字段，确认没有跨流混入。",
            ]
        )

    payload = {
        "out_dir": str(out_dir),
        "status": ("PASS" if not failures else "FAIL"),
        "hard_fail": bool(len(failures) > 0),
        "failures": failures,
        "suggestions": suggestions,
        "npz_results": npz_results,
    }

    out_path = out_dir / "gate_result.json"
    _write_json(out_path, payload)
    print(f"[INFO] gate_result: {out_path}")
    if failures:
        print("[ERROR] dataset gate failed")
        for f in failures:
            print(f"[ERROR] {f}")
        return 1
    print("[INFO] dataset gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
