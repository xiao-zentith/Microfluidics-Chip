#!/usr/bin/env python3
"""
Stage2 NPZ identity/refcopy scanner with affine-copy red flags.

Outputs:
  - npz_identity_scan.csv
  - npz_identity_scan.json
  - npz_identity_top50_tl.csv
  - npz_identity_top50_refcopy.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


TRACE_KEYS = [
    "trace_chip_id",
    "trace_sample_id",
    "trace_aug_parent_sample_id",
    "trace_aug_variant_id",
    "trace_is_augmented",
]


@dataclass
class IdentityScanResult:
    npz_path: str
    n_samples: int
    diff_tl_max_abs: np.ndarray
    diff_tl_mse: np.ndarray
    diff_rl_min_mse: np.ndarray
    mse_affine_min: np.ndarray
    affine_best_slice: np.ndarray
    affine_a: np.ndarray
    affine_b: np.ndarray
    traces: Dict[str, np.ndarray]


def _normalize_float01(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.size == 0:
        return x
    max_v = float(np.nanmax(x))
    if np.isfinite(max_v) and max_v > 1.5:
        x = x / 255.0
    return np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)


def _bgr3_to_rgb3_batch(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 4 or int(arr.shape[-1]) != 3:
        raise RuntimeError(f"Expected (N,H,W,3), got {arr.shape}")
    return arr[:, :, :, ::-1].copy()


def _bgr9_to_rgb9_stack_batch(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 4 or int(arr.shape[-1]) != 9:
        raise RuntimeError(f"Expected (N,H,W,9), got {arr.shape}")
    return np.concatenate(
        [
            arr[:, :, :, 2::-1],   # blank: BGR->RGB
            arr[:, :, :, 5:2:-1],  # ref2:  BGR->RGB
            arr[:, :, :, 8:5:-1],  # ref1:  BGR->RGB
        ],
        axis=3,
    ).copy()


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


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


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


def _to_gray_bt601(img_hwc3: np.ndarray) -> np.ndarray:
    # Fixed conversion path for reproducibility.
    # img is float32 in [0,1], shape (H,W,3).
    rgb = np.asarray(img_hwc3, dtype=np.float32)
    return (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32, copy=False)


def _affine_fit_residual_mse(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    # Closed-form least squares for y ~= a*x + b.
    xv = np.asarray(x, dtype=np.float64).reshape(-1)
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    if xv.size == 0 or yv.size == 0 or xv.size != yv.size:
        return float("nan"), float("nan"), float("nan")

    mx = float(np.mean(xv))
    my = float(np.mean(yv))
    vx = float(np.mean((xv - mx) ** 2))
    if vx <= 1e-12:
        a = 0.0
        b = my
    else:
        cov = float(np.mean((xv - mx) * (yv - my)))
        a = cov / vx
        b = my - a * mx

    pred = a * xv + b
    mse = float(np.mean((pred - yv) ** 2))
    return mse, a, b


def _build_rows(scan: IdentityScanResult) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    n = int(scan.n_samples)
    for i in range(n):
        row = {
            "npz_path": scan.npz_path,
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
                val = arr[i]
                if tk in ("trace_aug_variant_id", "trace_is_augmented"):
                    try:
                        row[tk] = int(val)
                    except Exception:
                        row[tk] = -1
                else:
                    row[tk] = str(val)
        out.append(row)
    return out


def compute_identity_scan(npz_path: Path, topk_affine: int = 200) -> IdentityScanResult:
    payload = np.load(npz_path.resolve(), allow_pickle=True)
    for k in ("target_in", "ref_in", "labels"):
        if k not in payload.files:
            raise RuntimeError(f"Missing key in {npz_path}: {k}")

    # Stage2 NPZ stores cv2-native BGR channels; scan metrics are defined in RGB space.
    target = _bgr3_to_rgb3_batch(_normalize_float01(payload["target_in"]))
    ref = _bgr9_to_rgb9_stack_batch(_normalize_float01(payload["ref_in"]))
    label = _bgr3_to_rgb3_batch(_normalize_float01(payload["labels"]))

    if target.ndim != 4 or ref.ndim != 4 or label.ndim != 4:
        raise RuntimeError(f"Invalid dims in {npz_path}: target={target.shape}, ref={ref.shape}, label={label.shape}")
    if target.shape != label.shape:
        raise RuntimeError(f"target/labels shape mismatch in {npz_path}: {target.shape} vs {label.shape}")
    if ref.shape[0] != target.shape[0] or ref.shape[1:3] != target.shape[1:3] or ref.shape[3] != 9:
        raise RuntimeError(f"ref shape mismatch in {npz_path}: ref={ref.shape}, target={target.shape}")

    n = int(target.shape[0])

    # target vs label identity checks
    diff_tl = np.abs(target - label)
    diff_tl_max_abs = diff_tl.reshape(n, -1).max(axis=1).astype(np.float32)
    diff_tl_mse = ((target - label) ** 2).reshape(n, -1).mean(axis=1).astype(np.float32)

    # min mse among the three ref slices against label
    mse_r0 = ((ref[:, :, :, 0:3] - label) ** 2).reshape(n, -1).mean(axis=1)
    mse_r1 = ((ref[:, :, :, 3:6] - label) ** 2).reshape(n, -1).mean(axis=1)
    mse_r2 = ((ref[:, :, :, 6:9] - label) ** 2).reshape(n, -1).mean(axis=1)
    diff_rl_min_mse = np.minimum(np.minimum(mse_r0, mse_r1), mse_r2).astype(np.float32)

    # Affine-copy red-flag values are computed on top-k refcopy suspects.
    k = int(max(0, topk_affine))
    if k > n:
        k = n
    suspect_idx = np.argsort(diff_rl_min_mse)[:k]

    mse_affine_min = np.full((n,), np.nan, dtype=np.float32)
    affine_best_slice = np.full((n,), -1, dtype=np.int32)
    affine_a = np.full((n,), np.nan, dtype=np.float32)
    affine_b = np.full((n,), np.nan, dtype=np.float32)

    for i in suspect_idx.tolist():
        g = _to_gray_bt601(label[i])
        best_mse = float("inf")
        best_sid = -1
        best_a = float("nan")
        best_b = float("nan")
        for sid, sl in enumerate((ref[i, :, :, 0:3], ref[i, :, :, 3:6], ref[i, :, :, 6:9])):
            x = _to_gray_bt601(sl)
            mse, a, b = _affine_fit_residual_mse(x, g)
            if np.isfinite(mse) and mse < best_mse:
                best_mse = mse
                best_sid = int(sid)
                best_a = float(a)
                best_b = float(b)
        if np.isfinite(best_mse):
            mse_affine_min[i] = float(best_mse)
            affine_best_slice[i] = int(best_sid)
            affine_a[i] = float(best_a)
            affine_b[i] = float(best_b)

    traces: Dict[str, np.ndarray] = {}
    for tk in TRACE_KEYS:
        if tk in payload.files:
            traces[tk] = np.asarray(payload[tk])
        else:
            if tk in ("trace_aug_variant_id", "trace_is_augmented"):
                traces[tk] = np.zeros((n,), dtype=np.int32)
            else:
                traces[tk] = np.asarray([""] * n, dtype=object)

    return IdentityScanResult(
        npz_path=str(npz_path.resolve()),
        n_samples=n,
        diff_tl_max_abs=diff_tl_max_abs,
        diff_tl_mse=diff_tl_mse,
        diff_rl_min_mse=diff_rl_min_mse,
        mse_affine_min=mse_affine_min,
        affine_best_slice=affine_best_slice,
        affine_a=affine_a,
        affine_b=affine_b,
        traces=traces,
    )


def summarize_identity_scan(
    scan: IdentityScanResult,
    identity_thr: float = 1e-6,
    tau_refcopy: float = 1e-4,
) -> Dict[str, Any]:
    near_zero = scan.diff_tl_max_abs < float(identity_thr)
    refcopy = scan.diff_rl_min_mse < float(tau_refcopy)
    return {
        "npz_path": scan.npz_path,
        "n_samples": int(scan.n_samples),
        "identity_threshold": float(identity_thr),
        "tau_refcopy": float(tau_refcopy),
        "near_zero_count": int(np.sum(near_zero)),
        "near_zero_ratio": float(np.mean(near_zero.astype(np.float32))) if scan.n_samples > 0 else 0.0,
        "refcopy_count": int(np.sum(refcopy)),
        "refcopy_ratio": float(np.mean(refcopy.astype(np.float32))) if scan.n_samples > 0 else 0.0,
        "diff_tl_max_abs": _stats_quantiles(scan.diff_tl_max_abs),
        "diff_tl_mse": _stats_quantiles(scan.diff_tl_mse),
        "diff_rl_min_mse": _stats_quantiles(scan.diff_rl_min_mse),
        "mse_affine_min_scanned_topk": _stats_quantiles(scan.mse_affine_min[np.isfinite(scan.mse_affine_min)]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Stage2 NPZ identity/refcopy risks.")
    parser.add_argument("--npz", type=Path, action="append", required=True, help="NPZ path, can be repeated")
    parser.add_argument("--topk-affine", type=int, default=200, help="Compute affine-copy residual on top-k refcopy suspects")
    parser.add_argument("--identity-thr", type=float, default=1e-6)
    parser.add_argument("--tau-refcopy", type=float, default=1e-4, help="Used for summary counts only")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    scans: List[IdentityScanResult] = []
    all_rows: List[Dict[str, Any]] = []
    per_npz_summary: List[Dict[str, Any]] = []

    for p in args.npz:
        scan = compute_identity_scan(p, topk_affine=int(args.topk_affine))
        scans.append(scan)
        rows = _build_rows(scan)
        all_rows.extend(rows)
        per_npz_summary.append(
            summarize_identity_scan(
                scan=scan,
                identity_thr=float(args.identity_thr),
                tau_refcopy=float(args.tau_refcopy),
            )
        )

    # Global rows and tops
    scan_csv = out_dir / "npz_identity_scan.csv"
    _write_csv(scan_csv, all_rows)

    rows_tl = sorted(all_rows, key=lambda r: float(r.get("diff_tl_max_abs", float("inf"))))[:50]
    rows_ref = sorted(all_rows, key=lambda r: float(r.get("diff_rl_min_mse", float("inf"))))[:50]
    _write_csv(out_dir / "npz_identity_top50_tl.csv", rows_tl)
    _write_csv(out_dir / "npz_identity_top50_refcopy.csv", rows_ref)

    if all_rows:
        global_diff_tl = np.asarray([float(r["diff_tl_max_abs"]) for r in all_rows], dtype=np.float32)
        global_diff_tlmse = np.asarray([float(r["diff_tl_mse"]) for r in all_rows], dtype=np.float32)
        global_diff_rl = np.asarray([float(r["diff_rl_min_mse"]) for r in all_rows], dtype=np.float32)
        global_aff = np.asarray(
            [
                float(r["mse_affine_min"])
                for r in all_rows
                if np.isfinite(float(r.get("mse_affine_min", float("nan"))))
            ],
            dtype=np.float32,
        )
        global_summary = {
            "n_rows_total": int(len(all_rows)),
            "identity_threshold": float(args.identity_thr),
            "tau_refcopy_summary": float(args.tau_refcopy),
            "near_zero_count": int(np.sum(global_diff_tl < float(args.identity_thr))),
            "near_zero_ratio": float(np.mean((global_diff_tl < float(args.identity_thr)).astype(np.float32))),
            "refcopy_count": int(np.sum(global_diff_rl < float(args.tau_refcopy))),
            "refcopy_ratio": float(np.mean((global_diff_rl < float(args.tau_refcopy)).astype(np.float32))),
            "diff_tl_max_abs": _stats_quantiles(global_diff_tl),
            "diff_tl_mse": _stats_quantiles(global_diff_tlmse),
            "diff_rl_min_mse": _stats_quantiles(global_diff_rl),
            "mse_affine_min_scanned_topk": _stats_quantiles(global_aff),
        }
    else:
        global_summary = {
            "n_rows_total": 0,
            "identity_threshold": float(args.identity_thr),
            "tau_refcopy_summary": float(args.tau_refcopy),
            "near_zero_count": 0,
            "near_zero_ratio": 0.0,
            "refcopy_count": 0,
            "refcopy_ratio": 0.0,
            "diff_tl_max_abs": _stats_quantiles(np.asarray([], dtype=np.float32)),
            "diff_tl_mse": _stats_quantiles(np.asarray([], dtype=np.float32)),
            "diff_rl_min_mse": _stats_quantiles(np.asarray([], dtype=np.float32)),
            "mse_affine_min_scanned_topk": _stats_quantiles(np.asarray([], dtype=np.float32)),
        }

    payload = {
        "out_dir": str(out_dir),
        "identity_threshold": float(args.identity_thr),
        "tau_refcopy_summary": float(args.tau_refcopy),
        "topk_affine": int(args.topk_affine),
        "global": global_summary,
        "per_npz": per_npz_summary,
        "files": {
            "npz_identity_scan_csv": str(scan_csv),
            "npz_identity_scan_json": str(out_dir / "npz_identity_scan.json"),
            "npz_identity_top50_tl_csv": str(out_dir / "npz_identity_top50_tl.csv"),
            "npz_identity_top50_refcopy_csv": str(out_dir / "npz_identity_top50_refcopy.csv"),
        },
    }
    _write_json(out_dir / "npz_identity_scan.json", payload)

    print(f"[INFO] scan csv: {scan_csv}")
    print(f"[INFO] summary json: {out_dir / 'npz_identity_scan.json'}")
    print(f"[INFO] near_zero_count={global_summary['near_zero_count']} refcopy_count={global_summary['refcopy_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
