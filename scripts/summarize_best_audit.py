#!/usr/bin/env python3
"""Summarize audit metrics aligned to best_epoch.

Primary rule:
  - Use nearest audit epoch <= best_epoch as the main conclusion row.
Diagnostic supplement:
  - Also report nearest audit epoch >= best_epoch.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


def _to_float(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return float("nan")


def _to_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except Exception:
        return int(default)


def _collect_runs(runs_root: Optional[Path], run_dirs: List[Path]) -> List[Path]:
    out: List[Path] = []
    for p in run_dirs:
        rp = p.resolve()
        if rp.exists() and rp.is_dir():
            out.append(rp)
    if runs_root is not None:
        rr = runs_root.resolve()
        if rr.exists():
            for d in sorted(rr.iterdir()):
                if not d.is_dir():
                    continue
                if (d / "metrics_history.json").exists() and (d / "audit_trends.csv").exists():
                    out.append(d.resolve())
    # stable unique
    uniq: List[Path] = []
    seen = set()
    for p in out:
        s = str(p)
        if s in seen:
            continue
        seen.add(s)
        uniq.append(p)
    return uniq


def _read_metrics_history(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    best_epoch = _to_int(data.get("best_epoch"), 0)
    best_psnr_roi = _to_float(data.get("best_psnr_roi"))
    if best_epoch <= 0:
        roi_hist = data.get("val_psnr_roi", [])
        if isinstance(roi_hist, list) and roi_hist:
            arr = [_to_float(x) for x in roi_hist]
            best_idx = max(range(len(arr)), key=lambda i: arr[i] if math.isfinite(arr[i]) else float("-inf"))
            best_epoch = int(best_idx + 1)
            best_psnr_roi = float(arr[best_idx])
    return {
        "best_epoch": int(best_epoch),
        "best_psnr_roi": float(best_psnr_roi),
        "stop_epoch": _to_int(data.get("stop_epoch"), _to_int(data.get("final_epoch"), 0)),
        "stop_reason": str(data.get("stop_reason", "unknown")),
    }


def _read_trends(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row2 = dict(row)
            row2["epoch"] = _to_int(row.get("epoch"), 0)
            rows.append(row2)
    return rows


def _pick_le_ge(rows: List[Dict[str, Any]], best_epoch: int) -> Dict[str, Optional[Dict[str, Any]]]:
    if best_epoch <= 0 or not rows:
        return {"le": None, "ge": None}
    le = None
    ge = None
    for r in rows:
        ep = _to_int(r.get("epoch"), 0)
        if ep <= best_epoch:
            if le is None or ep > _to_int(le.get("epoch"), 0):
                le = r
        if ep >= best_epoch:
            if ge is None or ep < _to_int(ge.get("epoch"), 0):
                ge = r
    return {"le": le, "ge": ge}


def _row_metrics(r: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if r is None:
        return {
            "epoch": float("nan"),
            "delta_shuffle_farthest": float("nan"),
            "delta_shuffle_pool": float("nan"),
            "delta_signal_zero": float("nan"),
            "delta_ref0": float("nan"),
            "flags": "NA",
        }
    return {
        "epoch": _to_int(r.get("epoch"), 0),
        "delta_shuffle_farthest": _to_float(r.get("delta_shuffle_farthest", r.get("delta_shuffle_strong"))),
        "delta_shuffle_pool": _to_float(r.get("delta_shuffle_pool")),
        "delta_signal_zero": _to_float(r.get("delta_signal_zero")),
        "delta_ref0": _to_float(r.get("delta0")),
        "flags": str(r.get("flags", "")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize audit metrics aligned to best_epoch.")
    parser.add_argument("--runs-root", type=Path, default=None, help="Root directory containing run subdirs.")
    parser.add_argument("--run-dirs", type=Path, nargs="*", default=[], help="Explicit run directories.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Output CSV path.")
    parser.add_argument("--output-json", type=Path, default=None, help="Output JSON path.")
    args = parser.parse_args()

    run_dirs = _collect_runs(args.runs_root, list(args.run_dirs))
    if not run_dirs:
        raise SystemExit("No run dirs found. Provide --runs-root or --run-dirs.")

    rows_out: List[Dict[str, Any]] = []
    for rd in run_dirs:
        mh = rd / "metrics_history.json"
        tr = rd / "audit_trends.csv"
        if not mh.exists() or not tr.exists():
            continue
        mh_info = _read_metrics_history(mh)
        trends = _read_trends(tr)
        picks = _pick_le_ge(trends, int(mh_info["best_epoch"]))
        le = _row_metrics(picks["le"])
        ge = _row_metrics(picks["ge"])
        best_epoch = int(mh_info["best_epoch"])
        row = {
            "run_dir": str(rd),
            "best_epoch": best_epoch,
            "best_psnr_roi": float(mh_info["best_psnr_roi"]),
            "stop_epoch": int(mh_info["stop_epoch"]),
            "stop_reason": str(mh_info["stop_reason"]),
            "audit_epoch_le_best": le["epoch"],
            "gap_le": (best_epoch - int(le["epoch"])) if math.isfinite(_to_float(le["epoch"])) else float("nan"),
            "audit_epoch_ge_best": ge["epoch"],
            "gap_ge": (int(ge["epoch"]) - best_epoch) if math.isfinite(_to_float(ge["epoch"])) else float("nan"),
            "delta_shuffle_farthest_le": float(le["delta_shuffle_farthest"]),
            "delta_shuffle_pool_le": float(le["delta_shuffle_pool"]),
            "delta_signal_zero_le": float(le["delta_signal_zero"]),
            "delta_ref0_le": float(le["delta_ref0"]),
            "flags_le": str(le["flags"]),
            "delta_shuffle_farthest_ge": float(ge["delta_shuffle_farthest"]),
            "delta_shuffle_pool_ge": float(ge["delta_shuffle_pool"]),
            "delta_signal_zero_ge": float(ge["delta_signal_zero"]),
            "delta_ref0_ge": float(ge["delta_ref0"]),
            "flags_ge": str(ge["flags"]),
            "primary_rule": "max_epoch_le_best",
        }
        rows_out.append(row)

    if not rows_out:
        raise SystemExit("No valid run outputs to summarize.")

    out_csv = args.output_csv
    if out_csv is None:
        if args.runs_root is not None:
            out_csv = args.runs_root.resolve() / "best_audit_summary.csv"
        else:
            out_csv = Path("runs/best_audit_summary.csv").resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        for row in rows_out:
            w.writerow(row)

    out_json = args.output_json
    if out_json is None:
        out_json = out_csv.with_suffix(".json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows_out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] wrote CSV: {out_csv}")
    print(f"[OK] wrote JSON: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

