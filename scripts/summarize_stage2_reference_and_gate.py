#!/usr/bin/env python3
"""
Summarize Stage2 reference confidence and geometry gate statistics.

Supports:
1) stage2 run outputs (recursive stage2_metadata.json)
2) stage2 dataset npz files (target_in/ref_in/labels + optional sidecar arrays)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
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


def _normalize_conf_level(
    level: Optional[str],
    confident: Optional[bool],
    ref_indices: Optional[List[int]],
) -> str:
    if isinstance(level, str):
        lv = level.strip().lower()
        if lv in {"confident", "weak", "fallback"}:
            return lv
        if lv == "weak_confidence":
            return "weak"
    if confident is True:
        return "confident"
    if isinstance(ref_indices, list) and len(ref_indices) == 3 and len(set(int(x) for x in ref_indices)) == 1:
        return "fallback"
    if confident is False:
        return "weak"
    return "unknown"


def _to_text(v: Any) -> str:
    if isinstance(v, bytes):
        try:
            return v.decode("utf-8", errors="ignore")
        except Exception:
            return str(v)
    return str(v)


def _summarize_stage2_metadata(root: Path, out_dir: Path, topk: int) -> Dict[str, Any]:
    files = sorted(root.rglob("stage2_metadata.json"))
    rows: List[Dict[str, Any]] = []
    level_counter: Counter[str] = Counter()
    gate_counter: Counter[str] = Counter()
    gate_reason_counter: Counter[str] = Counter()
    skipped_counter: Counter[str] = Counter()
    reason_counter: Counter[str] = Counter()

    for p in files:
        meta = _read_json(p)
        corr = meta.get("correction_params", {}) if isinstance(meta.get("correction_params"), dict) else {}
        chip_id = str(meta.get("chip_id", p.parent.name))

        conf_level = _normalize_conf_level(
            corr.get("reference_confidence_level"),
            corr.get("reference_confident"),
            corr.get("reference_indices"),
        )
        gate_pass = bool(corr.get("gate_pass", True))
        gate_reason = str(corr.get("gate_reason", "ok" if gate_pass else "unknown"))
        skipped = bool(corr.get("skipped", False))
        skipped_reason = str(corr.get("skipped_reason", "")) if skipped else ""
        ref_reason = str(corr.get("reason", ""))

        level_counter[conf_level] += 1
        gate_counter["pass" if gate_pass else "fail"] += 1
        gate_reason_counter[gate_reason] += 1
        if skipped:
            skipped_counter[skipped_reason or "skipped"] += 1
        if ref_reason:
            reason_counter[ref_reason] += 1

        rows.append(
            {
                "chip_id": chip_id,
                "stage2_metadata_path": str(p),
                "reference_confidence_level": conf_level,
                "gate_pass": int(gate_pass),
                "gate_reason": gate_reason,
                "skipped": int(skipped),
                "skipped_reason": skipped_reason,
                "reference_reason": ref_reason,
                "blank_index": corr.get("blank_index"),
                "reference_indices": corr.get("reference_indices"),
            }
        )

    total = len(rows)
    confident = int(level_counter.get("confident", 0))
    weak = int(level_counter.get("weak", 0))
    fallback = int(level_counter.get("fallback", 0))
    gate_fail = int(gate_counter.get("fail", 0))

    summary = {
        "mode": "stage2_metadata",
        "input_root": str(root),
        "n_items": int(total),
        "reference_confidence_counts": dict(level_counter),
        "reference_confidence_ratio": {
            "confident": float(confident / total) if total else 0.0,
            "weak": float(weak / total) if total else 0.0,
            "fallback": float(fallback / total) if total else 0.0,
            "confident_plus_weak": float((confident + weak) / total) if total else 0.0,
        },
        "gate_counts": dict(gate_counter),
        "gate_fail_ratio": float(gate_fail / total) if total else 0.0,
        "gate_reason_topk": gate_reason_counter.most_common(max(1, int(topk))),
        "skipped_reason_topk": skipped_counter.most_common(max(1, int(topk))),
        "reference_reason_topk": reason_counter.most_common(max(1, int(topk))),
        "files": {
            "csv": str((out_dir / "stage2_reference_gate_rows.csv").resolve()),
            "json": str((out_dir / "stage2_reference_gate_summary.json").resolve()),
        },
    }

    _write_csv(out_dir / "stage2_reference_gate_rows.csv", rows)
    _write_json(out_dir / "stage2_reference_gate_summary.json", summary)
    return summary


def _is_stage2_dataset_npz(path: Path) -> bool:
    try:
        with np.load(path, allow_pickle=True) as payload:
            keys = set(payload.files)
        return {"target_in", "ref_in", "labels"}.issubset(keys)
    except Exception:
        return False


def _summarize_dataset_npz(root: Path, out_dir: Path, topk: int) -> Dict[str, Any]:
    npz_files = sorted([p for p in root.rglob("*.npz") if _is_stage2_dataset_npz(p)])
    rows: List[Dict[str, Any]] = []
    level_counter: Counter[str] = Counter()
    gate_counter: Counter[str] = Counter()
    gate_reason_counter: Counter[str] = Counter()

    total_items = 0
    for p in npz_files:
        with np.load(p, allow_pickle=True) as payload:
            n = int(payload["target_in"].shape[0])
            total_items += n

            if "reference_confidence_level" in payload:
                levels = [_normalize_conf_level(_to_text(x), None, None) for x in payload["reference_confidence_level"]]
            elif "reference_confident" in payload:
                conf = payload["reference_confident"].astype(np.int32)
                levels = ["confident" if int(v) == 1 else "weak" for v in conf.tolist()]
            else:
                levels = ["unknown"] * n

            if "gate_pass" in payload:
                gates = payload["gate_pass"].astype(np.int32).tolist()
            else:
                gates = [1] * n

            if "gate_reason" in payload:
                reasons = [_to_text(x) for x in payload["gate_reason"]]
            else:
                reasons = ["ok" if int(v) == 1 else "unknown" for v in gates]

            lc = Counter(levels)
            gc = Counter(["pass" if int(v) == 1 else "fail" for v in gates])
            rc = Counter(reasons)
            level_counter.update(lc)
            gate_counter.update(gc)
            gate_reason_counter.update(rc)

            rows.append(
                {
                    "npz_path": str(p),
                    "n_items": int(n),
                    "confident": int(lc.get("confident", 0)),
                    "weak": int(lc.get("weak", 0)),
                    "fallback": int(lc.get("fallback", 0)),
                    "unknown": int(lc.get("unknown", 0)),
                    "gate_pass": int(gc.get("pass", 0)),
                    "gate_fail": int(gc.get("fail", 0)),
                }
            )

    confident = int(level_counter.get("confident", 0))
    weak = int(level_counter.get("weak", 0))
    fallback = int(level_counter.get("fallback", 0))
    gate_fail = int(gate_counter.get("fail", 0))
    total = int(total_items)
    summary = {
        "mode": "dataset_npz",
        "input_root": str(root),
        "n_files": int(len(npz_files)),
        "n_items": int(total),
        "reference_confidence_counts": dict(level_counter),
        "reference_confidence_ratio": {
            "confident": float(confident / total) if total else 0.0,
            "weak": float(weak / total) if total else 0.0,
            "fallback": float(fallback / total) if total else 0.0,
            "confident_plus_weak": float((confident + weak) / total) if total else 0.0,
        },
        "gate_counts": dict(gate_counter),
        "gate_fail_ratio": float(gate_fail / total) if total else 0.0,
        "gate_reason_topk": gate_reason_counter.most_common(max(1, int(topk))),
        "files": {
            "csv": str((out_dir / "dataset_reference_gate_rows.csv").resolve()),
            "json": str((out_dir / "dataset_reference_gate_summary.json").resolve()),
        },
    }

    _write_csv(out_dir / "dataset_reference_gate_rows.csv", rows)
    _write_json(out_dir / "dataset_reference_gate_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Stage2 reference confidence and geometry gate statistics.")
    parser.add_argument("input_root", type=Path, help="Stage2 run root or dataset root.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: <input_root>/stage2_summary")
    parser.add_argument("--topk", type=int, default=10, help="Top-K reasons in summary.")
    args = parser.parse_args()

    root = args.input_root.resolve()
    out_dir = args.output_dir.resolve() if args.output_dir is not None else (root / "stage2_summary")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_files = list(root.rglob("stage2_metadata.json"))
    if meta_files:
        summary = _summarize_stage2_metadata(root=root, out_dir=out_dir, topk=int(args.topk))
    else:
        summary = _summarize_dataset_npz(root=root, out_dir=out_dir, topk=int(args.topk))

    print(f"[INFO] mode={summary['mode']}")
    print(f"[INFO] n_items={summary.get('n_items')}")
    print(f"[INFO] confident+weak ratio={summary['reference_confidence_ratio'].get('confident_plus_weak', 0.0):.4f}")
    print(f"[INFO] gate_fail_ratio={summary.get('gate_fail_ratio', 0.0):.4f}")
    print(f"[INFO] output json={summary['files']['json']}")
    print(f"[INFO] output csv={summary['files']['csv']}")


if __name__ == "__main__":
    main()
