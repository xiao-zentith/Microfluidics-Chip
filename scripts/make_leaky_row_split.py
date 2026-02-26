#!/usr/bin/env python3
"""
Make intentionally leaky row-level split for audit control experiments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _save_subset(payload: np.lib.npyio.NpzFile, idx: np.ndarray, out_path: Path) -> Dict[str, Any]:
    idx = np.asarray(idx, dtype=np.int64)
    out = {k: payload[k][idx] for k in payload.files}
    t = out["target_in"]
    r = out["ref_in"]
    y = out["labels"]
    if t.ndim != 4 or r.ndim != 4 or y.ndim != 4:
        raise RuntimeError(f"Invalid tensor dims for {out_path}: {t.shape}, {r.shape}, {y.shape}")
    if not (t.shape[0] == r.shape[0] == y.shape[0]):
        raise RuntimeError(f"N mismatch for {out_path}: {t.shape}, {r.shape}, {y.shape}")
    if not (t.shape[3] == 3 and y.shape[3] == 3 and r.shape[3] == 9):
        raise RuntimeError(f"Channel contract broken for {out_path}: {t.shape}, {r.shape}, {y.shape}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out)
    return {
        "path": str(out_path.resolve()),
        "n_rows": int(t.shape[0]),
        "shape_target_in": [int(x) for x in t.shape],
        "shape_ref_in": [int(x) for x in r.shape],
        "shape_labels": [int(x) for x in y.shape],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Create leaky row-level split (for audit control only).")
    parser.add_argument("--input-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-real-only", dest="val_real_only", action="store_true", default=True)
    parser.add_argument("--no-val-real-only", dest="val_real_only", action="store_false")
    args = parser.parse_args()

    in_npz = args.input_npz.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = np.load(in_npz, allow_pickle=True)
    required = ["target_in", "ref_in", "labels", "trace_chip_id", "trace_is_augmented"]
    missing = [k for k in required if k not in payload.files]
    if missing:
        raise RuntimeError(f"Missing keys for leaky split: {missing}")

    n = int(payload["target_in"].shape[0])
    if n <= 1:
        raise RuntimeError("Not enough rows for leaky split.")

    trace_aug = np.asarray(payload["trace_is_augmented"]).astype(np.int32)
    trace_chip = np.asarray(payload["trace_chip_id"])
    if trace_aug.shape[0] != n or trace_chip.shape[0] != n:
        raise RuntimeError("trace key row count mismatch.")

    rng = np.random.default_rng(int(args.seed))
    all_idx = np.arange(n, dtype=np.int64)

    if bool(args.val_real_only):
        cand_val = all_idx[trace_aug == 0]
    else:
        cand_val = all_idx

    if cand_val.size == 0:
        raise RuntimeError("Cannot build val_leaky: no candidate rows after val_real_only filter.")

    n_val = int(round(float(max(0.0, min(0.9, args.val_ratio))) * float(n)))
    n_val = max(1, n_val)
    n_val = min(int(cand_val.size), n_val)

    val_idx = cand_val.copy()
    rng.shuffle(val_idx)
    val_idx = np.sort(val_idx[:n_val])

    mask_train = np.ones((n,), dtype=bool)
    mask_train[val_idx] = False
    train_idx = np.where(mask_train)[0].astype(np.int64)

    if train_idx.size == 0:
        raise RuntimeError("Cannot build train_leaky: empty after val selection.")

    if bool(args.val_real_only) and np.any(trace_aug[val_idx] != 0):
        raise RuntimeError("val_leaky contains augmented rows while val_real_only=true")

    train_info = _save_subset(payload, train_idx, out_dir / "train_leaky.npz")
    val_info = _save_subset(payload, val_idx, out_dir / "val_leaky.npz")

    val_chip_ids = sorted(set(str(trace_chip[i]) for i in val_idx.tolist() if str(trace_chip[i])))
    meta = {
        "input_npz": str(in_npz),
        "seed": int(args.seed),
        "ratio": float(args.val_ratio),
        "val_real_only": bool(args.val_real_only),
        "val_chip_ids": val_chip_ids,
        "val_contains_aug": bool(np.any(trace_aug[val_idx] != 0)),
        "n_rows_total": int(n),
        "n_rows_train": int(train_idx.size),
        "n_rows_val": int(val_idx.size),
        "files": {
            "train_leaky": train_info["path"],
            "val_leaky": val_info["path"],
        },
    }
    if bool(args.val_real_only) and bool(meta["val_contains_aug"]):
        raise RuntimeError("val_real_only=true but val_contains_aug=true")

    _write_json(out_dir / "leaky_split_meta.json", meta)
    print(f"[INFO] train rows: {train_idx.size}, val rows: {val_idx.size}")
    print(f"[INFO] meta: {out_dir / 'leaky_split_meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
