#!/usr/bin/env python3
"""
Audit near-duplicate samples across train/val splits using fixed dHash pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np


HASH_METHOD_VERSION = "dhash_gray_v1_uint8_round_bilinear_9x8"
TRACE_KEYS = [
    "trace_chip_id",
    "trace_sample_id",
    "trace_aug_parent_sample_id",
    "trace_aug_variant_id",
    "trace_is_augmented",
]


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


def _to_uint8(img: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
    return np.rint(x * 255.0).astype(np.uint8)


def _gray_bt601_u8(img_u8: np.ndarray) -> np.ndarray:
    x = img_u8.astype(np.float32)
    gray = 0.299 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.114 * x[:, :, 2]
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def _dhash64(img_hwc3_float01: np.ndarray) -> np.uint64:
    # Fixed path:
    # float[0,1] -> clamp -> uint8(round*255) -> gray(BT.601) -> resize(9x8, bilinear) -> 64bit dHash
    u8 = _to_uint8(img_hwc3_float01)
    gray = _gray_bt601_u8(u8)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_LINEAR)
    bits = (resized[:, 1:] > resized[:, :-1]).astype(np.uint8).reshape(-1)

    # Pack to uint64 with deterministic bit order.
    value = 0
    for b in bits.tolist():
        value = (value << 1) | int(b)
    return np.uint64(value)


def _hamming_u64_to_many(h: np.uint64, arr: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(arr, h).astype(np.uint64)
    xor_bytes = xor.view(np.uint8).reshape(-1, 8)
    # unpackbits gives bit order per byte; popcount is order-invariant.
    return np.unpackbits(xor_bytes, axis=1).sum(axis=1).astype(np.int32)


def _trace(payload: np.lib.npyio.NpzFile, key: str, n: int) -> np.ndarray:
    if key in payload.files:
        arr = np.asarray(payload[key])
        if arr.shape[0] == n:
            return arr
    if key in ("trace_aug_variant_id", "trace_is_augmented"):
        return np.zeros((n,), dtype=np.int32)
    return np.asarray([""] * n, dtype=object)


def _row_trace(prefix: str, traces: Dict[str, np.ndarray], idx: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for tk in TRACE_KEYS:
        key = f"{prefix}_{tk}"
        arr = traces[tk]
        if tk in ("trace_aug_variant_id", "trace_is_augmented"):
            try:
                out[key] = int(arr[idx])
            except Exception:
                out[key] = -1
        else:
            out[key] = str(arr[idx])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit near-duplicate across train/val using fixed dHash.")
    parser.add_argument("--train-npz", type=Path, required=True)
    parser.add_argument("--val-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-key", type=str, default="labels", choices=["labels", "target_in"])
    parser.add_argument("--threshold", type=int, default=2, help="Hamming distance threshold")
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_payload = np.load(args.train_npz.resolve(), allow_pickle=True)
    val_payload = np.load(args.val_npz.resolve(), allow_pickle=True)

    key = str(args.source_key)
    if key not in train_payload.files or key not in val_payload.files:
        raise RuntimeError(f"Missing key '{key}' in train or val NPZ")

    # Stage2 NPZ stores cv2-native BGR; dHash path is standardized in RGB semantics.
    train_arr = _bgr3_to_rgb3_batch(_normalize_float01(train_payload[key]))
    val_arr = _bgr3_to_rgb3_batch(_normalize_float01(val_payload[key]))
    if train_arr.ndim != 4 or val_arr.ndim != 4 or train_arr.shape[3] != 3 or val_arr.shape[3] != 3:
        raise RuntimeError(f"Invalid array shapes for near-duplicate: train={train_arr.shape}, val={val_arr.shape}")

    n_train = int(train_arr.shape[0])
    n_val = int(val_arr.shape[0])

    train_hash = np.zeros((n_train,), dtype=np.uint64)
    val_hash = np.zeros((n_val,), dtype=np.uint64)
    for i in range(n_train):
        train_hash[i] = _dhash64(train_arr[i])
    for i in range(n_val):
        val_hash[i] = _dhash64(val_arr[i])

    trace_train = {k: _trace(train_payload, k, n_train) for k in TRACE_KEYS}
    trace_val = {k: _trace(val_payload, k, n_val) for k in TRACE_KEYS}

    thr = int(max(0, args.threshold))
    pair_rows: List[Dict[str, Any]] = []
    min_dist_per_val: List[int] = []

    for vi in range(n_val):
        d = _hamming_u64_to_many(val_hash[vi], train_hash)
        min_d = int(np.min(d)) if d.size else 64
        min_dist_per_val.append(min_d)

        hit_idx = np.where(d <= thr)[0].astype(np.int64)
        for ti in hit_idx.tolist():
            row: Dict[str, Any] = {
                "train_index": int(ti),
                "val_index": int(vi),
                "distance": int(d[int(ti)]),
            }
            row.update(_row_trace("train", trace_train, int(ti)))
            row.update(_row_trace("val", trace_val, int(vi)))
            pair_rows.append(row)

    pair_rows.sort(key=lambda r: (int(r["distance"]), int(r["val_index"]), int(r["train_index"])))

    min_dist = np.asarray(min_dist_per_val, dtype=np.float32)
    summary = {
        "train_npz": str(args.train_npz.resolve()),
        "val_npz": str(args.val_npz.resolve()),
        "source_key": key,
        "threshold": int(thr),
        "hash_method_version": HASH_METHOD_VERSION,
        "n_train": int(n_train),
        "n_val": int(n_val),
        "near_duplicate_pair_count": int(len(pair_rows)),
        "val_with_near_duplicate_count": int(np.sum(min_dist <= float(thr))),
        "val_with_near_duplicate_ratio": float(np.mean((min_dist <= float(thr)).astype(np.float32))) if min_dist.size else 0.0,
        "min_distance_stats": {
            "p0": float(np.percentile(min_dist, 0)) if min_dist.size else float("nan"),
            "p1": float(np.percentile(min_dist, 1)) if min_dist.size else float("nan"),
            "p5": float(np.percentile(min_dist, 5)) if min_dist.size else float("nan"),
            "p50": float(np.percentile(min_dist, 50)) if min_dist.size else float("nan"),
            "p95": float(np.percentile(min_dist, 95)) if min_dist.size else float("nan"),
            "p99": float(np.percentile(min_dist, 99)) if min_dist.size else float("nan"),
            "max": float(np.max(min_dist)) if min_dist.size else float("nan"),
        },
        "files": {
            "near_duplicate_pairs_csv": str((out_dir / "near_duplicate_pairs.csv").resolve()),
            "near_duplicate_summary_json": str((out_dir / "near_duplicate_summary.json").resolve()),
        },
    }

    _write_csv(out_dir / "near_duplicate_pairs.csv", pair_rows)
    _write_json(out_dir / "near_duplicate_summary.json", summary)

    print(f"[INFO] near-duplicate pairs: {len(pair_rows)}")
    print(f"[INFO] summary: {out_dir / 'near_duplicate_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
