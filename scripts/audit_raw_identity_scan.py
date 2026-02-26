#!/usr/bin/env python3
"""
Raw-level identity scan for Stage2 source files (dirty vs gt).

Outputs:
  - raw_identity_scan.csv
  - raw_identity_suspects.csv
  - raw_identity_summary.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import cv2
import numpy as np


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _sha1_bytes(data: bytes) -> str:
    h = hashlib.sha1()
    h.update(data)
    return h.hexdigest()


def _sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _decode_image(path: Path) -> np.ndarray | None:
    try:
        arr = np.fromfile(str(path), dtype=np.uint8)
        if arr.size == 0:
            return None
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        return img
    except Exception:
        return None


def _decoded_sha1(img: np.ndarray) -> str:
    h = hashlib.sha1()
    h.update(str(img.shape).encode("utf-8"))
    h.update(str(img.dtype).encode("utf-8"))
    h.update(img.tobytes())
    return h.hexdigest()


def _collect_glob(chip_dir: Path, patterns: Sequence[str]) -> List[Path]:
    out: List[Path] = []
    for pat in patterns:
        out.extend(chip_dir.glob(str(pat)))
    uniq = sorted(set(p.resolve() for p in out if p.is_file()))
    return uniq


def _max_abs_if_same_shape(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    if a.shape != b.shape:
        return None
    af = a.astype(np.float32) / 255.0
    bf = b.astype(np.float32) / 255.0
    return float(np.max(np.abs(af - bf)))


def main() -> int:
    parser = argparse.ArgumentParser(description="Raw identity scan: dirty_* vs gt.*")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--dirty-glob",
        action="append",
        default=None,
        help="Dirty glob pattern. Can repeat. Default: dirty_*",
    )
    parser.add_argument("--gt-glob", type=str, default="gt.*")
    parser.add_argument("--pixel-thr", type=float, default=1e-6)
    parser.add_argument("--hard-fail", dest="hard_fail", action="store_true", default=True)
    parser.add_argument("--no-hard-fail", dest="hard_fail", action="store_false")
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dirty_globs = list(args.dirty_glob or ["dirty_*"])
    gt_glob = str(args.gt_glob)

    if not dataset_root.exists():
        raise FileNotFoundError(f"dataset root not found: {dataset_root}")

    chip_dirs = sorted([p for p in dataset_root.iterdir() if p.is_dir()])
    scan_rows: List[Dict[str, Any]] = []
    suspect_rows: List[Dict[str, Any]] = []

    cache_raw_sha1: Dict[Path, str] = {}
    cache_decoded: Dict[Path, np.ndarray | None] = {}
    cache_decoded_sha1: Dict[Path, str | None] = {}

    def get_raw_sha1(path: Path) -> str:
        if path not in cache_raw_sha1:
            cache_raw_sha1[path] = _sha1_file(path)
        return cache_raw_sha1[path]

    def get_decoded(path: Path) -> np.ndarray | None:
        if path not in cache_decoded:
            cache_decoded[path] = _decode_image(path)
        return cache_decoded[path]

    def get_decoded_sha1(path: Path) -> str | None:
        if path not in cache_decoded_sha1:
            img = get_decoded(path)
            cache_decoded_sha1[path] = (None if img is None else _decoded_sha1(img))
        return cache_decoded_sha1[path]

    for chip_dir in chip_dirs:
        dirty_files = _collect_glob(chip_dir, dirty_globs)
        gt_files = sorted([p.resolve() for p in chip_dir.glob(gt_glob) if p.is_file()])
        if not dirty_files or not gt_files:
            continue

        for d in dirty_files:
            for g in gt_files:
                d_raw = get_raw_sha1(d)
                g_raw = get_raw_sha1(g)
                raw_equal = bool(d_raw == g_raw)

                d_img = get_decoded(d)
                g_img = get_decoded(g)
                decode_ok = bool(d_img is not None and g_img is not None)
                same_shape = bool(decode_ok and d_img.shape == g_img.shape)
                max_abs = _max_abs_if_same_shape(d_img, g_img)

                d_dec_sha = get_decoded_sha1(d)
                g_dec_sha = get_decoded_sha1(g)
                decoded_equal = bool(d_dec_sha is not None and g_dec_sha is not None and d_dec_sha == g_dec_sha)

                pixel_equal = bool(max_abs is not None and max_abs <= float(args.pixel_thr))
                suspect = bool(raw_equal or decoded_equal or pixel_equal)
                reasons: List[str] = []
                if raw_equal:
                    reasons.append("raw_sha1_equal")
                if decoded_equal:
                    reasons.append("decoded_sha1_equal")
                if pixel_equal:
                    reasons.append("decoded_max_abs_le_thr")

                row = {
                    "chip_id": chip_dir.name,
                    "dirty_path": str(d),
                    "gt_path": str(g),
                    "dirty_name": d.name,
                    "gt_name": g.name,
                    "raw_sha1_equal": int(raw_equal),
                    "decoded_sha1_equal": int(decoded_equal),
                    "decode_ok": int(decode_ok),
                    "same_shape": int(same_shape),
                    "max_abs_decoded": (None if max_abs is None else float(max_abs)),
                    "pixel_thr": float(args.pixel_thr),
                    "suspect": int(suspect),
                    "suspect_reasons": ";".join(reasons),
                }
                scan_rows.append(row)
                if suspect:
                    suspect_rows.append(row)

    _write_csv(out_dir / "raw_identity_scan.csv", scan_rows)
    _write_csv(out_dir / "raw_identity_suspects.csv", suspect_rows)

    suspect_by_chip: Dict[str, int] = {}
    for r in suspect_rows:
        chip = str(r.get("chip_id", ""))
        suspect_by_chip[chip] = int(suspect_by_chip.get(chip, 0) + 1)

    summary = {
        "dataset_root": str(dataset_root),
        "out_dir": str(out_dir),
        "dirty_globs": dirty_globs,
        "gt_glob": gt_glob,
        "pixel_thr": float(args.pixel_thr),
        "hard_fail": bool(args.hard_fail),
        "n_chips_scanned": int(len(chip_dirs)),
        "n_pairs_scanned": int(len(scan_rows)),
        "n_suspects": int(len(suspect_rows)),
        "suspect_by_chip": suspect_by_chip,
        "files": {
            "raw_identity_scan_csv": str((out_dir / "raw_identity_scan.csv").resolve()),
            "raw_identity_suspects_csv": str((out_dir / "raw_identity_suspects.csv").resolve()),
        },
    }
    _write_json(out_dir / "raw_identity_summary.json", summary)

    print(f"[INFO] raw pairs scanned: {len(scan_rows)}")
    print(f"[INFO] raw identity suspects: {len(suspect_rows)}")
    print(f"[INFO] summary: {out_dir / 'raw_identity_summary.json'}")

    if bool(args.hard_fail) and len(suspect_rows) > 0:
        print("[ERROR] raw identity scan found suspect dirty-vs-gt pairs.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
