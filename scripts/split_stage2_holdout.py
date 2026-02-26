#!/usr/bin/env python3
"""
Strict hold-out splitter for Stage2 NPZ datasets.

Hard guarantees:
- Split assignment is done on grouped keys first, then written back to rows.
- chip-level hold-out: chips do not overlap across train/val/test.
- parent-level hold-out (optional, default ON): (chip_id,parent_id) does not cross splits.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


def _parse_chip_id_list(text: str) -> List[str]:
    if not text:
        return []
    out = [x.strip() for x in str(text).split(",") if x.strip()]
    return sorted(set(out))


def _as_str(v: Any) -> str:
    if v is None:
        return ""
    return str(v).strip()


def _safe_int(v: Any, default: int = -1) -> int:
    try:
        return int(v)
    except Exception:
        return int(default)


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
        for k in row.keys():
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _save_subset_npz(
    src: np.lib.npyio.NpzFile,
    indices: np.ndarray,
    out_path: Path,
) -> Dict[str, Any]:
    indices = np.asarray(indices, dtype=np.int64)
    payload = {k: src[k][indices] for k in src.files}
    t = payload["target_in"]
    r = payload["ref_in"]
    y = payload["labels"]
    if t.ndim != 4 or r.ndim != 4 or y.ndim != 4:
        raise RuntimeError(f"Invalid tensor dims in subset {out_path}: {t.shape}, {r.shape}, {y.shape}")
    if not (t.shape[0] == r.shape[0] == y.shape[0]):
        raise RuntimeError(f"N mismatch in subset {out_path}: {t.shape}, {r.shape}, {y.shape}")
    if not (t.shape[1:3] == r.shape[1:3] == y.shape[1:3]):
        raise RuntimeError(f"H/W mismatch in subset {out_path}: {t.shape}, {r.shape}, {y.shape}")
    if not (t.shape[3] == 3 and y.shape[3] == 3 and r.shape[3] == 9):
        raise RuntimeError(f"Channel contract broken in subset {out_path}: {t.shape}, {r.shape}, {y.shape}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)
    return {
        "path": str(out_path.resolve()),
        "n_rows": int(t.shape[0]),
        "shape_target_in": [int(x) for x in t.shape],
        "shape_ref_in": [int(x) for x in r.shape],
        "shape_labels": [int(x) for x in y.shape],
    }


def _tuple_overlap(a: Iterable[Tuple[Any, ...]], b: Iterable[Tuple[Any, ...]]) -> List[List[str]]:
    inter = sorted(set(a) & set(b))
    return [[_as_str(x) for x in tup] for tup in inter]


def _build_split_by_chip(
    chips_all: Sequence[str],
    val_chip_ids: Sequence[str],
    test_chip_ids: Sequence[str],
    train_chips: int,
    val_chips: int,
    test_chips: int,
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    chips_sorted = sorted(set(_as_str(c) for c in chips_all if _as_str(c)))
    if not chips_sorted:
        return [], [], [], []

    req_val = sorted(set(_as_str(c) for c in val_chip_ids if _as_str(c)))
    req_test = sorted(set(_as_str(c) for c in test_chip_ids if _as_str(c)))

    for c in req_val + req_test:
        if c not in chips_sorted:
            raise RuntimeError(f"Requested holdout chip not found in dataset: {c}")
    if set(req_val) & set(req_test):
        raise RuntimeError(f"val/test chip sets overlap: {sorted(set(req_val) & set(req_test))}")

    if req_val or req_test:
        val_final = req_val
        test_final = req_test
    else:
        rng = random.Random(int(seed))
        pool = chips_sorted[:]
        rng.shuffle(pool)

        n_total = len(pool)
        n_test = int(max(0, test_chips))
        n_val = int(max(0, val_chips))
        n_train = int(max(0, train_chips))

        if n_train == 0:
            n_train = max(0, n_total - n_val - n_test)
        if n_train + n_val + n_test > n_total:
            raise RuntimeError(
                f"Requested split chips exceed total chips: train/val/test="
                f"{n_train}/{n_val}/{n_test}, total={n_total}"
            )

        test_final = sorted(pool[:n_test])
        val_final = sorted(pool[n_test:n_test + n_val])

    train_final = sorted([c for c in chips_sorted if c not in set(val_final) and c not in set(test_final)])
    return chips_sorted, train_final, val_final, test_final


def main() -> int:
    parser = argparse.ArgumentParser(description="Strict Stage2 holdout splitter with chip+parent anti-leak guarantees.")
    parser.add_argument("--input-npz", type=Path, required=True, help="Source training_all.npz")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for split NPZ files")
    parser.add_argument("--group-by-parent", dest="group_by_parent", action="store_true", default=True)
    parser.add_argument("--no-group-by-parent", dest="group_by_parent", action="store_false")
    parser.add_argument("--val-chip-ids", type=str, default="", help="Comma-separated val holdout chip IDs")
    parser.add_argument("--test-chip-ids", type=str, default="", help="Comma-separated test holdout chip IDs")
    parser.add_argument("--train-chips", type=int, default=7)
    parser.add_argument("--val-chips", type=int, default=1)
    parser.add_argument("--test-chips", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict-audit", dest="strict_audit", action="store_true", default=True)
    parser.add_argument("--no-strict-audit", dest="strict_audit", action="store_false")
    args = parser.parse_args()

    in_npz = args.input_npz.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    audit_path = out_dir / "split_audit.json"
    membership_csv = out_dir / "split_membership.csv"

    payload = np.load(in_npz, allow_pickle=True)
    required_keys = [
        "target_in",
        "ref_in",
        "labels",
        "trace_chip_id",
        "trace_aug_parent_sample_id",
        "trace_aug_variant_id",
        "trace_is_augmented",
    ]
    missing_keys = [k for k in required_keys if k not in payload.files]

    summary: Dict[str, Any] = {
        "input_npz": str(in_npz),
        "output_dir": str(out_dir),
        "group_by_parent": bool(args.group_by_parent),
        "requested_val_chip_ids": _parse_chip_id_list(args.val_chip_ids),
        "requested_test_chip_ids": _parse_chip_id_list(args.test_chip_ids),
        "defaults": {
            "train_chips": int(args.train_chips),
            "val_chips": int(args.val_chips),
            "test_chips": int(args.test_chips),
            "seed": int(args.seed),
            "strict_audit": bool(args.strict_audit),
        },
        "missing_required_keys": missing_keys,
        "val_real_empty": False,
        "val_real_empty_reason": None,
        "suggestions": [],
        "is_leak_free": False,
        "errors": [],
    }

    if missing_keys:
        summary["errors"].append("missing_trace_fields")
        summary["val_real_empty"] = True
        summary["val_real_empty_reason"] = "missing_trace_fields"
        summary["suggestions"] = [
            "请先用 prepare_training_data.py 生成包含 trace_* 字段的 training_all.npz。",
            "确认 NPZ 含 trace_chip_id / trace_aug_parent_sample_id / trace_aug_variant_id / trace_is_augmented。",
        ]
        _write_json(audit_path, summary)
        print("[ERROR] Missing required keys for split:", missing_keys)
        print("[HINT] See split_audit.json for details.")
        return 1

    n_rows = int(payload["target_in"].shape[0])
    chip_arr = np.asarray(payload["trace_chip_id"])
    parent_arr = np.asarray(payload["trace_aug_parent_sample_id"])
    variant_arr = np.asarray(payload["trace_aug_variant_id"])
    is_aug_arr = np.asarray(payload["trace_is_augmented"]).astype(np.int32)
    sample_arr = np.asarray(payload["trace_sample_id"]) if "trace_sample_id" in payload.files else None

    if not (
        payload["ref_in"].shape[0] == n_rows
        and payload["labels"].shape[0] == n_rows
        and chip_arr.shape[0] == n_rows
        and parent_arr.shape[0] == n_rows
        and variant_arr.shape[0] == n_rows
        and is_aug_arr.shape[0] == n_rows
    ):
        summary["errors"].append("row_count_mismatch")
        _write_json(audit_path, summary)
        raise RuntimeError("Input NPZ keys are not aligned on row dimension N.")

    # --- Hard requirement: build group map first, split groups second, then write back rows.
    image_group_to_rows: Dict[Tuple[str, str, int], List[int]] = defaultdict(list)
    split_group_to_rows: Dict[Tuple[Any, ...], List[int]] = defaultdict(list)
    bad_trace_rows: List[int] = []

    for i in range(n_rows):
        chip = _as_str(chip_arr[i])
        parent = _as_str(parent_arr[i])
        variant = _safe_int(variant_arr[i], default=-1)

        if not chip or not parent or variant < 0:
            bad_trace_rows.append(int(i))
            continue

        image_key = (chip, parent, int(variant))
        image_group_to_rows[image_key].append(int(i))

        split_key: Tuple[Any, ...]
        if bool(args.group_by_parent):
            split_key = (chip, parent)
        else:
            split_key = image_key
        split_group_to_rows[split_key].append(int(i))

    if bad_trace_rows:
        summary["errors"].append("missing_trace_fields")
        summary["bad_trace_rows_count"] = int(len(bad_trace_rows))
        summary["bad_trace_rows_preview"] = bad_trace_rows[:20]
        summary["val_real_empty"] = True
        summary["val_real_empty_reason"] = "missing_trace_fields"
        summary["suggestions"] = [
            "检查 trace_chip_id / trace_aug_parent_sample_id / trace_aug_variant_id 是否有空值。",
            "重新构建 training_all.npz 并确保 trace 字段完整。",
        ]
        _write_json(audit_path, summary)
        print("[ERROR] Trace fields missing/invalid in some rows.")
        print("[HINT] See split_audit.json for bad_trace_rows_preview.")
        return 1

    chips_all, train_chips, val_chips, test_chips = _build_split_by_chip(
        chips_all=[k[0] for k in split_group_to_rows.keys()],
        val_chip_ids=_parse_chip_id_list(args.val_chip_ids),
        test_chip_ids=_parse_chip_id_list(args.test_chip_ids),
        train_chips=int(args.train_chips),
        val_chips=int(args.val_chips),
        test_chips=int(args.test_chips),
        seed=int(args.seed),
    )

    summary["all_chip_ids"] = chips_all
    summary["train_chip_ids"] = train_chips
    summary["val_chip_ids"] = val_chips
    summary["test_chip_ids"] = test_chips

    split_group_to_split: Dict[Tuple[Any, ...], str] = {}
    row_split = np.asarray([""] * n_rows, dtype=object)

    for gk, rows in split_group_to_rows.items():
        chip = _as_str(gk[0])
        if chip in set(test_chips):
            split = "test"
        elif chip in set(val_chips):
            split = "val"
        else:
            split = "train"
        split_group_to_split[gk] = split
        for ri in rows:
            row_split[int(ri)] = split

    unassigned = np.where(row_split == "")[0].astype(int).tolist()
    if unassigned:
        summary["errors"].append("row_unassigned")
        summary["row_unassigned_count"] = int(len(unassigned))
        summary["row_unassigned_preview"] = unassigned[:20]
        _write_json(audit_path, summary)
        raise RuntimeError("Some rows were not assigned to any split.")

    idx_train = np.where(row_split == "train")[0].astype(np.int64)
    idx_val = np.where(row_split == "val")[0].astype(np.int64)
    idx_test = np.where(row_split == "test")[0].astype(np.int64)

    idx_train_aug = idx_train[is_aug_arr[idx_train] == 1]
    idx_train_mix = idx_train
    idx_val_real = idx_val[is_aug_arr[idx_val] == 0]
    idx_test_real = idx_test[is_aug_arr[idx_test] == 0]

    # Leakage audits on assigned rows.
    def _chip_set(idxs: np.ndarray) -> set[str]:
        return set(_as_str(chip_arr[i]) for i in idxs.tolist())

    def _parent_set(idxs: np.ndarray) -> set[Tuple[str, str]]:
        return set((_as_str(chip_arr[i]), _as_str(parent_arr[i])) for i in idxs.tolist())

    def _image_set(idxs: np.ndarray) -> set[Tuple[str, str, int]]:
        return set(
            (_as_str(chip_arr[i]), _as_str(parent_arr[i]), _safe_int(variant_arr[i], -1))
            for i in idxs.tolist()
        )

    chips_train = _chip_set(idx_train)
    chips_val = _chip_set(idx_val)
    chips_test = _chip_set(idx_test)

    parent_train = _parent_set(idx_train)
    parent_val = _parent_set(idx_val)
    parent_test = _parent_set(idx_test)

    image_train = _image_set(idx_train)
    image_val = _image_set(idx_val)
    image_test = _image_set(idx_test)

    chip_overlap_train_val = sorted(chips_train & chips_val)
    chip_overlap_train_test = sorted(chips_train & chips_test)
    chip_overlap_val_test = sorted(chips_val & chips_test)

    parent_overlap_train_val = _tuple_overlap(parent_train, parent_val)
    parent_overlap_train_test = _tuple_overlap(parent_train, parent_test)
    parent_overlap_val_test = _tuple_overlap(parent_val, parent_test)

    image_overlap_train_val = _tuple_overlap(image_train, image_val)
    image_overlap_train_test = _tuple_overlap(image_train, image_test)
    image_overlap_val_test = _tuple_overlap(image_val, image_test)

    leak_free = (
        len(chip_overlap_train_val) == 0
        and len(chip_overlap_train_test) == 0
        and len(chip_overlap_val_test) == 0
        and len(parent_overlap_train_val) == 0
        and len(parent_overlap_train_test) == 0
        and len(parent_overlap_val_test) == 0
        and len(image_overlap_train_val) == 0
        and len(image_overlap_train_test) == 0
        and len(image_overlap_val_test) == 0
    )

    summary.update(
        {
            "n_rows_total": int(n_rows),
            "n_rows_train": int(idx_train.shape[0]),
            "n_rows_val": int(idx_val.shape[0]),
            "n_rows_test": int(idx_test.shape[0]),
            "n_rows_train_aug": int(idx_train_aug.shape[0]),
            "n_rows_train_mix": int(idx_train_mix.shape[0]),
            "n_rows_val_real": int(idx_val_real.shape[0]),
            "n_rows_test_real": int(idx_test_real.shape[0]),
            "n_chamber_train_aug": int(idx_train_aug.shape[0]),
            "n_chamber_train_mix": int(idx_train_mix.shape[0]),
            "n_chamber_val_real": int(idx_val_real.shape[0]),
            "n_chamber_test_holdout": int(idx_test_real.shape[0]),
            "n_images_total": int(len(image_group_to_rows)),
            "n_images_train": int(len(_image_set(idx_train))),
            "n_images_val": int(len(_image_set(idx_val))),
            "n_images_test": int(len(_image_set(idx_test))),
            "n_parent_total": int(len(set((k[0], k[1]) for k in image_group_to_rows.keys()))),
            "n_parent_train": int(len(parent_train)),
            "n_parent_val": int(len(parent_val)),
            "n_parent_test": int(len(parent_test)),
            "chip_overlap_train_val": chip_overlap_train_val,
            "chip_overlap_train_test": chip_overlap_train_test,
            "chip_overlap_val_test": chip_overlap_val_test,
            "parent_overlap_train_val": parent_overlap_train_val,
            "parent_overlap_train_test": parent_overlap_train_test,
            "parent_overlap_val_test": parent_overlap_val_test,
            "image_overlap_train_val": image_overlap_train_val,
            "image_overlap_train_test": image_overlap_train_test,
            "image_overlap_val_test": image_overlap_val_test,
            "is_leak_free": bool(leak_free),
        }
    )

    # Empty-val hard failure with explainable reason.
    if idx_val_real.shape[0] == 0:
        summary["val_real_empty"] = True
        if "missing_trace_fields" in summary.get("errors", []):
            reason = "missing_trace_fields"
        elif len(val_chips) == 0 or idx_val.shape[0] == 0:
            reason = "group_filter_empty"
        elif idx_val.shape[0] > 0 and np.sum(is_aug_arr[idx_val] == 0) == 0:
            reason = "val_chip_no_real"
        else:
            reason = "unknown"
        summary["val_real_empty_reason"] = reason

        suggestions = []
        if reason == "val_chip_no_real":
            suggestions.append("指定 --val-chip-ids 选择包含真实样本(trace_is_augmented=0)的 chip。")
            suggestions.append("必要时重新构建 training_all.npz，确保每个 holdout chip 含 real 样本。")
        elif reason == "group_filter_empty":
            suggestions.append("检查 --val-chip-ids 是否为空或不存在于当前数据。")
            suggestions.append("调整 --val-chips 或直接指定 --val-chip-ids。")
        elif reason == "missing_trace_fields":
            suggestions.append("修复 trace 字段后重试拆分。")
        else:
            suggestions.append("尝试显式指定 --val-chip-ids。")
        summary["suggestions"] = suggestions
        summary["errors"].append("val_real_empty")

    if idx_train_aug.shape[0] == 0:
        summary["errors"].append("train_aug_empty")
        summary["suggestions"] = list(summary.get("suggestions", [])) + [
            "当前 train split 没有增强样本，可改用 train_mix 或增大 aug-multiplier 重建数据。",
        ]

    if bool(args.strict_audit) and not bool(leak_free):
        summary["errors"].append("leakage_detected")

    # Always write membership/audit before potential hard fail.
    rows_csv: List[Dict[str, Any]] = []
    for i in range(n_rows):
        rows_csv.append(
            {
                "row_index": int(i),
                "split": _as_str(row_split[i]),
                "chip_id": _as_str(chip_arr[i]),
                "aug_parent_sample_id": _as_str(parent_arr[i]),
                "aug_variant_id": int(_safe_int(variant_arr[i], -1)),
                "is_augmented": int(_safe_int(is_aug_arr[i], 0)),
                "sample_id": (_as_str(sample_arr[i]) if sample_arr is not None else ""),
            }
        )
    _write_csv(membership_csv, rows_csv)
    summary["files"] = {
        "split_membership_csv": str(membership_csv.resolve()),
    }

    # Save subsets that can be exported.
    outputs = {}
    if idx_train_aug.shape[0] > 0:
        outputs["train_aug"] = _save_subset_npz(payload, idx_train_aug, out_dir / "train_aug.npz")
    if idx_train_mix.shape[0] > 0:
        outputs["train_mix"] = _save_subset_npz(payload, idx_train_mix, out_dir / "train_mix.npz")
    if idx_val_real.shape[0] > 0:
        outputs["val_real"] = _save_subset_npz(payload, idx_val_real, out_dir / "val_real.npz")
    if idx_test.shape[0] > 0 and idx_test_real.shape[0] > 0:
        outputs["test_holdout"] = _save_subset_npz(payload, idx_test_real, out_dir / "test_holdout.npz")
    summary["files"].update({k: v["path"] for k, v in outputs.items()})
    summary["outputs"] = outputs

    _write_json(audit_path, summary)

    print("[INFO] Split by groups completed.")
    print(f"[INFO] train/val/test chips: {len(train_chips)}/{len(val_chips)}/{len(test_chips)}")
    print(f"[INFO] chamber rows train_aug/train_mix/val_real/test_real: "
          f"{idx_train_aug.shape[0]}/{idx_train_mix.shape[0]}/{idx_val_real.shape[0]}/{idx_test_real.shape[0]}")

    if summary.get("val_real_empty", False):
        print(f"[ERROR] val_real is empty: reason={summary.get('val_real_empty_reason')}")
        for s in summary.get("suggestions", []):
            print(f"[HINT] {s}")
        return 1

    if "train_aug_empty" in summary.get("errors", []):
        print("[ERROR] train_aug is empty.")
        for s in summary.get("suggestions", []):
            print(f"[HINT] {s}")
        return 1

    if bool(args.strict_audit) and not bool(summary.get("is_leak_free", False)):
        print("[ERROR] Leakage detected under strict audit mode.")
        print("[HINT] Inspect split_audit.json overlap fields.")
        return 1

    print(f"[INFO] split_audit: {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
