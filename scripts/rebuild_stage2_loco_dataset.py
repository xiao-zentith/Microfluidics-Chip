#!/usr/bin/env python3
"""
Stage2 anti-leak rebuild controller:
  Step0.5 raw identity pre-scan
  Step1   prepare training_all.npz
  Step2   base gate + diagnostics
  Step3   LOCO split by chip
  Step4   per-fold gate + diagnostics
  Step5   per-fold diversity warning
  Step6   manifest export
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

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
        for k in row.keys():
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_float01(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.size == 0:
        return x
    mx = float(np.nanmax(x))
    if np.isfinite(mx) and mx > 1.5:
        x = x / 255.0
    return np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)


def _bgr3_to_rgb3_batch(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 4 or int(arr.shape[-1]) != 3:
        raise RuntimeError(f"Expected (N,H,W,3), got {arr.shape}")
    return arr[:, :, :, ::-1].copy()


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


def _error_before_stats(npz_path: Path) -> Dict[str, Any]:
    payload = np.load(npz_path.resolve(), allow_pickle=True)
    if "target_in" not in payload.files or "labels" not in payload.files:
        return {
            "n_rows": 0,
            "mse_quantiles": _stats_quantiles(np.asarray([], dtype=np.float32)),
            "psnr_quantiles": _stats_quantiles(np.asarray([], dtype=np.float32)),
        }
    # Stage2 NPZ stores cv2-native BGR; keep diagnostics aligned to RGB semantics.
    x = _bgr3_to_rgb3_batch(_normalize_float01(payload["target_in"]))
    y = _bgr3_to_rgb3_batch(_normalize_float01(payload["labels"]))
    if x.shape != y.shape or x.ndim != 4:
        raise RuntimeError(f"error_before stats shape mismatch in {npz_path}: {x.shape} vs {y.shape}")
    n = int(x.shape[0])
    mse = np.mean((x - y) ** 2, axis=(1, 2, 3)).astype(np.float64)
    psnr = 10.0 * np.log10(1.0 / np.maximum(mse, 1e-12))
    return {
        "n_rows": int(n),
        "mse_quantiles": _stats_quantiles(mse),
        "psnr_quantiles": _stats_quantiles(psnr),
    }


def _chip_ids_from_npz(npz_path: Path) -> List[str]:
    payload = np.load(npz_path.resolve(), allow_pickle=True)
    if "trace_chip_id" not in payload.files:
        return []
    chips = sorted(set(str(x) for x in np.asarray(payload["trace_chip_id"]).tolist() if str(x)))
    return chips


def _val_diversity(npz_path: Path) -> Dict[str, Any]:
    payload = np.load(npz_path.resolve(), allow_pickle=True)
    n = int(payload["target_in"].shape[0]) if "target_in" in payload.files else 0
    if n <= 0:
        return {"n_val_images_dirty": 0, "n_val_parents": 0}

    chip = np.asarray(payload["trace_chip_id"]) if "trace_chip_id" in payload.files else np.asarray([""] * n, dtype=object)
    parent = (
        np.asarray(payload["trace_aug_parent_sample_id"])
        if "trace_aug_parent_sample_id" in payload.files
        else np.asarray([""] * n, dtype=object)
    )
    variant = (
        np.asarray(payload["trace_aug_variant_id"]).astype(np.int64)
        if "trace_aug_variant_id" in payload.files
        else np.zeros((n,), dtype=np.int64)
    )
    if chip.shape[0] != n:
        chip = np.asarray([""] * n, dtype=object)
    if parent.shape[0] != n:
        parent = np.asarray([""] * n, dtype=object)
    if variant.shape[0] != n:
        variant = np.zeros((n,), dtype=np.int64)

    image_keys = set()
    parent_keys = set()
    for i in range(n):
        c = str(chip[i])
        p = str(parent[i])
        v = int(variant[i])
        image_keys.add((c, p, v))
        parent_keys.add((c, p))

    return {
        "n_val_images_dirty": int(len(image_keys)),
        "n_val_parents": int(len(parent_keys)),
    }


def _run_cmd(cmd: Sequence[str], name: str, logs_dir: Path) -> int:
    logs_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(list(cmd), capture_output=True, text=True)
    (logs_dir / f"{name}.stdout.log").write_text(proc.stdout or "", encoding="utf-8")
    (logs_dir / f"{name}.stderr.log").write_text(proc.stderr or "", encoding="utf-8")
    return int(proc.returncode)


def _gate_run(
    python_bin: str,
    scripts_dir: Path,
    npz_path: Path,
    out_dir: Path,
    tau_refcopy: str,
    allow_identity_count: int,
    allow_refcopy_count: int,
    name: str,
    logs_dir: Path,
) -> Dict[str, Any]:
    cmd = [
        python_bin,
        str((scripts_dir / "gate_stage2_dataset.py").resolve()),
        "--npz",
        str(npz_path.resolve()),
        "--out-dir",
        str(out_dir.resolve()),
        "--tau-refcopy",
        str(tau_refcopy),
        "--allow-identity-count",
        str(int(allow_identity_count)),
        "--allow-refcopy-count",
        str(int(allow_refcopy_count)),
    ]
    rc = _run_cmd(cmd, name=name, logs_dir=logs_dir)
    gate_json = _read_json(out_dir / "gate_result.json")
    res_list = gate_json.get("npz_results", []) if isinstance(gate_json, dict) else []
    res = res_list[0] if res_list else {}
    return {
        "returncode": int(rc),
        "gate_result": gate_json,
        "entry": res,
        "command": cmd,
    }


def _parse_chip_list(text: str) -> List[str]:
    if not text:
        return []
    return sorted(set(x.strip() for x in str(text).split(",") if x.strip()))


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild Stage2 dataset with strict anti-leak LOCO workflow.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--augment", dest="augment", action="store_true", default=True)
    parser.add_argument("--no-augment", dest="augment", action="store_false")
    parser.add_argument("--aug-multiplier", type=int, default=2)
    parser.add_argument("--no-raw-scan", action="store_true", help="Disable Step0.5 raw identity pre-scan.")
    parser.add_argument("--dirty-glob", action="append", default=None, help="Dirty source glob. Repeatable. Default: dirty_*")
    parser.add_argument("--val-chip-ids", type=str, default="", help="Comma-separated val chips. Empty => LOCO over all chips.")
    parser.add_argument("--blocking-tau-refcopy", type=str, default="1e-4")
    parser.add_argument("--diag-tau-refcopy", type=str, default="auto:p1")
    parser.add_argument("--val-min-images-warning", type=int, default=8)
    parser.add_argument("--val-min-parents-warning", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    logs_dir = output_root / "logs"
    scripts_dir = Path(__file__).resolve().parent
    python_bin = sys.executable
    dirty_globs = list(args.dirty_glob or ["dirty_*"])

    manifest: Dict[str, Any] = {
        "started_at": datetime.now().isoformat(),
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "python": python_bin,
        "steps": {},
        "folds": [],
        "defaults": {
            "augment": bool(args.augment),
            "aug_multiplier": int(args.aug_multiplier),
            "blocking_tau_refcopy": str(args.blocking_tau_refcopy),
            "diag_tau_refcopy": str(args.diag_tau_refcopy),
            "val_min_images_warning": int(args.val_min_images_warning),
            "val_min_parents_warning": int(args.val_min_parents_warning),
            "seed": int(args.seed),
            "dirty_globs": dirty_globs,
            "raw_scan_enabled": (not bool(args.no_raw_scan)),
        },
    }

    def persist() -> None:
        _write_json(output_root / "loco_rebuild_manifest.json", manifest)

    persist()

    # Step0.5 raw pre-scan (default on, hard fail).
    if not bool(args.no_raw_scan):
        raw_scan_dir = output_root / "step0_raw_scan"
        cmd = [
            python_bin,
            str((scripts_dir / "audit_raw_identity_scan.py").resolve()),
            "--dataset-root",
            str(dataset_root),
            "--out-dir",
            str(raw_scan_dir),
            "--hard-fail",
        ]
        for g in dirty_globs:
            cmd.extend(["--dirty-glob", str(g)])
        rc = _run_cmd(cmd, name="step0_raw_scan", logs_dir=logs_dir)
        manifest["steps"]["step0_raw_scan"] = {
            "enabled": True,
            "command": cmd,
            "returncode": int(rc),
            "summary_json": str((raw_scan_dir / "raw_identity_summary.json").resolve()),
        }
        persist()
        if rc != 0:
            manifest["finished_at"] = datetime.now().isoformat()
            manifest["status"] = "FAIL"
            manifest["fail_reason"] = "step0_raw_scan_failed"
            persist()
            return 1
    else:
        manifest["steps"]["step0_raw_scan"] = {"enabled": False}
        persist()

    # Step1 prepare training_all.
    training_all = output_root / "training_all.npz"
    cmd_prepare = [
        python_bin,
        str((scripts_dir / "prepare_training_data.py").resolve()),
        str(dataset_root),
        "-o",
        str(training_all),
        "--no-debug",
        "--strict-dirty-equals-gt",
        "--matching-thr-norm",
        "1.1",
        "--crop-min-coverage",
        "0.90",
    ]
    for g in dirty_globs:
        cmd_prepare.extend(["--dirty-glob", str(g)])
    if bool(args.augment):
        cmd_prepare.extend(["--augment", "--aug-multiplier", str(int(max(0, args.aug_multiplier)))])
    else:
        cmd_prepare.extend(["--aug-multiplier", "0"])

    rc_prepare = _run_cmd(cmd_prepare, name="step1_prepare_training_all", logs_dir=logs_dir)
    manifest["steps"]["step1_prepare_training_all"] = {
        "command": cmd_prepare,
        "returncode": int(rc_prepare),
        "training_all_npz": str(training_all.resolve()),
        "dataset_summary_json": str((output_root / "dataset_summary.json").resolve()),
    }
    persist()
    if rc_prepare != 0 or (not training_all.exists()):
        manifest["finished_at"] = datetime.now().isoformat()
        manifest["status"] = "FAIL"
        manifest["fail_reason"] = "step1_prepare_failed"
        persist()
        return 1

    # Step2 base gate + non-blocking diagnostics.
    gate_block_base = _gate_run(
        python_bin=python_bin,
        scripts_dir=scripts_dir,
        npz_path=training_all,
        out_dir=output_root / "step2_gate_blocking",
        tau_refcopy=str(args.blocking_tau_refcopy),
        allow_identity_count=0,
        allow_refcopy_count=0,
        name="step2_gate_blocking_training_all",
        logs_dir=logs_dir,
    )
    gate_diag_base = _gate_run(
        python_bin=python_bin,
        scripts_dir=scripts_dir,
        npz_path=training_all,
        out_dir=output_root / "step2_gate_diag",
        tau_refcopy=str(args.diag_tau_refcopy),
        allow_identity_count=10**9,
        allow_refcopy_count=10**9,
        name="step2_gate_diag_training_all",
        logs_dir=logs_dir,
    )
    base_err_stats = _error_before_stats(training_all)
    manifest["steps"]["step2_base_gate_and_diag"] = {
        "blocking": gate_block_base,
        "diagnostic": gate_diag_base,
        "error_before_stats": base_err_stats,
    }
    persist()
    if int(gate_block_base["returncode"]) != 0:
        manifest["finished_at"] = datetime.now().isoformat()
        manifest["status"] = "FAIL"
        manifest["fail_reason"] = "step2_blocking_gate_failed"
        persist()
        return 1

    # Step3 LOCO chips.
    requested_val = _parse_chip_list(str(args.val_chip_ids))
    if requested_val:
        val_chip_ids = requested_val
    else:
        val_chip_ids = _chip_ids_from_npz(training_all)
    if not val_chip_ids:
        raise RuntimeError("No val chips found for LOCO.")

    manifest["steps"]["step3_loco_plan"] = {
        "val_chip_ids": val_chip_ids,
    }
    persist()

    fold_rows_csv: List[Dict[str, Any]] = []

    for chip in val_chip_ids:
        fold_dir = output_root / "folds" / f"val_{chip}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        cmd_split = [
            python_bin,
            str((scripts_dir / "split_stage2_holdout.py").resolve()),
            "--input-npz",
            str(training_all.resolve()),
            "--output-dir",
            str(fold_dir.resolve()),
            "--group-by-parent",
            "--strict-audit",
            "--val-chip-ids",
            str(chip),
        ]
        rc_split = _run_cmd(cmd_split, name=f"step3_split_{chip}", logs_dir=logs_dir)
        split_audit = _read_json(fold_dir / "split_audit.json")
        if rc_split != 0:
            manifest["folds"].append(
                {
                    "fold_chip_id": chip,
                    "split_returncode": int(rc_split),
                    "split_audit_json": str((fold_dir / "split_audit.json").resolve()),
                    "status": "FAIL",
                    "fail_reason": "split_failed",
                }
            )
            persist()
            manifest["finished_at"] = datetime.now().isoformat()
            manifest["status"] = "FAIL"
            manifest["fail_reason"] = f"step3_split_failed_{chip}"
            persist()
            return 1

        if not bool(split_audit.get("is_leak_free", False)):
            manifest["folds"].append(
                {
                    "fold_chip_id": chip,
                    "split_returncode": int(rc_split),
                    "split_is_leak_free": False,
                    "status": "FAIL",
                    "fail_reason": "split_not_leak_free",
                }
            )
            persist()
            manifest["finished_at"] = datetime.now().isoformat()
            manifest["status"] = "FAIL"
            manifest["fail_reason"] = f"step3_split_not_leak_free_{chip}"
            persist()
            return 1

        if bool(split_audit.get("val_real_empty", False)):
            manifest["folds"].append(
                {
                    "fold_chip_id": chip,
                    "split_returncode": int(rc_split),
                    "split_is_leak_free": bool(split_audit.get("is_leak_free", False)),
                    "val_real_empty": True,
                    "val_real_empty_reason": split_audit.get("val_real_empty_reason"),
                    "status": "FAIL",
                    "fail_reason": "val_real_empty",
                }
            )
            persist()
            manifest["finished_at"] = datetime.now().isoformat()
            manifest["status"] = "FAIL"
            manifest["fail_reason"] = f"step3_val_real_empty_{chip}"
            persist()
            return 1

        train_mix = fold_dir / "train_mix.npz"
        val_real = fold_dir / "val_real.npz"
        train_aug = fold_dir / "train_aug.npz"
        if not (train_mix.exists() and val_real.exists() and train_aug.exists()):
            raise RuntimeError(f"Fold files missing for chip={chip}: expected train_aug/train_mix/val_real.")

        # Step4 gate per fold.
        gate_block_train = _gate_run(
            python_bin=python_bin,
            scripts_dir=scripts_dir,
            npz_path=train_mix,
            out_dir=fold_dir / "gate_blocking_train_mix",
            tau_refcopy=str(args.blocking_tau_refcopy),
            allow_identity_count=0,
            allow_refcopy_count=0,
            name=f"step4_gate_block_train_{chip}",
            logs_dir=logs_dir,
        )
        gate_block_val = _gate_run(
            python_bin=python_bin,
            scripts_dir=scripts_dir,
            npz_path=val_real,
            out_dir=fold_dir / "gate_blocking_val_real",
            tau_refcopy=str(args.blocking_tau_refcopy),
            allow_identity_count=0,
            allow_refcopy_count=0,
            name=f"step4_gate_block_val_{chip}",
            logs_dir=logs_dir,
        )
        if int(gate_block_train["returncode"]) != 0 or int(gate_block_val["returncode"]) != 0:
            manifest["folds"].append(
                {
                    "fold_chip_id": chip,
                    "status": "FAIL",
                    "fail_reason": "step4_blocking_gate_failed",
                    "gate_blocking_train_returncode": int(gate_block_train["returncode"]),
                    "gate_blocking_val_returncode": int(gate_block_val["returncode"]),
                }
            )
            persist()
            manifest["finished_at"] = datetime.now().isoformat()
            manifest["status"] = "FAIL"
            manifest["fail_reason"] = f"step4_blocking_gate_failed_{chip}"
            persist()
            return 1

        gate_diag_train = _gate_run(
            python_bin=python_bin,
            scripts_dir=scripts_dir,
            npz_path=train_mix,
            out_dir=fold_dir / "gate_diag_train_mix",
            tau_refcopy=str(args.diag_tau_refcopy),
            allow_identity_count=10**9,
            allow_refcopy_count=10**9,
            name=f"step4_gate_diag_train_{chip}",
            logs_dir=logs_dir,
        )
        gate_diag_val = _gate_run(
            python_bin=python_bin,
            scripts_dir=scripts_dir,
            npz_path=val_real,
            out_dir=fold_dir / "gate_diag_val_real",
            tau_refcopy=str(args.diag_tau_refcopy),
            allow_identity_count=10**9,
            allow_refcopy_count=10**9,
            name=f"step4_gate_diag_val_{chip}",
            logs_dir=logs_dir,
        )

        # Step5 diagnostics and diversity warning.
        err_stats_val = _error_before_stats(val_real)
        div = _val_diversity(val_real)
        n_val_images_dirty = int(div["n_val_images_dirty"])
        n_val_parents = int(div["n_val_parents"])
        val_size_warning = bool(
            (n_val_images_dirty < int(args.val_min_images_warning))
            or (n_val_parents < int(args.val_min_parents_warning))
        )

        fold_record = {
            "fold_chip_id": chip,
            "status": "PASS",
            "split_is_leak_free": bool(split_audit.get("is_leak_free", False)),
            "n_train_aug_rows": int(np.load(train_aug, allow_pickle=True)["target_in"].shape[0]),
            "n_train_mix_rows": int(np.load(train_mix, allow_pickle=True)["target_in"].shape[0]),
            "n_val_real_rows": int(np.load(val_real, allow_pickle=True)["target_in"].shape[0]),
            "n_val_images_dirty": int(n_val_images_dirty),
            "n_val_parents": int(n_val_parents),
            "val_size_warning": bool(val_size_warning),
            "identity_near_zero_train": int(gate_block_train["entry"].get("near_zero_count", -1)),
            "identity_near_zero_val": int(gate_block_val["entry"].get("near_zero_count", -1)),
            "gate_blocking_status_train": ("PASS" if int(gate_block_train["returncode"]) == 0 else "FAIL"),
            "gate_blocking_status_val": ("PASS" if int(gate_block_val["returncode"]) == 0 else "FAIL"),
            "gate_diag_tau_percentile_train": gate_diag_train["entry"].get("tau_refcopy_percentile"),
            "gate_diag_tau_percentile_val": gate_diag_val["entry"].get("tau_refcopy_percentile"),
            "val_error_before_mse_quantiles": err_stats_val["mse_quantiles"],
            "val_error_before_psnr_quantiles": err_stats_val["psnr_quantiles"],
            "sha1_train_mix": _sha1_file(train_mix),
            "sha1_val_real": _sha1_file(val_real),
            "commands": {
                "split": cmd_split,
                "gate_blocking_train": gate_block_train["command"],
                "gate_blocking_val": gate_block_val["command"],
                "gate_diag_train": gate_diag_train["command"],
                "gate_diag_val": gate_diag_val["command"],
            },
            "paths": {
                "fold_dir": str(fold_dir.resolve()),
                "split_audit_json": str((fold_dir / "split_audit.json").resolve()),
                "train_aug_npz": str(train_aug.resolve()),
                "train_mix_npz": str(train_mix.resolve()),
                "val_real_npz": str(val_real.resolve()),
                "gate_blocking_train_json": str((fold_dir / "gate_blocking_train_mix" / "gate_result.json").resolve()),
                "gate_blocking_val_json": str((fold_dir / "gate_blocking_val_real" / "gate_result.json").resolve()),
                "gate_diag_train_json": str((fold_dir / "gate_diag_train_mix" / "gate_result.json").resolve()),
                "gate_diag_val_json": str((fold_dir / "gate_diag_val_real" / "gate_result.json").resolve()),
            },
        }
        _write_json(fold_dir / "fold_manifest.json", fold_record)
        manifest["folds"].append(fold_record)
        persist()

        fold_rows_csv.append(
            {
                "fold_chip_id": chip,
                "n_train_aug_rows": fold_record["n_train_aug_rows"],
                "n_train_mix_rows": fold_record["n_train_mix_rows"],
                "n_val_real_rows": fold_record["n_val_real_rows"],
                "n_val_images_dirty": fold_record["n_val_images_dirty"],
                "n_val_parents": fold_record["n_val_parents"],
                "val_size_warning": int(fold_record["val_size_warning"]),
                "split_is_leak_free": int(fold_record["split_is_leak_free"]),
                "identity_near_zero_train": fold_record["identity_near_zero_train"],
                "identity_near_zero_val": fold_record["identity_near_zero_val"],
                "gate_blocking_status_train": fold_record["gate_blocking_status_train"],
                "gate_blocking_status_val": fold_record["gate_blocking_status_val"],
                "gate_diag_tau_percentile_train": fold_record["gate_diag_tau_percentile_train"],
                "gate_diag_tau_percentile_val": fold_record["gate_diag_tau_percentile_val"],
                "sha1_train_mix": fold_record["sha1_train_mix"],
                "sha1_val_real": fold_record["sha1_val_real"],
                "val_psnr_error_before_p50": fold_record["val_error_before_psnr_quantiles"]["p50"],
                "val_psnr_error_before_p95": fold_record["val_error_before_psnr_quantiles"]["p95"],
                "val_mse_error_before_p50": fold_record["val_error_before_mse_quantiles"]["p50"],
                "val_mse_error_before_p95": fold_record["val_error_before_mse_quantiles"]["p95"],
            }
        )

    # Step6 final manifest + CSV.
    _write_csv(output_root / "loco_rebuild_manifest.csv", fold_rows_csv)
    manifest["files"] = {
        "manifest_json": str((output_root / "loco_rebuild_manifest.json").resolve()),
        "manifest_csv": str((output_root / "loco_rebuild_manifest.csv").resolve()),
        "training_all_npz": str(training_all.resolve()),
    }
    manifest["finished_at"] = datetime.now().isoformat()
    manifest["status"] = "PASS"
    persist()

    print(f"[INFO] Rebuild completed. Folds: {len(manifest['folds'])}")
    print(f"[INFO] Manifest JSON: {output_root / 'loco_rebuild_manifest.json'}")
    print(f"[INFO] Manifest CSV:  {output_root / 'loco_rebuild_manifest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
