#!/usr/bin/env python3
"""
Run Stage2 ablation experiments from one YAML config.

Pipeline per experiment:
1) train: scripts/train_stage2.py
2) eval : scripts/eval_stage2_roi_metrics.py
3) summary (once): scripts/summarize_stage2_ablation.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml


@dataclass
class ExpResult:
    name: str
    run_dir: str
    status: str
    train_done: bool
    eval_done: bool
    error: Optional[str] = None


def _load_yaml(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _resolve_path(text: str, repo_root: Path) -> Path:
    p = Path(text)
    if p.is_absolute():
        return p
    return (repo_root / p).resolve()


def _run_cmd(
    cmd: Sequence[str],
    env: Dict[str, str],
    cwd: Path,
    dry_run: bool,
) -> None:
    cmd_str = " ".join(cmd)
    print(f"[CMD] {cmd_str}")
    if dry_run:
        return
    subprocess.run(list(cmd), check=True, env=env, cwd=str(cwd))


def _append_if_present(cmd: List[str], flag: str, payload: Dict[str, Any], key: str) -> None:
    if key in payload and payload[key] is not None:
        cmd.extend([flag, str(payload[key])])


def _build_train_cmd(
    *,
    repo_root: Path,
    train_npz: Path,
    val_npz: Path,
    run_dir: Path,
    runtime: Dict[str, Any],
    exp: Dict[str, Any],
) -> List[str]:
    cmd = [
        sys.executable,
        str((repo_root / "scripts" / "train_stage2.py").resolve()),
        str(train_npz),
        "--val-npz",
        str(val_npz),
        "--output",
        str(run_dir),
        "--epochs",
        str(int(runtime.get("epochs", 300))),
        "--batch-size",
        str(int(runtime.get("batch_size", 32))),
        "--workers",
        str(int(runtime.get("workers", 0))),
        "--device",
        str(runtime.get("device", "cuda")),
        "--seed",
        str(int(runtime.get("seed", 42))),
        "--loss-preset",
        str(exp.get("loss_preset", "baseline")),
    ]

    # Keep train default OFF for strict comparability unless config says otherwise.
    use_augment = bool(exp.get("augment", runtime.get("augment", False)))
    use_rotate90 = bool(exp.get("rotate90", runtime.get("rotate90", True)))
    cmd.append("--augment" if use_augment else "--no-augment")
    cmd.append("--rotate90" if use_rotate90 else "--no-rotate90")

    # Optional overrides: explicit flags only if provided.
    _append_if_present(cmd, "--lambda-cos", exp, "lambda_cos")
    _append_if_present(cmd, "--lambda-ratio", exp, "lambda_ratio")
    _append_if_present(cmd, "--lambda-logratio", exp, "lambda_logratio")
    _append_if_present(cmd, "--ratio-eps", exp, "ratio_eps")
    _append_if_present(cmd, "--ratio-weight-mode", exp, "ratio_weight_mode")
    _append_if_present(cmd, "--ratio-gamma", exp, "ratio_gamma")
    _append_if_present(cmd, "--ratio-valid-min-g", exp, "ratio_valid_min_g")

    if "use_roi_mask" in exp:
        cmd.append("--use-roi-mask" if bool(exp["use_roi_mask"]) else "--no-use-roi-mask")

    extra_cli = exp.get("extra_cli", [])
    if extra_cli:
        if not isinstance(extra_cli, list):
            raise ValueError(f"extra_cli must be list[str], got: {type(extra_cli)}")
        cmd.extend([str(x) for x in extra_cli])
    return cmd


def _build_eval_cmd(
    *,
    repo_root: Path,
    val_npz: Path,
    run_dir: Path,
    eval_cfg: Dict[str, Any],
) -> List[str]:
    return [
        sys.executable,
        str((repo_root / "scripts" / "eval_stage2_roi_metrics.py").resolve()),
        "--npz",
        str(val_npz),
        "--weights",
        str((run_dir / "best_model.pth").resolve()),
        "--output-dir",
        str((run_dir / "eval").resolve()),
        "--device",
        str(eval_cfg.get("device", "cuda")),
        "--batch-size",
        str(int(eval_cfg.get("batch_size", 64))),
        "--roi-radius",
        str(int(eval_cfg.get("roi_radius", 20))),
        "--rg-min-g",
        str(float(eval_cfg.get("rg_min_g", 0.02))),
    ]


def _ensure_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch runner for Stage2 ablation experiments.")
    parser.add_argument("--config", type=Path, required=True, help="YAML config path")
    parser.add_argument("--only", type=str, default="", help="Comma-separated experiment names to run")
    parser.add_argument("--dry-run", action="store_true", help="Print commands only")
    parser.add_argument("--skip-existing", action="store_true", help="Skip experiment if train+eval outputs already exist")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    cfg_path = args.config.resolve()
    cfg = _load_yaml(cfg_path)

    paths_cfg = cfg.get("paths", {})
    runtime = cfg.get("runtime", {})
    eval_cfg = cfg.get("eval", {})
    summary_cfg = cfg.get("summary", {})
    experiments = cfg.get("experiments", [])

    if not experiments:
        raise ValueError("Config has empty experiments list.")

    train_sources = paths_cfg.get("train_sources", {})
    if not isinstance(train_sources, dict) or not train_sources:
        raise ValueError("paths.train_sources must be a non-empty mapping.")

    val_npz = _resolve_path(str(paths_cfg.get("val_npz", "")), repo_root)
    output_root = _resolve_path(str(paths_cfg.get("output_root", "runs/stage2_ablation_batch")), repo_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if not args.dry_run:
        _ensure_exists(val_npz, "val_npz")
        for k, v in train_sources.items():
            _ensure_exists(_resolve_path(str(v), repo_root), f"train_source[{k}]")

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    if only_set:
        experiments = [e for e in experiments if str(e.get("name", "")) in only_set]
        if not experiments:
            raise ValueError(f"No experiments matched --only={sorted(only_set)}")

    env = os.environ.copy()
    if "gpu_id" in runtime and runtime["gpu_id"] is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(runtime["gpu_id"])

    stop_on_error = bool(runtime.get("stop_on_error", True))
    skip_existing = bool(args.skip_existing or runtime.get("skip_existing", False))
    eval_enabled = bool(eval_cfg.get("enabled", True))
    summary_enabled = bool(summary_cfg.get("enabled", True))

    results: List[ExpResult] = []
    for exp in experiments:
        name = str(exp.get("name", "")).strip()
        if not name:
            raise ValueError("Each experiment must have non-empty 'name'.")
        train_source_key = str(exp.get("train_source", "")).strip()
        if train_source_key not in train_sources:
            raise ValueError(
                f"Experiment {name}: unknown train_source={train_source_key}. "
                f"choices={sorted(train_sources.keys())}"
            )

        run_dir = (output_root / name).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)

        train_npz = _resolve_path(str(train_sources[train_source_key]), repo_root)
        best_model = run_dir / "best_model.pth"
        history_json = run_dir / "metrics_history.json"
        eval_summary = run_dir / "eval" / "roi_metrics_summary.json"

        train_done = best_model.exists() and history_json.exists()
        eval_done = eval_summary.exists()

        if skip_existing and train_done and (eval_done or not eval_enabled):
            print(f"[SKIP] {name}: existing outputs detected.")
            results.append(
                ExpResult(
                    name=name,
                    run_dir=str(run_dir),
                    status="skipped_existing",
                    train_done=True,
                    eval_done=bool(eval_done),
                )
            )
            continue

        try:
            print(f"\n==== [TRAIN] {name} ====")
            train_cmd = _build_train_cmd(
                repo_root=repo_root,
                train_npz=train_npz,
                val_npz=val_npz,
                run_dir=run_dir,
                runtime=runtime,
                exp=exp,
            )
            _run_cmd(train_cmd, env=env, cwd=repo_root, dry_run=bool(args.dry_run))

            if eval_enabled:
                print(f"==== [EVAL] {name} ====")
                eval_cmd = _build_eval_cmd(
                    repo_root=repo_root,
                    val_npz=val_npz,
                    run_dir=run_dir,
                    eval_cfg=eval_cfg,
                )
                _run_cmd(eval_cmd, env=env, cwd=repo_root, dry_run=bool(args.dry_run))

            results.append(
                ExpResult(
                    name=name,
                    run_dir=str(run_dir),
                    status="ok",
                    train_done=True,
                    eval_done=bool(eval_enabled),
                )
            )
        except Exception as exc:
            print(f"[ERROR] {name}: {exc}")
            results.append(
                ExpResult(
                    name=name,
                    run_dir=str(run_dir),
                    status="failed",
                    train_done=best_model.exists() and history_json.exists(),
                    eval_done=eval_summary.exists(),
                    error=str(exc),
                )
            )
            if stop_on_error and not args.dry_run:
                break

    if summary_enabled:
        summary_csv = _resolve_path(str(summary_cfg.get("output_csv", str(output_root / "ablation_summary.csv"))), repo_root)
        print("\n==== [SUMMARY] ====")
        summary_cmd = [
            sys.executable,
            str((repo_root / "scripts" / "summarize_stage2_ablation.py").resolve()),
            "--runs-root",
            str(output_root),
            "--output",
            str(summary_csv),
        ]
        _run_cmd(summary_cmd, env=env, cwd=repo_root, dry_run=bool(args.dry_run))
    else:
        summary_csv = None

    manifest = {
        "timestamp": datetime.now().isoformat(),
        "config_path": str(cfg_path),
        "repo_root": str(repo_root),
        "dry_run": bool(args.dry_run),
        "skip_existing": bool(skip_existing),
        "stop_on_error": bool(stop_on_error),
        "summary_csv": (str(summary_csv) if summary_csv is not None else None),
        "results": [r.__dict__ for r in results],
    }
    manifest_path = output_root / "batch_run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[INFO] Batch manifest: {manifest_path}")

    n_failed = sum(1 for r in results if r.status == "failed")
    if n_failed > 0 and stop_on_error and not args.dry_run:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
