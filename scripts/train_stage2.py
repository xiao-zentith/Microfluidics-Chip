"""
Stage2 UNet 训练脚本

使用合成数据训练光照校正模型
"""

import os
# 修复 OpenMP 运行时冲突错误 (OMP: Error #15)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import csv
import hashlib
import json
import random
import subprocess
import sys
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Optional
import typer
import numpy as np
from click.core import ParameterSource
from rich.console import Console

from microfluidics_chip.stage2_correction.models.dual_stream_unet import RefGuidedUNet
from microfluidics_chip.stage2_correction.losses import Stage2CompositeLoss
from microfluidics_chip.stage2_correction.dataset import MicrofluidicDataset
from microfluidics_chip.stage2_correction.trainer import train_model
from microfluidics_chip.core.logger import setup_logger, get_logger

app = typer.Typer()
console = Console()
logger = get_logger("scripts.train_stage2")

LOSS_PRESETS = {
    "baseline": {"lambda_cos": 0.2, "lambda_ratio": 0.0, "lambda_logratio": 0.0},
    "baseline_plus_pseudoratio": {"lambda_cos": 0.2, "lambda_ratio": 0.01, "lambda_logratio": 0.0},
    "mse_only": {"lambda_cos": 0.0, "lambda_ratio": 0.0, "lambda_logratio": 0.0},
    "mse_plus_pseudoratio": {"lambda_cos": 0.0, "lambda_ratio": 0.01, "lambda_logratio": 0.0},
    "baseline_plus_logratio": {"lambda_cos": 0.2, "lambda_ratio": 0.0, "lambda_logratio": 0.01},
    "mse_plus_logratio": {"lambda_cos": 0.0, "lambda_ratio": 0.0, "lambda_logratio": 0.01},
    "baseline_plus_both_ratios": {"lambda_cos": 0.2, "lambda_ratio": 0.01, "lambda_logratio": 0.01},
}


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_history_csv(path: Path, history: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    list_keys = [k for k, v in history.items() if isinstance(v, list)]
    if not list_keys:
        path.write_text("", encoding="utf-8")
        return
    n = max((len(history[k]) for k in list_keys), default=0)
    fields = ["epoch"] + sorted(list_keys)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i in range(n):
            row = {"epoch": int(i + 1)}
            for k in list_keys:
                vals = history[k]
                row[k] = vals[i] if i < len(vals) else None
            w.writerow(row)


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
    max_v = float(np.nanmax(x))
    if np.isfinite(max_v) and max_v > 1.5:
        x = x / 255.0
    return np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)


def _identity_near_zero_count(npz_path: Path, thr: float = 1e-6) -> int:
    payload = np.load(npz_path.resolve(), allow_pickle=True)
    if "target_in" not in payload.files or "labels" not in payload.files:
        return -1
    x = _normalize_float01(payload["target_in"])
    y = _normalize_float01(payload["labels"])
    if x.shape != y.shape or x.ndim != 4:
        return -1
    diff = np.abs(x - y)
    max_abs = diff.reshape(diff.shape[0], -1).max(axis=1)
    return int(np.sum(max_abs < float(thr)))


def _chip_ids_from_npz(npz_path: Path) -> list[str]:
    payload = np.load(npz_path.resolve(), allow_pickle=True)
    if "trace_chip_id" not in payload.files:
        return []
    arr = np.asarray(payload["trace_chip_id"])
    return sorted(set(str(x) for x in arr.tolist() if str(x)))


def _git_commit_hash() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        return str(out)
    except Exception:
        return "unknown"


def _run_dataset_gate(train_npz: Path, val_npz: Optional[Path], out_dir: Path) -> None:
    gate_script = Path(__file__).resolve().parent / "gate_stage2_dataset.py"
    gate_out = out_dir / "gate_pretrain"
    cmd = [
        sys.executable,
        str(gate_script),
        "--out-dir",
        str(gate_out),
        "--npz",
        str(train_npz.resolve()),
    ]
    if val_npz is not None:
        cmd.extend(["--npz", str(val_npz.resolve())])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout.rstrip())
    if proc.stderr:
        print(proc.stderr.rstrip())
    if proc.returncode != 0:
        raise RuntimeError(f"Dataset gate failed before train. See {gate_out / 'gate_result.json'}")


def _resolve_effective_lambdas(
    ctx: typer.Context,
    loss_preset: str,
    lambda_cos: float,
    lambda_ratio: Optional[float],
    lambda_logratio: Optional[float],
) -> dict:
    if loss_preset not in LOSS_PRESETS:
        raise ValueError(f"Unknown --loss-preset: {loss_preset}. choices={sorted(LOSS_PRESETS.keys())}")

    eff = dict(LOSS_PRESETS[loss_preset])

    def _is_cmdline(name: str) -> bool:
        return ctx.get_parameter_source(name) == ParameterSource.COMMANDLINE

    if _is_cmdline("lambda_cos"):
        eff["lambda_cos"] = float(lambda_cos)
    if _is_cmdline("lambda_ratio") and lambda_ratio is not None:
        eff["lambda_ratio"] = float(lambda_ratio)
    if _is_cmdline("lambda_logratio") and lambda_logratio is not None:
        eff["lambda_logratio"] = float(lambda_logratio)
    return eff


@app.command()
def main(
    ctx: typer.Context,
    npz_path: Path = typer.Argument(..., help="合成数据npz文件路径"),
    val_npz_path: Optional[Path] = typer.Option(None, "--val-npz", help="验证集NPZ（可选，提供后不再二次切分）"),
    output_dir: Path = typer.Option("data/experiments/stage2_training", "--output", "-o", help="训练输出目录"),
    epochs: int = typer.Option(300, "--epochs", "-e", help="训练轮数"),
    batch_size: int = typer.Option(32, "--batch-size", "-b", help="批次大小"),
    lr: float = typer.Option(1e-4, "--lr", help="学习率"),
    device: str = typer.Option("cuda", "--device", "-d", help="设备 (cuda/cpu)"),
    roi_radius: int = typer.Option(20, "--roi-radius", help="ROI半径"),
    edge_weight: float = typer.Option(0.3, "--edge-weight", help="边缘权重"),
    loss_preset: str = typer.Option("baseline", "--loss-preset", help="loss preset"),
    lambda_cos: float = typer.Option(0.2, "--lambda-cos", help="余弦损失权重"),
    lambda_ratio: Optional[float] = typer.Option(None, "--lambda-ratio", help="pseudo-ratio loss权重（显式传入时覆盖preset）"),
    lambda_logratio: Optional[float] = typer.Option(None, "--lambda-logratio", help="log-ratio loss权重（显式传入时覆盖preset）"),
    ratio_eps: float = typer.Option(1e-4, "--ratio-eps", help="ratio/logratio 数值稳定 epsilon"),
    ratio_weight_mode: str = typer.Option("none", "--ratio-weight-mode", help="none|sum_gt|sum_gt_pow"),
    ratio_gamma: float = typer.Option(1.0, "--ratio-gamma", help="ratio weight gamma (sum_gt_pow)"),
    ratio_valid_min_g: float = typer.Option(0.02, "--ratio-valid-min-g", help="ratio/logratio valid门控阈值(G_gt>=x)"),
    use_roi_mask: bool = typer.Option(True, "--use-roi-mask/--no-use-roi-mask", help="ratio/mse 是否使用 ROI mask"),
    augment: bool = typer.Option(False, "--augment/--no-augment", help="启用训练集在线几何增强"),
    rotate90: bool = typer.Option(True, "--rotate90/--no-rotate90", help="在线增强是否启用90°旋转（仅augment=ON时生效）"),
    gate_before_train: bool = typer.Option(True, "--gate-before-train/--no-gate-before-train", help="Train-start dataset gate."),
    allow_train_val_chip_overlap: bool = typer.Option(
        False,
        "--allow-train-val-chip-overlap/--no-allow-train-val-chip-overlap",
        help="Allow train/val chip overlap (audit-only, leaky control).",
    ),
    seed: int = typer.Option(42, "--seed", help="随机种子（审计与复现）"),
    num_workers: int = typer.Option(4, "--workers", "-w", help="数据加载器线程数"),
    visualize_every: int = typer.Option(5, "--visualize-every", help="可视化间隔"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="详细日志")
):
    """
    训练 Stage2 UNet 模型
    
    示例：
        python scripts/train_stage2.py data/processed/microfluidics_v1/training.npz -o data/experiments/baseline
        python scripts/train_stage2.py data/processed/microfluidics_v1/training.npz --epochs 200 --batch-size 64
    """
    # 设置日志
    log_level = "DEBUG" if verbose else "INFO"
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(
        level=log_level,
        log_file=output_dir / "training.log"
    )
    _set_global_seed(int(seed))

    try:
        effective_lambdas = _resolve_effective_lambdas(
            ctx=ctx,
            loss_preset=str(loss_preset),
            lambda_cos=float(lambda_cos),
            lambda_ratio=lambda_ratio,
            lambda_logratio=lambda_logratio,
        )
    except ValueError as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        raise typer.Exit(code=1)
    
    console.print("[bold green]Starting Stage2 UNet Training[/bold green]")
    console.print(f"NPZ Path: {npz_path}")
    if val_npz_path is not None:
        console.print(f"Val NPZ: {val_npz_path}")
    console.print(f"Output Dir: {output_dir}")
    console.print(f"Device: {device}")
    train_rotate90 = bool(augment and rotate90)
    console.print(f"Train augment: {'ON' if augment else 'OFF'}, rotate90: {'ON' if train_rotate90 else 'OFF'}")
    console.print("Val augment: OFF (forced)")
    console.print(
        "Loss preset/effective lambdas: "
        f"{loss_preset} -> cos={effective_lambdas['lambda_cos']}, "
        f"ratio={effective_lambdas['lambda_ratio']}, logratio={effective_lambdas['lambda_logratio']}"
    )
    
    # 检查数据文件
    if not npz_path.exists():
        console.print(f"[bold red]Error: NPZ file not found: {npz_path}[/bold red]")
        raise typer.Exit(code=1)
    
    # 设置设备
    device_obj = torch.device(device if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        console.print("[yellow]Warning: CUDA not available, using CPU[/yellow]")
    
    # ==================== 加载数据 ====================
    console.print("[bold]Loading datasets...[/bold]")
    
    # 自动识别 chip-split 验证集，避免二次随机切分破坏验证
    if val_npz_path is None:
        stem = npz_path.stem
        if "train" in stem:
            candidate = npz_path.with_name(npz_path.name.replace("train", "val", 1))
            if candidate.exists():
                val_npz_path = candidate
                console.print(f"[cyan]Auto-detected val NPZ:[/cyan] {val_npz_path}")

    if val_npz_path is not None:
        if not val_npz_path.exists():
            console.print(f"[bold red]Error: Val NPZ file not found: {val_npz_path}[/bold red]")
            raise typer.Exit(code=1)
    train_abs = npz_path.resolve()
    val_abs = val_npz_path.resolve() if val_npz_path is not None else None

    if bool(gate_before_train):
        try:
            _run_dataset_gate(train_npz=train_abs, val_npz=val_abs, out_dir=output_dir)
        except Exception as e:
            console.print(f"[bold red]Error: {e}[/bold red]")
            raise typer.Exit(code=1)

    train_sha1 = _sha1_file(train_abs)
    val_sha1 = _sha1_file(val_abs) if val_abs is not None else "NA"
    train_chip_ids = _chip_ids_from_npz(train_abs)
    val_chip_ids = _chip_ids_from_npz(val_abs) if val_abs is not None else []
    chip_intersection = sorted(set(train_chip_ids) & set(val_chip_ids)) if val_abs is not None else []
    train_near_zero = _identity_near_zero_count(train_abs)
    val_near_zero = _identity_near_zero_count(val_abs) if val_abs is not None else -1

    if val_abs is not None and chip_intersection and (not bool(allow_train_val_chip_overlap)):
        console.print(f"[bold red]Error: train/val chip overlap detected: {chip_intersection}[/bold red]")
        raise typer.Exit(code=1)

    console.print(
        "[DATA-FINGERPRINT] "
        f"train_sha1={train_sha1} "
        f"val_sha1={val_sha1} "
        f"train_chips={train_chip_ids} "
        f"val_chips={val_chip_ids} "
        f"intersect={chip_intersection}"
    )

    runtime_check = {
        "train_npz_abs_path": str(train_abs),
        "val_npz_abs_path": (str(val_abs) if val_abs is not None else None),
        "train_sha1": str(train_sha1),
        "val_sha1": str(val_sha1),
        "train_chip_ids": train_chip_ids,
        "val_chip_ids": val_chip_ids,
        "chip_intersection": chip_intersection,
        "identity_near_zero_count_train": int(train_near_zero),
        "identity_near_zero_count_val": int(val_near_zero),
        "git_commit_hash": _git_commit_hash(),
        "gate_before_train": bool(gate_before_train),
        "allow_train_val_chip_overlap": bool(allow_train_val_chip_overlap),
    }
    _write_json(output_dir / "split_runtime_check.json", runtime_check)

    if val_npz_path is not None:
        train_dataset = MicrofluidicDataset(
            npz_path,
            mode='train',
            split_ratio=1.0,
            augment=bool(augment),
            rotate90=bool(rotate90),
        )
        val_dataset = MicrofluidicDataset(
            val_npz_path,
            mode='val',
            split_ratio=0.0,
            augment=False,
            rotate90=bool(rotate90),
        )
    else:
        train_dataset = MicrofluidicDataset(
            npz_path,
            mode='train',
            split_ratio=0.9,
            augment=bool(augment),
            rotate90=bool(rotate90),
        )
        val_dataset = MicrofluidicDataset(
            npz_path,
            mode='val',
            split_ratio=0.9,
            augment=False,
            rotate90=bool(rotate90),
        )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda")
    )
    
    val_workers = 0 if num_workers <= 0 else max(1, num_workers // 2)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=(device == "cuda")
    )
    
    console.print(f"Train samples: {len(train_dataset)}")
    console.print(f"Val samples: {len(val_dataset)}")
    if len(train_dataset) < 1:
        console.print("[bold red]Error: Train dataset is empty.[/bold red]")
        raise typer.Exit(code=1)

    # 防呆：在训练开始前检查 ref 通道维
    first_batch = next(iter(train_loader))
    ref_channels = int(first_batch[1].shape[1])
    console.print(f"ref_in channels: expected 9, got {ref_channels}")
    if ref_channels != 9:
        console.print("[bold red]Error: ref_in channel mismatch. Abort training.[/bold red]")
        raise typer.Exit(code=1)
    
    # ==================== 初始化模型 ====================
    console.print("[bold]Initializing model...[/bold]")
    
    model = RefGuidedUNet(
        signal_channels=3,
        ref_channels=9,
        out_channels=3,
        features=[64, 128, 256, 512]
    ).to(device_obj)
    console.print("Model in_channels: signal=3, ref=9, total=12")
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    console.print(f"Total parameters: {total_params:,}")
    console.print(f"Trainable parameters: {trainable_params:,}")
    
    # ==================== 损失函数 ====================
    criterion = Stage2CompositeLoss(
        roi_radius=roi_radius,
        edge_weight=edge_weight,
        lambda_cos=effective_lambdas["lambda_cos"],
        lambda_ratio=effective_lambdas["lambda_ratio"],
        lambda_logratio=effective_lambdas["lambda_logratio"],
        ratio_eps=ratio_eps,
        ratio_weight_mode=ratio_weight_mode,
        ratio_gamma=ratio_gamma,
        use_roi_mask=use_roi_mask,
        ratio_valid_min_g=ratio_valid_min_g,
        cosine_scope="full",
    ).to(device_obj)
    
    console.print(
        "Loss: Composite "
        f"(preset={loss_preset}, roi_radius={roi_radius}, edge={edge_weight}, "
        f"lambda_cos={effective_lambdas['lambda_cos']}, lambda_ratio={effective_lambdas['lambda_ratio']}, "
        f"lambda_logratio={effective_lambdas['lambda_logratio']}, ratio_eps={ratio_eps}, "
        f"ratio_weight_mode={ratio_weight_mode}, ratio_gamma={ratio_gamma}, "
        f"ratio_valid_min_g={ratio_valid_min_g}, use_roi_mask={use_roi_mask})"
    )

    run_config = {
        "command_line": " ".join(sys.argv),
        "seed": int(seed),
        "device": str(device_obj),
        "git_commit_hash": _git_commit_hash(),
        "paths": {
            "train_npz": str(train_abs),
            "val_npz": (str(val_abs) if val_abs is not None else None),
            "output_dir": str(output_dir.resolve()),
        },
        "data_fingerprint": runtime_check,
        "data": {
            "train_samples": int(len(train_dataset)),
            "val_samples": int(len(val_dataset)),
            "augment_train": bool(augment),
            "rotate90_train": bool(train_rotate90),
            "augment_val_forced_off": True,
            "gate_before_train": bool(gate_before_train),
            "allow_train_val_chip_overlap": bool(allow_train_val_chip_overlap),
        },
        "loss": {
            "preset": str(loss_preset),
            "lambda_cos_effective": float(effective_lambdas["lambda_cos"]),
            "lambda_ratio_effective": float(effective_lambdas["lambda_ratio"]),
            "lambda_logratio_effective": float(effective_lambdas["lambda_logratio"]),
            "lambda_cos_input": float(lambda_cos),
            "lambda_ratio_input": (None if lambda_ratio is None else float(lambda_ratio)),
            "lambda_logratio_input": (None if lambda_logratio is None else float(lambda_logratio)),
            "ratio_eps": float(ratio_eps),
            "ratio_weight_mode": str(ratio_weight_mode),
            "ratio_gamma": float(ratio_gamma),
            "ratio_valid_min_g": float(ratio_valid_min_g),
            "use_roi_mask": bool(use_roi_mask),
            "roi_radius": int(roi_radius),
            "edge_weight": float(edge_weight),
            "cosine_scope": "full",
        },
        "optimizer": {
            "lr": float(lr),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
        },
    }
    _write_json(output_dir / "run_config.json", run_config)
    
    # ==================== 训练 ====================
    console.print("[bold]Starting training...[/bold]")
    
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        device=device_obj,
        epochs=epochs,
        lr=lr,
        save_dir=output_dir,
        visualize_every=visualize_every
    )
    
    # ==================== 汇总 ====================
    history_payload = history.get("history", {})
    _write_json(output_dir / "metrics_history.json", history_payload)
    _write_history_csv(output_dir / "metrics_history.csv", history_payload)

    console.print("\n[bold green]Training Complete![/bold green]")
    best_roi = float(history.get('best_psnr_roi', history.get('best_psnr', float('nan'))))
    best_full = float(history.get('best_psnr_full_at_best', float('nan')))
    console.print(f"Best ROI-PSNR: {best_roi:.2f} dB (Epoch {history['best_epoch']})")
    if torch.isfinite(torch.tensor(best_full)):
        console.print(f"Full-PSNR at best ROI epoch: {best_full:.2f} dB")
    console.print(f"Model saved to: {output_dir / 'best_model.pth'}")
    console.print(f"Run config: {output_dir / 'run_config.json'}")
    console.print(f"History JSON: {output_dir / 'metrics_history.json'}")
    console.print(f"History CSV: {output_dir / 'metrics_history.csv'}")


if __name__ == "__main__":
    app()
