"""Minimal CLI mainline for Stage1-lite + Stage2."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer
from click.core import ParameterSource
from rich.console import Console
from rich.table import Table

from ..core.config import MicrofluidicsConfig, get_default_config, load_config_from_yaml, merge_configs
from ..core.logger import setup_logger
from ..pipelines.stage1_lite import run_stage1_lite, run_stage1_lite_batch
from ..pipelines.stage2 import run_stage2, run_stage2_batch

app = typer.Typer(
    name="microfluidics-chip",
    help="Microfluidics minimal pipeline: stage1-lite -> stage2 -> train-stage2",
    add_completion=False,
)
console = Console()


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _maybe_force_cpu_for_stage1(cfg: MicrofluidicsConfig) -> None:
    if str(cfg.stage1.yolo.device).lower() == "cuda" and not _cuda_available():
        console.print("[yellow]CUDA unavailable, stage1-lite uses CPU.[/yellow]")
        cfg.stage1.yolo.device = "cpu"


def _maybe_force_cpu_for_stage2(cfg: MicrofluidicsConfig) -> None:
    if str(cfg.stage2.model.device).lower() == "cuda" and not _cuda_available():
        console.print("[yellow]CUDA unavailable, stage2 uses CPU.[/yellow]")
        cfg.stage2.model.device = "cpu"


def _resolve_default_yaml_path() -> Optional[Path]:
    candidates = [
        Path.cwd() / "configs" / "default.yaml",
        Path(__file__).resolve().parents[3] / "configs" / "default.yaml",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def load_merged_config(config_path: Optional[Path]) -> MicrofluidicsConfig:
    default_yaml = _resolve_default_yaml_path()
    if default_yaml is not None:
        default_cfg = load_config_from_yaml(default_yaml)
    else:
        default_cfg = get_default_config()

    if config_path and config_path.exists():
        user_cfg = load_config_from_yaml(config_path)
        return merge_configs(default_cfg, user_cfg)
    return default_cfg


@app.command(name="stage1-lite")
def stage1_lite_command(
    raw_image: Path = typer.Argument(..., help="Raw image path"),
    output_dir: Path = typer.Option("runs/stage1_lite", "--output", "-o", help="Output root"),
    chip_id: Optional[str] = typer.Option(None, "--chip-id", help="Run ID (default: image stem)"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c", help="Config YAML"),
    margin_ratio: float = typer.Option(0.15, "--margin-ratio", help="Crop margin ratio on bbox size"),
    order_policy: str = typer.Option(
        "confidence_desc",
        "--order-policy",
        help="detection_order policy: confidence_desc|model_order",
    ),
    dedup_center_eps_px: float = typer.Option(8.0, "--dedup-center-eps-px", help="Center dedup eps (0=disable)"),
    save_debug: bool = typer.Option(True, "--save-debug/--no-save-debug", help="Save debug overlay"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose log"),
):
    chip = chip_id or raw_image.stem
    setup_logger(level=("DEBUG" if verbose else "INFO"), log_file=output_dir / chip / "stage1_lite.log")
    cfg = load_merged_config(config_file)
    _maybe_force_cpu_for_stage1(cfg)

    try:
        out = run_stage1_lite(
            chip_id=chip,
            raw_image_path=raw_image,
            output_dir=output_dir,
            config=cfg.stage1,
            margin_ratio=margin_ratio,
            detection_order_policy=order_policy,
            dedup_center_eps_px=dedup_center_eps_px,
            save_debug=save_debug,
        )

        t = Table(title=f"Stage1-lite: {chip}")
        t.add_column("Key", style="cyan")
        t.add_column("Value", style="green")
        t.add_row("status", str(out.stage1_status))
        t.add_row("skip_reason", str(out.skip_reason))
        t.add_row("num_chambers", str(out.num_chambers))
        t.add_row("blank_index", str(out.blank_index))
        t.add_row("slice_order", str(out.slice_order))
        t.add_row("output_dir", str(output_dir / chip))
        console.print(t)
    except Exception as exc:
        console.print(f"[bold red]Stage1-lite failed: {exc}[/bold red]")
        raise typer.Exit(code=1)


@app.command(name="stage1-lite-batch")
def stage1_lite_batch_command(
    input_dir: Path = typer.Argument(..., help="Input directory (recursive image scan)"),
    output_dir: Path = typer.Option("runs/stage1_lite", "--output", "-o", help="Output root"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c", help="Config YAML"),
    margin_ratio: float = typer.Option(0.15, "--margin-ratio", help="Crop margin ratio on bbox size"),
    order_policy: str = typer.Option(
        "confidence_desc",
        "--order-policy",
        help="detection_order policy: confidence_desc|model_order",
    ),
    dedup_center_eps_px: float = typer.Option(8.0, "--dedup-center-eps-px", help="Center dedup eps (0=disable)"),
    max_samples: int = typer.Option(0, "--max-samples", help="0=all"),
    save_debug: bool = typer.Option(True, "--save-debug/--no-save-debug", help="Save debug overlay"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose log"),
):
    setup_logger(level=("DEBUG" if verbose else "INFO"), log_file=output_dir / "stage1_lite_batch.log")
    cfg = load_merged_config(config_file)
    _maybe_force_cpu_for_stage1(cfg)

    try:
        outs = run_stage1_lite_batch(
            input_dir=input_dir,
            output_dir=output_dir,
            config=cfg.stage1,
            margin_ratio=margin_ratio,
            detection_order_policy=order_policy,
            dedup_center_eps_px=dedup_center_eps_px,
            save_debug=save_debug,
            max_samples=max_samples,
        )
        n_pass = sum(1 for o in outs if str(o.stage1_status) == "pass")
        n_skip = sum(1 for o in outs if str(o.stage1_status) != "pass")
        console.print(f"[green]Stage1-lite batch complete[/green] total={len(outs)} pass={n_pass} skip={n_skip}")
    except Exception as exc:
        console.print(f"[bold red]Stage1-lite batch failed: {exc}[/bold red]")
        raise typer.Exit(code=1)


@app.command(name="stage2")
def stage2_command(
    stage1_run_dir: Path = typer.Argument(..., help="Stage1 run directory"),
    output_dir: Path = typer.Option("runs/stage2", "--output", "-o", help="Output directory"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c", help="Config file"),
    allow_suspect: bool = typer.Option(False, "--allow-suspect", help="Allow gate-fail samples to continue"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose log"),
):
    chip_id = stage1_run_dir.name
    setup_logger(level=("DEBUG" if verbose else "INFO"), log_file=output_dir / chip_id / "stage2.log")

    cfg = load_merged_config(config_file)
    _maybe_force_cpu_for_stage2(cfg)
    if allow_suspect:
        cfg.stage2.geometry_gate_allow_suspect = True

    try:
        out = run_stage2(stage1_run_dir=stage1_run_dir, output_dir=output_dir, config=cfg.stage2)
        t = Table(title=f"Stage2: {chip_id}")
        t.add_column("Key", style="cyan")
        t.add_column("Value", style="green")
        t.add_row("processing_time", f"{out.processing_time:.2f}s")
        t.add_row("output_dir", str(output_dir / chip_id))
        console.print(t)
    except Exception as exc:
        console.print(f"[bold red]Stage2 failed: {exc}[/bold red]")
        raise typer.Exit(code=1)


@app.command(name="stage2-batch")
def stage2_batch_command(
    stage1_output_dir: Path = typer.Argument(..., help="Stage1 output root"),
    output_dir: Path = typer.Option("runs/stage2", "--output", "-o", help="Output directory"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c", help="Config file"),
    allow_suspect: bool = typer.Option(False, "--allow-suspect", help="Allow gate-fail samples to continue"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose log"),
):
    setup_logger(level=("DEBUG" if verbose else "INFO"), log_file=output_dir / "stage2_batch.log")
    cfg = load_merged_config(config_file)
    _maybe_force_cpu_for_stage2(cfg)
    if allow_suspect:
        cfg.stage2.geometry_gate_allow_suspect = True

    try:
        outs = run_stage2_batch(stage1_output_dir=stage1_output_dir, output_dir=output_dir, config=cfg.stage2)
        console.print(f"[green]Stage2 batch complete[/green] processed={len(outs)}")
    except Exception as exc:
        console.print(f"[bold red]Stage2 batch failed: {exc}[/bold red]")
        raise typer.Exit(code=1)


@app.command(name="train-stage2")
def train_stage2_command(
    ctx: typer.Context,
    npz_path: Path = typer.Argument(..., help="Training NPZ path"),
    output_dir: Path = typer.Option("data/experiments/stage2_training", "--output", "-o", help="Output dir"),
    epochs: int = typer.Option(300, "--epochs", "-e", help="Epochs"),
    batch_size: int = typer.Option(32, "--batch-size", "-b", help="Batch size"),
    lr: float = typer.Option(1e-4, "--lr", help="Learning rate"),
    device: str = typer.Option("cuda", "--device", help="cuda/cpu"),
    loss_preset: str = typer.Option("baseline", "--loss-preset", help="Loss preset"),
    lambda_cos: float = typer.Option(0.2, "--lambda-cos", help="Cosine loss weight"),
    lambda_ratio: Optional[float] = typer.Option(None, "--lambda-ratio", help="Pseudo-ratio loss weight"),
    lambda_logratio: Optional[float] = typer.Option(None, "--lambda-logratio", help="Log-ratio loss weight"),
    ratio_eps: float = typer.Option(1e-4, "--ratio-eps", help="Ratio epsilon"),
    ratio_weight_mode: str = typer.Option("none", "--ratio-weight-mode", help="Ratio weight mode"),
    ratio_gamma: float = typer.Option(1.0, "--ratio-gamma", help="Ratio gamma"),
    ratio_valid_min_g: float = typer.Option(0.02, "--ratio-valid-min-g", help="Ratio valid gate threshold"),
    use_roi_mask: bool = typer.Option(True, "--use-roi-mask/--no-use-roi-mask", help="Enable ROI mask in loss"),
    augment: bool = typer.Option(False, "--augment/--no-augment", help="Enable online geometric augmentation for train split"),
    rotate90: bool = typer.Option(True, "--rotate90/--no-rotate90", help="Enable 90deg rotation when augment is ON"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose log"),
):
    """Training entrypoint wrapper (delegates to scripts/train_stage2.py)."""
    repo_root = Path(__file__).resolve().parents[3]
    script = repo_root / "scripts" / "train_stage2.py"
    if not script.exists():
        console.print(f"[bold red]Missing training script: {script}[/bold red]")
        raise typer.Exit(code=1)

    cmd = [
        sys.executable,
        str(script),
        str(npz_path),
        "--output",
        str(output_dir),
        "--epochs",
        str(int(epochs)),
        "--batch-size",
        str(int(batch_size)),
        "--lr",
        str(float(lr)),
        "--device",
        str(device),
        "--loss-preset",
        str(loss_preset),
        "--ratio-eps",
        str(float(ratio_eps)),
        "--ratio-weight-mode",
        str(ratio_weight_mode),
        "--ratio-gamma",
        str(float(ratio_gamma)),
        "--ratio-valid-min-g",
        str(float(ratio_valid_min_g)),
        "--seed",
        str(int(seed)),
    ]
    if ctx.get_parameter_source("lambda_cos") == ParameterSource.COMMANDLINE:
        cmd.extend(["--lambda-cos", str(float(lambda_cos))])
    if lambda_ratio is not None:
        cmd.extend(["--lambda-ratio", str(float(lambda_ratio))])
    if lambda_logratio is not None:
        cmd.extend(["--lambda-logratio", str(float(lambda_logratio))])
    cmd.append("--use-roi-mask" if use_roi_mask else "--no-use-roi-mask")
    cmd.append("--augment" if augment else "--no-augment")
    cmd.append("--rotate90" if rotate90 else "--no-rotate90")
    if verbose:
        cmd.append("--verbose")

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        console.print(f"[bold red]train-stage2 failed with code {exc.returncode}[/bold red]")
        raise typer.Exit(code=exc.returncode)


if __name__ == "__main__":
    app()
