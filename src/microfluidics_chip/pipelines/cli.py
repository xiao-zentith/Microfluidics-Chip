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
    val_npz_path: Optional[Path] = typer.Option(None, "--val-npz", help="Validation NPZ path"),
    output_dir: Path = typer.Option("data/experiments/stage2_training", "--output", "-o", help="Output dir"),
    epochs: int = typer.Option(300, "--epochs", "-e", help="Epochs"),
    batch_size: int = typer.Option(32, "--batch-size", "-b", help="Batch size"),
    lr: float = typer.Option(1e-4, "--lr", help="Learning rate"),
    device: str = typer.Option("cuda", "--device", help="cuda/cpu"),
    roi_radius: int = typer.Option(20, "--roi-radius", help="ROI radius"),
    edge_weight: float = typer.Option(0.3, "--edge-weight", help="ROI edge weight"),
    loss_preset: str = typer.Option("baseline", "--loss-preset", help="Loss preset"),
    lambda_cos: float = typer.Option(0.2, "--lambda-cos", help="Cosine loss weight"),
    lambda_ratio: Optional[float] = typer.Option(None, "--lambda-ratio", help="Pseudo-ratio loss weight"),
    lambda_logratio: Optional[float] = typer.Option(None, "--lambda-logratio", help="Log-ratio loss weight"),
    lambda_delta: float = typer.Option(0.0, "--lambda-delta", help="Residual delta regularization weight"),
    lambda_ccm_reg: float = typer.Option(0.0, "--lambda-ccm-reg", help="CCM regularization weight"),
    ccm_reg_alpha_b: float = typer.Option(1.0, "--ccm-reg-alpha-b", help="CCM regularization alpha on bias term"),
    model_family: str = typer.Option("ref_unet", "--model-family", help="Model family: ref_unet|ccm_affine_v1|ccm_smallres_v1|ccm_smallres_v2"),
    ccm_sm_scale: float = typer.Option(0.1, "--ccm-sm-scale", help="CCM matrix delta scale"),
    ccm_sb_scale: float = typer.Option(0.05, "--ccm-sb-scale", help="CCM bias delta scale"),
    delta_small_scale: float = typer.Option(0.10, "--delta-small-scale", help="ccm_smallres_v1 residual amplitude scale"),
    g_guardrail_floor: float = typer.Option(0.02, "--g-guardrail-floor", help="ccm_smallres_v2 G-channel guardrail floor"),
    g_guardrail_drop_max: float = typer.Option(0.05, "--g-guardrail-drop-max", help="ccm_smallres_v2 max allowed G drop vs pred_ccm"),
    g_guardrail_enabled: bool = typer.Option(True, "--g-guardrail-enabled/--no-g-guardrail-enabled", help="Enable ccm_smallres_v2 G guardrail"),
    model_output_mode: str = typer.Option("direct", "--model-output-mode", help="Model output mode: direct|residual"),
    ratio_eps: float = typer.Option(1e-4, "--ratio-eps", help="Ratio epsilon"),
    ratio_weight_mode: str = typer.Option("none", "--ratio-weight-mode", help="Ratio weight mode"),
    ratio_gamma: float = typer.Option(1.0, "--ratio-gamma", help="Ratio gamma"),
    ratio_valid_min_g: float = typer.Option(0.02, "--ratio-valid-min-g", help="Ratio valid gate threshold"),
    use_roi_mask: bool = typer.Option(True, "--use-roi-mask/--no-use-roi-mask", help="Enable ROI mask in loss"),
    augment: bool = typer.Option(False, "--augment/--no-augment", help="Enable online geometric augmentation for train split"),
    rotate90: bool = typer.Option(True, "--rotate90/--no-rotate90", help="Enable 90deg rotation when augment is ON"),
    gate_before_train: bool = typer.Option(True, "--gate-before-train/--no-gate-before-train", help="Run dataset gate before training"),
    allow_train_val_chip_overlap: bool = typer.Option(
        False,
        "--allow-train-val-chip-overlap/--no-allow-train-val-chip-overlap",
        help="Allow train/val chip overlap (for controlled leaky experiments).",
    ),
    num_workers: int = typer.Option(4, "--workers", "-w", help="Data loader workers"),
    visualize_every: int = typer.Option(5, "--visualize-every", help="Visualization interval"),
    early_stop: bool = typer.Option(True, "--early-stop/--no-early-stop", help="Enable early stopping"),
    early_stop_patience: int = typer.Option(30, "--early-stop-patience", help="Early-stop patience"),
    early_stop_min_delta: float = typer.Option(0.01, "--early-stop-min-delta", help="Early-stop min delta"),
    early_stop_min_epochs: int = typer.Option(40, "--early-stop-min-epochs", help="Early-stop minimum epochs"),
    audit_epochs: str = typer.Option("", "--audit-epochs", help="Audit epochs, e.g. 1,3,5"),
    audit_every: int = typer.Option(0, "--audit-every", help="Audit every N epochs"),
    audit_modes: Optional[str] = typer.Option(None, "--audit-modes", help="Audit modes CSV"),
    audit_label_shuffle_mode: str = typer.Option(
        "cross_gtindex_farthest",
        "--audit-label-shuffle-mode",
        help="Audit label shuffle mode",
    ),
    audit_label_pool_npz: Optional[Path] = typer.Option(None, "--audit-label-pool-npz", help="Label cross-chip pool NPZ"),
    audit_label_pool_dir: Optional[Path] = typer.Option(None, "--audit-label-pool-dir", help="Label cross-chip pool dir"),
    audit_label_pool_allow_same_chip: bool = typer.Option(
        False,
        "--audit-label-pool-allow-same-chip/--no-audit-label-pool-allow-same-chip",
        help="Allow same-chip candidates in label pool",
    ),
    audit_label_pool_sample: str = typer.Option("farthest", "--audit-label-pool-sample", help="Label pool sample strategy"),
    audit_label_pool_topk: int = typer.Option(8, "--audit-label-pool-topk", help="Top-k for topk_farthest"),
    audit_label_pool_max_candidates: int = typer.Option(0, "--audit-label-pool-max-candidates", help="Max pool candidates per sample (0=unlimited)"),
    audit_exact_match_eps: float = typer.Option(1e-12, "--audit-exact-match-eps", help="Label exact-match epsilon"),
    audit_ref_scales: str = typer.Option("0,0.2,0.5,1.0", "--audit-ref-scales", help="Ref scale sweep CSV"),
    audit_max_batches: int = typer.Option(0, "--audit-max-batches", help="Max eval batches per audit (0=all)"),
    audit_device: str = typer.Option("same", "--audit-device", help="same|cpu|cuda"),
    audit_hard_fail: bool = typer.Option(False, "--audit-hard-fail/--no-audit-hard-fail", help="Hard-fail on audit flags"),
    audit_strict_modes: bool = typer.Option(False, "--audit-strict-modes/--no-audit-strict-modes", help="Strict mode availability"),
    audit_ref_pool_npz: Optional[Path] = typer.Option(None, "--audit-ref-pool-npz", help="Cross-chip ref pool NPZ"),
    audit_ref_pool_dir: Optional[Path] = typer.Option(None, "--audit-ref-pool-dir", help="Cross-chip ref pool dir"),
    audit_on_train_end: bool = typer.Option(True, "--audit-on-train-end/--no-audit-on-train-end", help="Audit on train end"),
    audit_on_best: bool = typer.Option(True, "--audit-on-best/--no-audit-on-best", help="Audit on best checkpoint"),
    audit_debug_repro: bool = typer.Option(False, "--audit-debug-repro/--no-audit-debug-repro", help="Run debug repro eval pair"),
    audit_repro_delta_thr_db: float = typer.Option(2.0, "--audit-repro-delta-thr-db", help="Auto debug repro delta threshold"),
    audit_ref_flag_warmup_epochs: int = typer.Option(5, "--audit-ref-flag-warmup-epochs", help="Warmup epochs for ref warning->red"),
    audit_psnr_gate_db: float = typer.Option(19.0, "--audit-psnr-gate-db", help="PSNR gate for label-shuffle red-flag"),
    sentinel_k: int = typer.Option(16, "--sentinel-k", help="Sentinel sample count"),
    sentinel_seed: int = typer.Option(123, "--sentinel-seed", help="Sentinel seed"),
    sentinel_ids_file: Optional[Path] = typer.Option(None, "--sentinel-ids-file", help="Sentinel ids file"),
    audit_ref0_max_drop_db: float = typer.Option(3.0, "--audit-ref0-max-drop-db", help="Ref0 max drop threshold"),
    audit_label_shuffle_min_drop_db_farthest: float = typer.Option(3.0, "--audit-label-shuffle-min-drop-db-farthest", help="Farthest label-shuffle min drop"),
    audit_label_shuffle_min_drop_db_pool: float = typer.Option(3.0, "--audit-label-shuffle-min-drop-db-pool", help="Pool label-shuffle min drop"),
    audit_pool_as_warn: bool = typer.Option(True, "--audit-pool-as-warn/--no-audit-pool-as-warn", help="Pool drop below threshold as warn (default)"),
    audit_label_shuffle_min_drop_db: Optional[float] = typer.Option(None, "--audit-label-shuffle-min-drop-db", help="(legacy) apply to both farthest/pool"),
    audit_signal_zero_min_drop_db: float = typer.Option(3.0, "--audit-signal-zero-min-drop-db", help="Signal-zero min drop"),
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
        "--roi-radius",
        str(int(roi_radius)),
        "--edge-weight",
        str(float(edge_weight)),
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
        "--workers",
        str(int(num_workers)),
        "--visualize-every",
        str(int(visualize_every)),
    ]
    cmd.append("--early-stop" if early_stop else "--no-early-stop")
    if ctx.get_parameter_source("early_stop_patience") == ParameterSource.COMMANDLINE:
        cmd.extend(["--early-stop-patience", str(int(early_stop_patience))])
    if ctx.get_parameter_source("early_stop_min_delta") == ParameterSource.COMMANDLINE:
        cmd.extend(["--early-stop-min-delta", str(float(early_stop_min_delta))])
    if ctx.get_parameter_source("early_stop_min_epochs") == ParameterSource.COMMANDLINE:
        cmd.extend(["--early-stop-min-epochs", str(int(early_stop_min_epochs))])
    if val_npz_path is not None:
        cmd.extend(["--val-npz", str(val_npz_path)])
    if ctx.get_parameter_source("lambda_cos") == ParameterSource.COMMANDLINE:
        cmd.extend(["--lambda-cos", str(float(lambda_cos))])
    if lambda_ratio is not None:
        cmd.extend(["--lambda-ratio", str(float(lambda_ratio))])
    if lambda_logratio is not None:
        cmd.extend(["--lambda-logratio", str(float(lambda_logratio))])
    if ctx.get_parameter_source("lambda_delta") == ParameterSource.COMMANDLINE:
        cmd.extend(["--lambda-delta", str(float(lambda_delta))])
    if ctx.get_parameter_source("lambda_ccm_reg") == ParameterSource.COMMANDLINE:
        cmd.extend(["--lambda-ccm-reg", str(float(lambda_ccm_reg))])
    if ctx.get_parameter_source("ccm_reg_alpha_b") == ParameterSource.COMMANDLINE:
        cmd.extend(["--ccm-reg-alpha-b", str(float(ccm_reg_alpha_b))])
    if ctx.get_parameter_source("model_family") == ParameterSource.COMMANDLINE:
        cmd.extend(["--model-family", str(model_family)])
    if ctx.get_parameter_source("ccm_sm_scale") == ParameterSource.COMMANDLINE:
        cmd.extend(["--ccm-sm-scale", str(float(ccm_sm_scale))])
    if ctx.get_parameter_source("ccm_sb_scale") == ParameterSource.COMMANDLINE:
        cmd.extend(["--ccm-sb-scale", str(float(ccm_sb_scale))])
    if ctx.get_parameter_source("delta_small_scale") == ParameterSource.COMMANDLINE:
        cmd.extend(["--delta-small-scale", str(float(delta_small_scale))])
    if ctx.get_parameter_source("g_guardrail_floor") == ParameterSource.COMMANDLINE:
        cmd.extend(["--g-guardrail-floor", str(float(g_guardrail_floor))])
    if ctx.get_parameter_source("g_guardrail_drop_max") == ParameterSource.COMMANDLINE:
        cmd.extend(["--g-guardrail-drop-max", str(float(g_guardrail_drop_max))])
    if ctx.get_parameter_source("g_guardrail_enabled") == ParameterSource.COMMANDLINE:
        cmd.append("--g-guardrail-enabled" if g_guardrail_enabled else "--no-g-guardrail-enabled")
    if ctx.get_parameter_source("model_output_mode") == ParameterSource.COMMANDLINE:
        cmd.extend(["--model-output-mode", str(model_output_mode)])
    cmd.append("--gate-before-train" if gate_before_train else "--no-gate-before-train")
    cmd.append("--allow-train-val-chip-overlap" if allow_train_val_chip_overlap else "--no-allow-train-val-chip-overlap")
    cmd.append("--use-roi-mask" if use_roi_mask else "--no-use-roi-mask")
    cmd.append("--augment" if augment else "--no-augment")
    cmd.append("--rotate90" if rotate90 else "--no-rotate90")
    if str(audit_epochs).strip():
        cmd.extend(["--audit-epochs", str(audit_epochs)])
    if int(audit_every) > 0:
        cmd.extend(["--audit-every", str(int(audit_every))])
    if ctx.get_parameter_source("audit_modes") == ParameterSource.COMMANDLINE and audit_modes is not None:
        cmd.extend(["--audit-modes", str(audit_modes)])
    if ctx.get_parameter_source("audit_label_shuffle_mode") == ParameterSource.COMMANDLINE:
        cmd.extend(["--audit-label-shuffle-mode", str(audit_label_shuffle_mode)])
    if audit_label_pool_npz is not None:
        cmd.extend(["--audit-label-pool-npz", str(audit_label_pool_npz)])
    if audit_label_pool_dir is not None:
        cmd.extend(["--audit-label-pool-dir", str(audit_label_pool_dir)])
    if ctx.get_parameter_source("audit_label_pool_sample") == ParameterSource.COMMANDLINE:
        cmd.extend(["--audit-label-pool-sample", str(audit_label_pool_sample)])
    if ctx.get_parameter_source("audit_label_pool_topk") == ParameterSource.COMMANDLINE:
        cmd.extend(["--audit-label-pool-topk", str(int(audit_label_pool_topk))])
    if ctx.get_parameter_source("audit_label_pool_max_candidates") == ParameterSource.COMMANDLINE:
        cmd.extend(["--audit-label-pool-max-candidates", str(int(audit_label_pool_max_candidates))])
    cmd.append(
        "--audit-label-pool-allow-same-chip"
        if audit_label_pool_allow_same_chip
        else "--no-audit-label-pool-allow-same-chip"
    )
    if ctx.get_parameter_source("audit_exact_match_eps") == ParameterSource.COMMANDLINE:
        cmd.extend(["--audit-exact-match-eps", str(float(audit_exact_match_eps))])
    if ctx.get_parameter_source("audit_ref_scales") == ParameterSource.COMMANDLINE:
        cmd.extend(["--audit-ref-scales", str(audit_ref_scales)])
    if int(audit_max_batches) != 0:
        cmd.extend(["--audit-max-batches", str(int(audit_max_batches))])
    if ctx.get_parameter_source("audit_device") == ParameterSource.COMMANDLINE:
        cmd.extend(["--audit-device", str(audit_device)])
    cmd.append("--audit-hard-fail" if audit_hard_fail else "--no-audit-hard-fail")
    cmd.append("--audit-strict-modes" if audit_strict_modes else "--no-audit-strict-modes")
    if audit_ref_pool_npz is not None:
        cmd.extend(["--audit-ref-pool-npz", str(audit_ref_pool_npz)])
    if audit_ref_pool_dir is not None:
        cmd.extend(["--audit-ref-pool-dir", str(audit_ref_pool_dir)])
    cmd.append("--audit-on-train-end" if audit_on_train_end else "--no-audit-on-train-end")
    cmd.append("--audit-on-best" if audit_on_best else "--no-audit-on-best")
    cmd.append("--audit-debug-repro" if audit_debug_repro else "--no-audit-debug-repro")
    if ctx.get_parameter_source("audit_repro_delta_thr_db") == ParameterSource.COMMANDLINE:
        cmd.extend(["--audit-repro-delta-thr-db", str(float(audit_repro_delta_thr_db))])
    if ctx.get_parameter_source("audit_ref_flag_warmup_epochs") == ParameterSource.COMMANDLINE:
        cmd.extend(["--audit-ref-flag-warmup-epochs", str(int(audit_ref_flag_warmup_epochs))])
    if ctx.get_parameter_source("audit_psnr_gate_db") == ParameterSource.COMMANDLINE:
        cmd.extend(["--audit-psnr-gate-db", str(float(audit_psnr_gate_db))])
    cmd.extend(["--sentinel-k", str(int(sentinel_k))])
    cmd.extend(["--sentinel-seed", str(int(sentinel_seed))])
    if sentinel_ids_file is not None:
        cmd.extend(["--sentinel-ids-file", str(sentinel_ids_file)])
    if ctx.get_parameter_source("audit_ref0_max_drop_db") == ParameterSource.COMMANDLINE:
        cmd.extend(["--audit-ref0-max-drop-db", str(float(audit_ref0_max_drop_db))])
    if ctx.get_parameter_source("audit_label_shuffle_min_drop_db_farthest") == ParameterSource.COMMANDLINE:
        cmd.extend(["--audit-label-shuffle-min-drop-db-farthest", str(float(audit_label_shuffle_min_drop_db_farthest))])
    if ctx.get_parameter_source("audit_label_shuffle_min_drop_db_pool") == ParameterSource.COMMANDLINE:
        cmd.extend(["--audit-label-shuffle-min-drop-db-pool", str(float(audit_label_shuffle_min_drop_db_pool))])
    cmd.append("--audit-pool-as-warn" if audit_pool_as_warn else "--no-audit-pool-as-warn")
    if ctx.get_parameter_source("audit_label_shuffle_min_drop_db") == ParameterSource.COMMANDLINE and audit_label_shuffle_min_drop_db is not None:
        cmd.extend(["--audit-label-shuffle-min-drop-db", str(float(audit_label_shuffle_min_drop_db))])
    if ctx.get_parameter_source("audit_signal_zero_min_drop_db") == ParameterSource.COMMANDLINE:
        cmd.extend(["--audit-signal-zero-min-drop-db", str(float(audit_signal_zero_min_drop_db))])
    if verbose:
        cmd.append("--verbose")

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        console.print(f"[bold red]train-stage2 failed with code {exc.returncode}[/bold red]")
        raise typer.Exit(code=exc.returncode)


if __name__ == "__main__":
    app()
