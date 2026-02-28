"""
Stage2 UNet 训练脚本

使用合成数据训练光照校正模型
"""

import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set
import typer
import numpy as np
from click.core import ParameterSource
import matplotlib.pyplot as plt
from rich.console import Console

# 修复 OpenMP 运行时冲突错误 (OMP: Error #15)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from microfluidics_chip.stage2_correction.models.dual_stream_unet import RefGuidedUNet
from microfluidics_chip.stage2_correction.models.ccm_affine_v1 import CCMAffineV1
from microfluidics_chip.stage2_correction.models.ccm_smallres_v1 import CCMSmallResV1
from microfluidics_chip.stage2_correction.models.ccm_smallres_v2 import CCMSmallResV2
from microfluidics_chip.stage2_correction.losses import Stage2CompositeLoss, resolve_ratio_mask_effective
from microfluidics_chip.stage2_correction.dataset import MicrofluidicDataset
from microfluidics_chip.stage2_correction.trainer import train_model
from microfluidics_chip.stage2_correction.output_decode import decode_stage2_output
from microfluidics_chip.core.logger import setup_logger, get_logger

app = typer.Typer()
console = Console()
logger = get_logger("scripts.train_stage2")

LOSS_PRESETS = {
    "baseline": {"lambda_cos": 0.2, "lambda_ratio": 0.0, "lambda_logratio": 0.0, "lambda_rgmean": 0.0},
    "baseline_plus_pseudoratio": {"lambda_cos": 0.2, "lambda_ratio": 0.01, "lambda_logratio": 0.0, "lambda_rgmean": 0.0},
    "mse_only": {"lambda_cos": 0.0, "lambda_ratio": 0.0, "lambda_logratio": 0.0, "lambda_rgmean": 0.0},
    "mse_plus_pseudoratio": {"lambda_cos": 0.0, "lambda_ratio": 0.01, "lambda_logratio": 0.0, "lambda_rgmean": 0.0},
    "baseline_plus_logratio": {"lambda_cos": 0.2, "lambda_ratio": 0.0, "lambda_logratio": 0.01, "lambda_rgmean": 0.0},
    "mse_plus_logratio": {"lambda_cos": 0.0, "lambda_ratio": 0.0, "lambda_logratio": 0.01, "lambda_rgmean": 0.0},
    "baseline_plus_both_ratios": {"lambda_cos": 0.2, "lambda_ratio": 0.01, "lambda_logratio": 0.01, "lambda_rgmean": 0.0},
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


def _append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _append_csv_row(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    fields = list(row.keys())
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        w.writerow(row)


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


def _bgr3_to_rgb3_batch(x: np.ndarray) -> np.ndarray:
    """Convert (N,H,W,3) BGR batch to RGB batch."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 4 or int(arr.shape[-1]) != 3:
        raise ValueError(f"Expected (N,H,W,3), got {arr.shape}")
    return arr[:, :, :, ::-1].copy()


def _bgr9_to_rgb9_stack_batch(x: np.ndarray) -> np.ndarray:
    """Convert (N,H,W,9) [blank/ref2/ref1 in BGR] to RGB-per-slice stack."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 4 or int(arr.shape[-1]) != 9:
        raise ValueError(f"Expected (N,H,W,9), got {arr.shape}")
    return np.concatenate(
        [
            arr[:, :, :, 2::-1],   # blank: BGR->RGB
            arr[:, :, :, 5:2:-1],  # ref2:  BGR->RGB
            arr[:, :, :, 8:5:-1],  # ref1:  BGR->RGB
        ],
        axis=3,
    ).copy()


def _identity_near_zero_count(npz_path: Path, thr: float = 1e-6) -> int:
    payload = np.load(npz_path.resolve(), allow_pickle=True)
    if "target_in" not in payload.files or "labels" not in payload.files:
        return -1
    # Keep audit counters in the same RGB semantics as training/eval code paths.
    x = _bgr3_to_rgb3_batch(_normalize_float01(payload["target_in"]))
    y = _bgr3_to_rgb3_batch(_normalize_float01(payload["labels"]))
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
    lambda_rgmean: Optional[float],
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
    if _is_cmdline("lambda_rgmean") and lambda_rgmean is not None:
        eff["lambda_rgmean"] = float(lambda_rgmean)
    return eff


def _parse_int_csv(text: str) -> List[int]:
    out: List[int] = []
    for tok in str(text).split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(int(tok))
    return sorted(set(x for x in out if x > 0))


def _parse_float_csv(text: str) -> List[float]:
    out: List[float] = []
    for tok in str(text).split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(float(tok))
    uniq: List[float] = []
    for v in out:
        if all(abs(v - u) > 1e-12 for u in uniq):
            uniq.append(v)
    return uniq


def _normalize_mode_tokens(text: str) -> List[str]:
    out: List[str] = []
    for tok in str(text).split(","):
        t = tok.strip().lower()
        if not t:
            continue
        out.append(t)
    return out


def _to_u8(img: np.ndarray) -> np.ndarray:
    x = np.asarray(img, dtype=np.float32)
    x = np.clip(x, 0.0, 1.0)
    return np.rint(x * 255.0).astype(np.uint8)


def _safe_float(v: Any, default: float = float("nan")) -> float:
    try:
        x = float(v)
        return x
    except Exception:
        return float(default)


def _normalize_tag(tag: str) -> str:
    return "".join(c if c.isalnum() or c in ("_", "-", ".") else "_" for c in str(tag))


def _scale_tag(v: float) -> str:
    s = f"{float(v):.4f}".rstrip("0").rstrip(".")
    return s.replace("-", "m").replace(".", "p")


def _build_stage2_model(
    *,
    model_family: str,
    signal_channels: int = 3,
    ref_channels: int = 9,
    out_channels: int = 3,
    ccm_sm_scale: float = 0.1,
    ccm_sb_scale: float = 0.05,
    delta_small_scale: float = 0.10,
    g_guardrail_floor: float = 0.02,
    g_guardrail_drop_max: float = 0.05,
    g_guardrail_enabled: bool = True,
) -> torch.nn.Module:
    fam = str(model_family).strip().lower()
    if fam == "ref_unet":
        return RefGuidedUNet(
            signal_channels=int(signal_channels),
            ref_channels=int(ref_channels),
            out_channels=int(out_channels),
            features=[64, 128, 256, 512],
        )
    if fam == "ccm_affine_v1":
        return CCMAffineV1(
            signal_channels=int(signal_channels),
            ref_channels=int(ref_channels),
            out_channels=int(out_channels),
            sm_scale=float(ccm_sm_scale),
            sb_scale=float(ccm_sb_scale),
        )
    if fam == "ccm_smallres_v1":
        return CCMSmallResV1(
            signal_channels=int(signal_channels),
            ref_channels=int(ref_channels),
            out_channels=int(out_channels),
            sm_scale=float(ccm_sm_scale),
            sb_scale=float(ccm_sb_scale),
            delta_small_scale=float(delta_small_scale),
        )
    if fam == "ccm_smallres_v2":
        return CCMSmallResV2(
            signal_channels=int(signal_channels),
            ref_channels=int(ref_channels),
            out_channels=int(out_channels),
            sm_scale=float(ccm_sm_scale),
            sb_scale=float(ccm_sb_scale),
            delta_small_scale=float(delta_small_scale),
            g_guardrail_floor=float(g_guardrail_floor),
            g_guardrail_drop_max=float(g_guardrail_drop_max),
            g_guardrail_enabled=bool(g_guardrail_enabled),
        )
    raise ValueError(f"Unsupported model_family: {model_family}")


def _forward_eval_pred(
    *,
    model: torch.nn.Module,
    signal: torch.Tensor,
    ref: torch.Tensor,
    model_family: str,
    model_output_mode: str,
    context: str,
) -> torch.Tensor:
    out = model(signal, ref)
    if str(model_family).strip().lower() in ("ccm_affine_v1", "ccm_smallres_v1", "ccm_smallres_v2"):
        if not isinstance(out, tuple) or len(out) < 1:
            raise RuntimeError(f"{model_family} must return (pred, aux)")
        pred = out[0]
        if not isinstance(pred, torch.Tensor):
            raise RuntimeError(f"{model_family} pred must be tensor, got {type(pred)}")
        return torch.clamp(pred, 0.0, 1.0)
    pred, _, _ = decode_stage2_output(
        raw_out=out,
        signal_in=signal,
        mode=str(model_output_mode),
        check_sigmoid=True,
        context=context,
    )
    return pred


class PeriodicAuditRunner:
    def __init__(
        self,
        *,
        output_dir: Path,
        eval_script: Path,
        train_npz: Path,
        val_npz: Path,
        runtime_check: Dict[str, Any],
        audit_epochs: Set[int],
        audit_modes: List[str],
        audit_ref_scales: List[float],
        audit_max_batches: int,
        audit_device: str,
        audit_hard_fail: bool,
        audit_strict_modes: bool,
        audit_ref_pool_npz: Optional[Path],
        audit_ref_pool_dir: Optional[Path],
        audit_label_shuffle_mode: str,
        audit_label_pool_npz: Optional[Path],
        audit_label_pool_dir: Optional[Path],
        audit_label_pool_allow_same_chip: bool,
        audit_label_pool_sample: str,
        audit_label_pool_topk: int,
        audit_label_pool_max_candidates: int,
        audit_exact_match_eps: float,
        audit_on_train_end: bool,
        audit_on_best: bool,
        audit_debug_repro: bool,
        audit_repro_delta_thr_db: float,
        audit_ref_flag_warmup_epochs: int,
        audit_psnr_gate_db: float,
        sentinel_k: int,
        sentinel_seed: int,
        sentinel_ids_file: Optional[Path],
        train_device_arg: str,
        roi_radius: int,
        audit_ref0_max_drop_db: float,
        audit_label_shuffle_min_drop_db_farthest: float,
        audit_label_shuffle_min_drop_db_pool: float,
        audit_pool_as_warn: bool,
        audit_signal_zero_min_drop_db: float,
        model_output_mode: str,
        model_family: str,
        ccm_sm_scale: float,
        ccm_sb_scale: float,
        delta_small_scale: float,
        g_guardrail_floor: float,
        g_guardrail_drop_max: float,
        g_guardrail_enabled: bool,
    ) -> None:
        self.output_dir = output_dir.resolve()
        self.eval_script = eval_script.resolve()
        self.train_npz = train_npz.resolve()
        self.val_npz = val_npz.resolve()
        self.runtime_check = dict(runtime_check)
        self.audit_epochs = set(int(x) for x in audit_epochs if int(x) > 0)
        self.audit_modes = list(audit_modes)
        self.audit_ref_scales = list(audit_ref_scales)
        self.audit_max_batches = int(max(0, audit_max_batches))
        self.audit_device = str(audit_device)
        self.audit_hard_fail = bool(audit_hard_fail)
        self.audit_strict_modes = bool(audit_strict_modes)
        self.audit_ref_pool_npz = (audit_ref_pool_npz.resolve() if audit_ref_pool_npz is not None else None)
        self.audit_ref_pool_dir = (audit_ref_pool_dir.resolve() if audit_ref_pool_dir is not None else None)
        self.audit_label_shuffle_mode = str(audit_label_shuffle_mode).strip().lower()
        self.audit_label_pool_npz = (audit_label_pool_npz.resolve() if audit_label_pool_npz is not None else None)
        self.audit_label_pool_dir = (audit_label_pool_dir.resolve() if audit_label_pool_dir is not None else None)
        self.audit_label_pool_allow_same_chip = bool(audit_label_pool_allow_same_chip)
        self.audit_label_pool_sample = str(audit_label_pool_sample).strip().lower()
        self.audit_label_pool_topk = int(max(1, audit_label_pool_topk))
        self.audit_label_pool_max_candidates = int(max(0, audit_label_pool_max_candidates))
        self.audit_exact_match_eps = float(audit_exact_match_eps)
        self.audit_on_train_end = bool(audit_on_train_end)
        self.audit_on_best = bool(audit_on_best)
        self.audit_debug_repro = bool(audit_debug_repro)
        self.audit_repro_delta_thr_db = float(audit_repro_delta_thr_db)
        self.audit_ref_flag_warmup_epochs = int(max(0, audit_ref_flag_warmup_epochs))
        self.audit_psnr_gate_db = float(audit_psnr_gate_db)
        self.sentinel_k = int(max(1, sentinel_k))
        self.sentinel_seed = int(sentinel_seed)
        self.sentinel_ids_file = (sentinel_ids_file.resolve() if sentinel_ids_file is not None else None)
        self.train_device_arg = str(train_device_arg)
        self.roi_radius = int(roi_radius)
        self.audit_ref0_max_drop_db = float(audit_ref0_max_drop_db)
        self.audit_label_shuffle_min_drop_db_farthest = float(audit_label_shuffle_min_drop_db_farthest)
        self.audit_label_shuffle_min_drop_db_pool = float(audit_label_shuffle_min_drop_db_pool)
        self.audit_pool_as_warn = bool(audit_pool_as_warn)
        self.audit_signal_zero_min_drop_db = float(audit_signal_zero_min_drop_db)
        self.model_output_mode = str(model_output_mode).strip().lower()
        self.model_family = str(model_family).strip().lower()
        self.ccm_sm_scale = float(ccm_sm_scale)
        self.ccm_sb_scale = float(ccm_sb_scale)
        self.delta_small_scale = float(delta_small_scale)
        self.g_guardrail_floor = float(g_guardrail_floor)
        self.g_guardrail_drop_max = float(g_guardrail_drop_max)
        self.g_guardrail_enabled = bool(g_guardrail_enabled)

        self.audit_eval_dir = self.output_dir / "audit_eval"
        self.audit_ckpt_dir = self.output_dir / "audit_checkpoints"
        self.audit_sentinel_dir = self.output_dir / "audit_sentinel"
        self.audit_debug_dir = self.output_dir / "audit_debug"
        self.audit_metrics_jsonl = self.output_dir / "audit_metrics.jsonl"
        self.audit_trends_csv = self.output_dir / "audit_trends.csv"
        self.audit_flags_jsonl = self.output_dir / "audit_flags.jsonl"
        self.completed_tags: Set[str] = set()
        self.completed_debug_tags: Set[str] = set()

        self.audit_eval_dir.mkdir(parents=True, exist_ok=True)
        self.audit_ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.audit_sentinel_dir.mkdir(parents=True, exist_ok=True)
        self.audit_debug_dir.mkdir(parents=True, exist_ok=True)

        val_payload = np.load(self.val_npz, allow_pickle=True)
        # NPZ stores cv2-native BGR channels; audit sentinel runs in RGB space.
        self.val_signal = _bgr3_to_rgb3_batch(_normalize_float01(val_payload["target_in"]))
        self.val_ref = _bgr9_to_rgb9_stack_batch(_normalize_float01(val_payload["ref_in"]))
        self.val_gt = _bgr3_to_rgb3_batch(_normalize_float01(val_payload["labels"]))
        if self.val_signal.shape != self.val_gt.shape:
            raise RuntimeError(f"val target/labels mismatch for sentinel: {self.val_signal.shape} vs {self.val_gt.shape}")
        if self.val_ref.shape[0] != self.val_signal.shape[0] or self.val_ref.shape[3] != 9:
            raise RuntimeError(f"val ref shape invalid for sentinel: {self.val_ref.shape}")
        self.val_n = int(self.val_signal.shape[0])

        ids = self._resolve_sentinel_ids()
        self.sentinel_ids = ids
        (self.audit_sentinel_dir / "sentinel_ids.txt").write_text(
            "\n".join(str(int(x)) for x in self.sentinel_ids) + "\n",
            encoding="utf-8",
        )

    def _resolve_sentinel_ids(self) -> List[int]:
        if self.val_n <= 0:
            return []
        ids: List[int] = []
        if self.sentinel_ids_file is not None and self.sentinel_ids_file.exists():
            for line in self.sentinel_ids_file.read_text(encoding="utf-8").splitlines():
                t = line.strip()
                if not t:
                    continue
                try:
                    idx = int(t)
                except Exception:
                    continue
                if 0 <= idx < self.val_n:
                    ids.append(idx)
            ids = sorted(set(ids))
        if not ids:
            rng = np.random.default_rng(self.sentinel_seed)
            k = int(min(self.sentinel_k, self.val_n))
            ids = sorted(rng.choice(np.arange(self.val_n, dtype=np.int64), size=k, replace=False).tolist())
        return ids

    def should_run_epoch(self, epoch: int) -> bool:
        return int(epoch) in self.audit_epochs

    @staticmethod
    def _is_strong_label_shuffle_mode(mode: str) -> bool:
        return str(mode).strip().lower() in ("cross_gtindex_farthest", "cross_chip_pool", "cross_chip_pool_farthest")

    def _eval_device_arg(self) -> str:
        if self.audit_device == "cpu":
            return "cpu"
        if self.audit_device == "cuda":
            return "cuda"
        train_dev = str(self.train_device_arg).lower()
        return ("cuda" if "cuda" in train_dev else "cpu")

    def _subprocess_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        if self.audit_device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        elif self.audit_device in ("same", "cuda") and "CUDA_VISIBLE_DEVICES" in os.environ:
            env["CUDA_VISIBLE_DEVICES"] = str(os.environ["CUDA_VISIBLE_DEVICES"])
        return env

    def _run_eval_mode(
        self,
        *,
        epoch: int,
        run_tag: str,
        mode_order: int,
        mode_total: int,
        mode_tag: str,
        weights_path: Path,
        requested_ref_mode: str,
        signal_mode: str = "normal",
        ref_scale: float = 1.0,
        label_shuffle: bool = False,
        label_shuffle_mode: str = "any",
    ) -> Dict[str, Any]:
        mode_out_dir = self.audit_eval_dir / _normalize_tag(run_tag) / _normalize_tag(mode_tag)
        mode_out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            str(self.eval_script),
            "--npz",
            str(self.val_npz),
            "--weights",
            str(weights_path.resolve()),
            "--output-dir",
            str(mode_out_dir),
            "--device",
            self._eval_device_arg(),
            "--roi-radius",
            str(int(self.roi_radius)),
            "--ref-mode",
            str(requested_ref_mode),
            "--signal-mode",
            str(signal_mode),
            "--ref-scale",
            str(float(ref_scale)),
            "--shuffle-seed",
            str(int(self.sentinel_seed)),
            "--max-batches",
            str(int(self.audit_max_batches)),
            "--model-output-mode",
            str(self.model_output_mode),
            "--model-family",
            str(self.model_family),
            "--ccm-sm-scale",
            str(float(self.ccm_sm_scale)),
            "--ccm-sb-scale",
            str(float(self.ccm_sb_scale)),
            "--delta-small-scale",
            str(float(self.delta_small_scale)),
            "--g-guardrail-floor",
            str(float(self.g_guardrail_floor)),
            "--g-guardrail-drop-max",
            str(float(self.g_guardrail_drop_max)),
        ]
        cmd.append("--g-guardrail-enabled" if bool(self.g_guardrail_enabled) else "--no-g-guardrail-enabled")
        if bool(label_shuffle):
            cmd.append("--label-shuffle")
            cmd.extend(["--label-shuffle-mode", str(label_shuffle_mode)])
            cmd.extend(["--exact-match-eps", str(float(self.audit_exact_match_eps))])
            if str(label_shuffle_mode).strip().lower() in ("cross_chip_pool", "cross_chip_pool_farthest"):
                if self.audit_label_pool_npz is not None:
                    cmd.extend(["--label-pool-npz", str(self.audit_label_pool_npz)])
                if self.audit_label_pool_dir is not None:
                    cmd.extend(["--label-pool-dir", str(self.audit_label_pool_dir)])
                cmd.extend(["--label-pool-sample", str(self.audit_label_pool_sample)])
                cmd.extend(["--label-pool-topk", str(int(self.audit_label_pool_topk))])
                cmd.extend(["--label-pool-max-candidates", str(int(self.audit_label_pool_max_candidates))])
                cmd.append("--label-pool-allow-same-chip" if bool(self.audit_label_pool_allow_same_chip) else "--no-label-pool-allow-same-chip")
            if bool(self.audit_strict_modes) or bool(self.audit_debug_repro):
                cmd.append("--strict-label-shuffle")
        if requested_ref_mode == "shuffle_cross_chip":
            if self.audit_ref_pool_npz is not None:
                cmd.extend(["--ref-pool-npz", str(self.audit_ref_pool_npz)])
            if self.audit_ref_pool_dir is not None:
                cmd.extend(["--ref-pool-dir", str(self.audit_ref_pool_dir)])
            if bool(self.audit_strict_modes):
                cmd.append("--strict-ref-mode")

        if bool(label_shuffle):
            console.print(
                f"[Audit] mode=label_shuffle label_shuffle_flag=ON mode={label_shuffle_mode} cmd={' '.join(str(x) for x in cmd)}"
            )

        console.print(f"[Audit] epoch={int(epoch)} ({mode_order}/{mode_total}) mode={mode_tag} start")
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=self._subprocess_env(),
        )
        elapsed_s = float(time.perf_counter() - t0)
        console.print(f"[Audit] epoch={int(epoch)} mode={mode_tag} done rc={int(proc.returncode)} elapsed_s={elapsed_s:.3f}")
        stderr_snippet = (proc.stderr or "")[:2000]
        if proc.returncode != 0 and stderr_snippet:
            console.print(f"[Audit] mode={mode_tag} stderr(head): {stderr_snippet}")

        summary_path = mode_out_dir / "roi_metrics_summary.json"
        if proc.returncode != 0:
            return {
                "status": "failed",
                "mode_tag": mode_tag,
                "requested_mode": requested_ref_mode,
                "executed_mode": None,
                "requested_label_shuffle": bool(label_shuffle),
                "requested_label_shuffle_mode": str(label_shuffle_mode).strip().lower(),
                "returncode": int(proc.returncode),
                "stderr_snippet": stderr_snippet,
                "cmd": cmd,
                "summary_path": str(summary_path),
                "elapsed_s": float(elapsed_s),
            }
        if not summary_path.exists():
            return {
                "status": "failed",
                "mode_tag": mode_tag,
                "requested_mode": requested_ref_mode,
                "executed_mode": None,
                "requested_label_shuffle": bool(label_shuffle),
                "requested_label_shuffle_mode": str(label_shuffle_mode).strip().lower(),
                "returncode": int(proc.returncode),
                "stderr_snippet": "missing roi_metrics_summary.json",
                "cmd": cmd,
                "summary_path": str(summary_path),
                "elapsed_s": float(elapsed_s),
            }
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {
                "status": "failed",
                "mode_tag": mode_tag,
                "requested_mode": requested_ref_mode,
                "executed_mode": None,
                "requested_label_shuffle": bool(label_shuffle),
                "requested_label_shuffle_mode": str(label_shuffle_mode).strip().lower(),
                "returncode": int(proc.returncode),
                "stderr_snippet": f"summary json parse failed: {exc}",
                "cmd": cmd,
                "summary_path": str(summary_path),
                "elapsed_s": float(elapsed_s),
            }
        return {
            "status": "ok",
            "mode_tag": mode_tag,
            "requested_mode": requested_ref_mode,
            "executed_mode": str(summary.get("executed_ref_mode", summary.get("ref_mode", requested_ref_mode))),
            "requested_label_shuffle": bool(label_shuffle),
            "requested_label_shuffle_mode": str(label_shuffle_mode).strip().lower(),
            "returncode": int(proc.returncode),
            "stderr_snippet": stderr_snippet,
            "cmd": cmd,
            "summary_path": str(summary_path),
            "summary": summary,
            "elapsed_s": float(elapsed_s),
        }

    def _psnr_roi(self, mode_result: Dict[str, Any]) -> float:
        if mode_result.get("status") != "ok":
            return float("nan")
        s = mode_result.get("summary", {})
        return _safe_float(((s.get("metrics", {}) or {}).get("psnr_roi", {}) or {}).get("mean"), float("nan"))

    def _collect_mode_metric_snapshot(self, mode_result: Dict[str, Any]) -> Dict[str, Any]:
        if mode_result.get("status") != "ok":
            return {
                "status": mode_result.get("status"),
                "requested_mode": mode_result.get("requested_mode"),
                "executed_mode": mode_result.get("executed_mode"),
                "requested_label_shuffle": bool(mode_result.get("requested_label_shuffle", False)),
                "requested_label_shuffle_mode": str(mode_result.get("requested_label_shuffle_mode", "")),
                "executed_label_shuffle_mode": None,
                "label_shuffle_executed_mode_reason": None,
                "label_shuffle_applied": False,
                "label_shuffle_applied_fraction": float("nan"),
                "label_shuffle_strategy": None,
                "label_shuffle_perm_checksum": None,
                "label_shuffle_exact_match_fraction": float("nan"),
                "label_pool_used": False,
                "label_pool_sample_strategy": "none",
                "label_pool_selected_mse_roi_p50": float("nan"),
                "gt_retrieval_top1_acc": float("nan"),
                "gt_retrieval_top1_gt_frequency": float("nan"),
                "psnr_roi": float("nan"),
                "mse_roi": float("nan"),
                "rg_abs_p50": float("nan"),
                "rg_abs_p95": float("nan"),
                "rg_rel_p50": float("nan"),
                "rg_rel_p95": float("nan"),
                "rg_valid_fraction": float("nan"),
                "cmd": [str(x) for x in mode_result.get("cmd", [])],
                "returncode": int(mode_result.get("returncode", -1)),
                "stderr_snippet": str(mode_result.get("stderr_snippet", "")),
                "elapsed_s": _safe_float(mode_result.get("elapsed_s"), float("nan")),
            }
        s = mode_result.get("summary", {})
        rg = s.get("rg_ratio", {}) or {}
        rel_valid = _safe_float(rg.get("rel_err_valid_count"), 0.0)
        rel_total = max(1.0, _safe_float(rg.get("rel_err_total_count"), 1.0))
        return {
            "status": "ok",
            "requested_mode": mode_result.get("requested_mode"),
            "executed_mode": mode_result.get("executed_mode"),
            "requested_label_shuffle": bool(mode_result.get("requested_label_shuffle", False)),
            "requested_label_shuffle_mode": str(mode_result.get("requested_label_shuffle_mode", "")),
            "executed_label_shuffle_mode": s.get("label_shuffle_executed_mode"),
            "label_shuffle_executed_mode_reason": s.get("label_shuffle_executed_mode_reason"),
            "label_shuffle_applied": bool(s.get("label_shuffle_applied", False)),
            "label_shuffle_applied_fraction": _safe_float(s.get("label_shuffle_applied_fraction"), float("nan")),
            "label_shuffle_strategy": s.get("label_shuffle_strategy"),
            "label_shuffle_perm_checksum": s.get("label_shuffle_perm_checksum"),
            "label_shuffle_exact_match_fraction": _safe_float(s.get("label_shuffle_exact_match_fraction"), float("nan")),
            "label_pool_used": bool(s.get("label_pool_used", False)),
            "label_pool_sample_strategy": str(s.get("label_pool_sample_strategy", "none")),
            "label_pool_selected_mse_roi_p50": _safe_float(((s.get("label_pool_selected_mse_roi", {}) or {}).get("p50")), float("nan")),
            "gt_retrieval_top1_acc": _safe_float((s.get("gt_retrieval", {}) or {}).get("top1_acc"), float("nan")),
            "gt_retrieval_top1_gt_frequency": _safe_float((s.get("gt_retrieval", {}) or {}).get("top1_gt_frequency"), float("nan")),
            "psnr_roi": _safe_float(((s.get("metrics", {}) or {}).get("psnr_roi", {}) or {}).get("mean"), float("nan")),
            "mse_roi": _safe_float(((s.get("metrics", {}) or {}).get("mse_roi", {}) or {}).get("mean"), float("nan")),
            "rg_abs_p50": _safe_float((rg.get("abs_err", {}) or {}).get("p50"), float("nan")),
            "rg_abs_p95": _safe_float((rg.get("abs_err", {}) or {}).get("p95"), float("nan")),
            "rg_rel_p50": _safe_float((rg.get("rel_err", {}) or {}).get("p50"), float("nan")),
            "rg_rel_p95": _safe_float((rg.get("rel_err", {}) or {}).get("p95"), float("nan")),
            "rg_valid_fraction": float(rel_valid / rel_total),
            "cmd": [str(x) for x in mode_result.get("cmd", [])],
            "returncode": int(mode_result.get("returncode", 0)),
            "stderr_snippet": str(mode_result.get("stderr_snippet", "")),
            "elapsed_s": _safe_float(mode_result.get("elapsed_s"), float("nan")),
        }

    def _save_sentinel_png(self, *, tag: str, weights_path: Path) -> None:
        if not self.sentinel_ids:
            return
        dev_str = self._eval_device_arg()
        dev = torch.device(dev_str if (dev_str != "cuda" or torch.cuda.is_available()) else "cpu")
        model = _build_stage2_model(
            model_family=str(self.model_family),
            signal_channels=3,
            ref_channels=9,
            out_channels=3,
            ccm_sm_scale=float(self.ccm_sm_scale),
            ccm_sb_scale=float(self.ccm_sb_scale),
            delta_small_scale=float(self.delta_small_scale),
            g_guardrail_floor=float(self.g_guardrail_floor),
            g_guardrail_drop_max=float(self.g_guardrail_drop_max),
            g_guardrail_enabled=bool(self.g_guardrail_enabled),
        ).to(dev)
        model.load_state_dict(torch.load(weights_path.resolve(), map_location=dev))
        model.eval()

        idx = np.asarray(self.sentinel_ids, dtype=np.int64)
        x = torch.from_numpy(self.val_signal[idx]).permute(0, 3, 1, 2).float().to(dev)
        r = torch.from_numpy(self.val_ref[idx]).permute(0, 3, 1, 2).float().to(dev)
        with torch.no_grad():
            pred = _forward_eval_pred(
                model=model,
                signal=x,
                ref=r,
                model_family=str(self.model_family),
                model_output_mode=str(self.model_output_mode),
                context=f"audit_sentinel/{tag}",
            )
            pred = pred.cpu().permute(0, 2, 3, 1).numpy()
        x_np = self.val_signal[idx]
        y_np = self.val_gt[idx]
        r_np = self.val_ref[idx]

        k = int(len(self.sentinel_ids))
        fig, axes = plt.subplots(k, 4, figsize=(12, max(2.5, 2.2 * k)))
        if k == 1:
            axes = np.asarray([axes])
        headers = ["input", "pred", "gt", "ref(3xRGB)"]
        for c in range(4):
            axes[0, c].set_title(headers[c], fontsize=10)
        for row_i, sample_idx in enumerate(self.sentinel_ids):
            ref_viz = np.concatenate([r_np[row_i, :, :, 0:3], r_np[row_i, :, :, 3:6], r_np[row_i, :, :, 6:9]], axis=1)
            panels = [x_np[row_i], pred[row_i], y_np[row_i], ref_viz]
            for col_i, panel in enumerate(panels):
                axes[row_i, col_i].imshow(_to_u8(panel))
                axes[row_i, col_i].axis("off")
            axes[row_i, 0].set_ylabel(f"idx {int(sample_idx)}", fontsize=8)
        fig.tight_layout()
        out_png = self.audit_sentinel_dir / f"sentinel_{_normalize_tag(tag)}.png"
        fig.savefig(out_png, dpi=140, bbox_inches="tight")
        plt.close(fig)

    def _save_epoch_checkpoint(self, payload: Dict[str, Any], *, epoch: int, tag: str) -> Path:
        model = payload["model"]
        optimizer = payload["optimizer"]
        scheduler = payload["scheduler"]
        ckpt_path = self.audit_ckpt_dir / f"{_normalize_tag(tag)}.ckpt"
        model_path = self.audit_ckpt_dir / f"{_normalize_tag(tag)}_model.pth"
        torch.save(
            {
                "epoch": int(epoch),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if hasattr(scheduler, "state_dict") else None,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "timestamp": float(time.time()),
            },
            ckpt_path,
        )
        torch.save(model.state_dict(), model_path)
        return model_path

    def _run_debug_repro(self, *, epoch: int, tag: str, weights_path: Path) -> Dict[str, Any]:
        tag_norm = _normalize_tag(tag)
        if tag_norm in self.completed_debug_tags:
            return {"triggered": False, "reason": "already_done"}
        debug_dir = self.audit_debug_dir / tag_norm
        debug_dir.mkdir(parents=True, exist_ok=True)

        normal_res = self._run_eval_mode(
            epoch=int(epoch),
            run_tag=f"{tag_norm}_debug_repro",
            mode_order=1,
            mode_total=2,
            mode_tag="normal",
            weights_path=weights_path,
            requested_ref_mode="normal",
            signal_mode="normal",
            ref_scale=1.0,
            label_shuffle=False,
        )
        shuffle_res = self._run_eval_mode(
            epoch=int(epoch),
            run_tag=f"{tag_norm}_debug_repro",
            mode_order=2,
            mode_total=2,
            mode_tag="label_shuffle",
            weights_path=weights_path,
            requested_ref_mode="normal",
            signal_mode="normal",
            ref_scale=1.0,
            label_shuffle=True,
            label_shuffle_mode=str(self.audit_label_shuffle_mode),
        )

        cmd_lines: List[str] = []
        cmd_lines.append("normal:\n" + " ".join(str(x) for x in normal_res.get("cmd", [])))
        cmd_lines.append("label_shuffle:\n" + " ".join(str(x) for x in shuffle_res.get("cmd", [])))
        (debug_dir / "repro_commands.txt").write_text("\n\n".join(cmd_lines) + "\n", encoding="utf-8")

        normal_summary = normal_res.get("summary", {}) if normal_res.get("status") == "ok" else {}
        shuffle_summary = shuffle_res.get("summary", {}) if shuffle_res.get("status") == "ok" else {}
        _write_json(debug_dir / "normal_summary.json", normal_summary)
        _write_json(debug_dir / "label_shuffle_summary.json", shuffle_summary)

        psnr_normal = _safe_float(((normal_summary.get("metrics", {}) or {}).get("psnr_roi", {}) or {}).get("mean"), float("nan"))
        psnr_shuffle = _safe_float(((shuffle_summary.get("metrics", {}) or {}).get("psnr_roi", {}) or {}).get("mean"), float("nan"))
        repro_payload = {
            "epoch": int(epoch),
            "tag": str(tag),
            "normal_returncode": int(normal_res.get("returncode", -1)),
            "label_shuffle_returncode": int(shuffle_res.get("returncode", -1)),
            "normal_psnr_roi": psnr_normal,
            "label_shuffle_psnr_roi": psnr_shuffle,
            "delta_shuffle": (float(psnr_normal - psnr_shuffle) if (math.isfinite(psnr_normal) and math.isfinite(psnr_shuffle)) else float("nan")),
            "normal_status": str(normal_res.get("status")),
            "label_shuffle_status": str(shuffle_res.get("status")),
            "normal_stderr_snippet": str(normal_res.get("stderr_snippet", "")),
            "label_shuffle_stderr_snippet": str(shuffle_res.get("stderr_snippet", "")),
        }
        _write_json(debug_dir / "repro_compare.json", repro_payload)
        self.completed_debug_tags.add(tag_norm)
        return {"triggered": True, **repro_payload}

    def _run_audit(
        self,
        *,
        epoch: int,
        tag: str,
        weights_path: Path,
        stop_reason: str,
    ) -> None:
        tag_norm = _normalize_tag(tag)
        if tag_norm in self.completed_tags:
            return
        if not weights_path.exists():
            raise RuntimeError(f"audit weights not found: {weights_path}")

        mode_calls: List[Dict[str, Any]] = []
        # baseline
        mode_calls.append(
            {
                "mode_tag": "normal",
                "requested_ref_mode": "normal",
                "signal_mode": "normal",
                "ref_scale": 1.0,
                "label_shuffle": False,
                "label_shuffle_mode": "none",
            }
        )
        for mode in self.audit_modes:
            if mode == "label_shuffle":
                ls_mode = str(self.audit_label_shuffle_mode)
                mode_calls.append(
                    {
                        "mode_tag": "label_shuffle",
                        "requested_ref_mode": "normal",
                        "signal_mode": "normal",
                        "ref_scale": 1.0,
                        "label_shuffle": True,
                        "label_shuffle_mode": ls_mode,
                    }
                )
            elif mode == "label_shuffle_cross_gtindex_farthest":
                mode_calls.append(
                    {
                        "mode_tag": "label_shuffle_cross_gtindex_farthest",
                        "requested_ref_mode": "normal",
                        "signal_mode": "normal",
                        "ref_scale": 1.0,
                        "label_shuffle": True,
                        "label_shuffle_mode": "cross_gtindex_farthest",
                    }
                )
            elif mode == "label_shuffle_cross_chip_pool":
                mode_calls.append(
                    {
                        "mode_tag": "label_shuffle_cross_chip_pool",
                        "requested_ref_mode": "normal",
                        "signal_mode": "normal",
                        "ref_scale": 1.0,
                        "label_shuffle": True,
                        "label_shuffle_mode": "cross_chip_pool",
                    }
                )
            elif mode == "label_shuffle_cross_chip_pool_farthest":
                mode_calls.append(
                    {
                        "mode_tag": "label_shuffle_cross_chip_pool_farthest",
                        "requested_ref_mode": "normal",
                        "signal_mode": "normal",
                        "ref_scale": 1.0,
                        "label_shuffle": True,
                        "label_shuffle_mode": "cross_chip_pool_farthest",
                    }
                )
            elif mode == "sig_zero":
                mode_calls.append(
                    {
                        "mode_tag": "signal_zero",
                        "requested_ref_mode": "normal",
                        "signal_mode": "zero",
                        "ref_scale": 1.0,
                        "label_shuffle": False,
                        "label_shuffle_mode": "none",
                    }
                )
            elif mode == "ref_shuffle_same_chip":
                mode_calls.append(
                    {
                        "mode_tag": "ref_shuffle_same_chip",
                        "requested_ref_mode": "shuffle_same_chip",
                        "signal_mode": "normal",
                        "ref_scale": 1.0,
                        "label_shuffle": False,
                        "label_shuffle_mode": "none",
                    }
                )
            elif mode == "ref_shuffle_cross_chip":
                mode_calls.append(
                    {
                        "mode_tag": "ref_shuffle_cross_chip",
                        "requested_ref_mode": "shuffle_cross_chip",
                        "signal_mode": "normal",
                        "ref_scale": 1.0,
                        "label_shuffle": False,
                        "label_shuffle_mode": "none",
                    }
                )
            elif mode == "ref_scale":
                for s in self.audit_ref_scales:
                    mode_calls.append(
                        {
                            "mode_tag": f"ref_scale_{_scale_tag(float(s))}",
                            "requested_ref_mode": "normal",
                            "signal_mode": "normal",
                            "ref_scale": float(s),
                            "label_shuffle": False,
                            "label_shuffle_mode": "none",
                        }
                    )

        mode_results: Dict[str, Dict[str, Any]] = {}
        all_flags: List[str] = []
        failure_details: List[Dict[str, Any]] = []

        for i, mc in enumerate(mode_calls, start=1):
            res = self._run_eval_mode(
                epoch=int(epoch),
                run_tag=str(tag),
                mode_order=i,
                mode_total=len(mode_calls),
                mode_tag=str(mc["mode_tag"]),
                weights_path=weights_path,
                requested_ref_mode=str(mc["requested_ref_mode"]),
                signal_mode=str(mc["signal_mode"]),
                ref_scale=float(mc["ref_scale"]),
                label_shuffle=bool(mc["label_shuffle"]),
                label_shuffle_mode=str(mc.get("label_shuffle_mode", "any")),
            )
            mode_results[str(mc["mode_tag"])] = res

            if res.get("status") != "ok":
                all_flags.append("AUDIT_EVAL_FAILED")
                failure_details.append(
                    {
                        "mode": mc["mode_tag"],
                        "requested_label_shuffle": bool(res.get("requested_label_shuffle", False)),
                        "requested_label_shuffle_mode": str(res.get("requested_label_shuffle_mode", "")),
                        "returncode": int(res.get("returncode", -1)),
                        "stderr_snippet": str(res.get("stderr_snippet", "")),
                        "cmd": res.get("cmd", []),
                    }
                )
            else:
                summary = res.get("summary", {})
                for f in summary.get("audit_flags", []) or []:
                    if str(f) not in all_flags:
                        all_flags.append(str(f))

        psnr_normal = self._psnr_roi(mode_results.get("normal", {}))
        psnr_refscale0 = float("nan")
        psnr_signal_zero = self._psnr_roi(mode_results.get("signal_zero", {}))
        psnr_cross = float("nan")
        cross_req = "ref_shuffle_cross_chip" in self.audit_modes
        cross_exec = None

        for s in self.audit_ref_scales:
            if abs(float(s)) <= 1e-12:
                psnr_refscale0 = self._psnr_roi(mode_results.get(f"ref_scale_{_scale_tag(float(s))}", {}))
                break
        if cross_req:
            cross_res = mode_results.get("ref_shuffle_cross_chip", {})
            psnr_cross = self._psnr_roi(cross_res)
            if cross_res.get("status") == "ok":
                cross_exec = str(cross_res.get("executed_mode"))
        cross_pool_candidates = float("nan")
        if cross_req:
            cross_summary = mode_results.get("ref_shuffle_cross_chip", {}).get("summary", {}) or {}
            cross_pool_candidates = _safe_float(cross_summary.get("ref_pool_candidate_count_total"), float("nan"))

        # label-shuffle family: keep backward-compatible "delta_shuffle" based on first shuffle mode.
        shuffle_tags = [k for k, v in mode_results.items() if bool(v.get("requested_label_shuffle", False))]
        first_shuffle_tag = shuffle_tags[0] if shuffle_tags else None
        first_shuffle_res = mode_results.get(first_shuffle_tag, {}) if first_shuffle_tag else {}
        first_shuffle_summary = first_shuffle_res.get("summary", {}) if first_shuffle_res.get("status") == "ok" else {}
        psnr_shuffle = self._psnr_roi(first_shuffle_res) if first_shuffle_tag else float("nan")
        delta_shuffle = float(psnr_normal - psnr_shuffle) if (math.isfinite(psnr_normal) and math.isfinite(psnr_shuffle)) else float("nan")
        label_shuffle_applied = bool(first_shuffle_summary.get("label_shuffle_applied", False))
        label_shuffle_applied_fraction = _safe_float(first_shuffle_summary.get("label_shuffle_applied_fraction"), float("nan"))

        # Explicit split: farthest vs pool, alias strong always points to farthest.
        farthest_psnr = float("nan")
        farthest_delta = float("nan")
        farthest_tag = None
        farthest_requested_mode = None
        farthest_executed_mode = None
        farthest_reason = None
        farthest_exact_match_fraction = float("nan")
        farthest_gt_retrieval_top1 = float("nan")
        farthest_gt_top1_freq = float("nan")

        pool_psnr = float("nan")
        pool_delta = float("nan")
        pool_tag = None
        pool_requested_mode = None
        pool_executed_mode = None
        pool_reason = None
        pool_sample_strategy = "none"
        pool_selected_mse_roi_stats: Dict[str, Any] = {}
        pool_selected_mse_by_strategy: Dict[str, float] = {}
        pool_selected_mse_sanity_ok = float("nan")
        pool_selected_mse_sanity_note = ""
        requested_farthest = False
        requested_pool = False

        for tag_name in shuffle_tags:
            res = mode_results.get(tag_name, {})
            if res.get("status") != "ok":
                continue
            summary = res.get("summary", {}) or {}
            req_mode = str(summary.get("label_shuffle_requested_mode", res.get("requested_label_shuffle_mode", ""))).strip().lower()
            exe_mode = str(summary.get("label_shuffle_executed_mode", "none")).strip().lower()
            reason = str(summary.get("label_shuffle_executed_mode_reason", ""))
            if req_mode == "cross_gtindex_farthest":
                requested_farthest = True
            if req_mode in ("cross_chip_pool", "cross_chip_pool_farthest"):
                requested_pool = True

            if self._is_strong_label_shuffle_mode(req_mode) and exe_mode != req_mode:
                all_flags.append("WARN_LABEL_SHUFFLE_EXECUTED_MODE_MISMATCH")
                continue

            if req_mode == "cross_gtindex_farthest" and exe_mode == req_mode and farthest_tag is None:
                farthest_tag = str(tag_name)
                farthest_requested_mode = req_mode
                farthest_executed_mode = exe_mode
                farthest_reason = reason
                farthest_psnr = self._psnr_roi(res)
                farthest_delta = (
                    float(psnr_normal - farthest_psnr)
                    if (math.isfinite(psnr_normal) and math.isfinite(farthest_psnr))
                    else float("nan")
                )
                farthest_exact_match_fraction = _safe_float(summary.get("label_shuffle_exact_match_fraction"), float("nan"))
                gt_ret = summary.get("gt_retrieval", {}) or {}
                farthest_gt_retrieval_top1 = _safe_float(gt_ret.get("top1_acc"), float("nan"))
                farthest_gt_top1_freq = _safe_float(gt_ret.get("top1_gt_frequency"), float("nan"))

            if req_mode in ("cross_chip_pool", "cross_chip_pool_farthest") and exe_mode == req_mode and pool_tag is None:
                pool_tag = str(tag_name)
                pool_requested_mode = req_mode
                pool_executed_mode = exe_mode
                pool_reason = reason
                pool_psnr = self._psnr_roi(res)
                pool_delta = (
                    float(psnr_normal - pool_psnr)
                    if (math.isfinite(psnr_normal) and math.isfinite(pool_psnr))
                    else float("nan")
                )
                pool_sample_strategy = str(summary.get("label_pool_sample_strategy", "none"))
                pool_selected_mse_roi_stats = dict(summary.get("label_pool_selected_mse_roi", {}) or {})
            if req_mode in ("cross_chip_pool", "cross_chip_pool_farthest") and exe_mode == req_mode:
                strategy_i = str(summary.get("label_pool_sample_strategy", "none")).strip().lower()
                p50_i = _safe_float(((summary.get("label_pool_selected_mse_roi", {}) or {}).get("p50")), float("nan"))
                if strategy_i in ("random", "farthest", "topk_farthest") and math.isfinite(p50_i):
                    pool_selected_mse_by_strategy[strategy_i] = p50_i

        # Optional sanity check: when random and farthest are both present, farthest p50 should not be below random.
        p50_random = pool_selected_mse_by_strategy.get("random", float("nan"))
        p50_farthest = pool_selected_mse_by_strategy.get("farthest", float("nan"))
        if math.isfinite(p50_random) and math.isfinite(p50_farthest):
            pool_selected_mse_sanity_ok = float(1.0 if p50_farthest >= p50_random else 0.0)
            if p50_farthest < p50_random:
                pool_selected_mse_sanity_note = (
                    f"farthest_p50({p50_farthest:.6g}) < random_p50({p50_random:.6g})"
                )
                all_flags.append("WARN_POOL_SELECTED_MSE_SANITY_FAIL")
            else:
                pool_selected_mse_sanity_note = "farthest_p50>=random_p50"

        # Backward-compatible alias: always farthest.
        strong_shuffle_psnr = farthest_psnr
        strong_shuffle_delta = farthest_delta
        strong_shuffle_tag = farthest_tag
        strong_requested_mode = farthest_requested_mode
        strong_executed_mode = farthest_executed_mode
        strong_reason = farthest_reason
        strong_exact_match_fraction = farthest_exact_match_fraction
        strong_gt_retrieval_top1 = farthest_gt_retrieval_top1
        strong_gt_top1_freq = farthest_gt_top1_freq

        delta0 = float(psnr_normal - psnr_refscale0) if (math.isfinite(psnr_normal) and math.isfinite(psnr_refscale0)) else float("nan")
        delta_cross = float(psnr_normal - psnr_cross) if (math.isfinite(psnr_normal) and math.isfinite(psnr_cross)) else float("nan")
        delta_signal_zero = float(psnr_normal - psnr_signal_zero) if (math.isfinite(psnr_normal) and math.isfinite(psnr_signal_zero)) else float("nan")

        if math.isfinite(psnr_normal) and math.isfinite(psnr_refscale0):
            if psnr_refscale0 >= (psnr_normal - float(self.audit_ref0_max_drop_db)):
                if int(epoch) >= int(self.audit_ref_flag_warmup_epochs):
                    all_flags.append("RED_FLAG_REF_INDEPENDENT_TOO_HIGH")
                else:
                    all_flags.append("EARLY_WARN_REF_INDEPENDENT_TOO_HIGH")

        gate_ready = (
            int(epoch) >= int(self.audit_ref_flag_warmup_epochs)
            and math.isfinite(psnr_normal)
            and psnr_normal >= float(self.audit_psnr_gate_db)
        )

        if first_shuffle_tag is not None:
            if not bool(label_shuffle_applied):
                all_flags.append("WARN_LABEL_SHUFFLE_NOT_APPLIED")
            if farthest_tag is not None and math.isfinite(farthest_delta):
                if gate_ready and farthest_delta < float(self.audit_label_shuffle_min_drop_db_farthest):
                    all_flags.append("RED_FLAG_LABEL_SHUFFLE_STRONG_DROP_TOO_SMALL")
                elif farthest_delta < float(self.audit_label_shuffle_min_drop_db_farthest):
                    all_flags.append("EARLY_WARN_LABEL_SHUFFLE_STRONG_DROP_SMALL")
            elif (not requested_farthest) and (not requested_pool):
                # no strong mode requested in this audit run, keep legacy weak-warning.
                all_flags.append("EARLY_WARN_LABEL_SHUFFLE_WEAK")

            if pool_tag is not None and math.isfinite(pool_delta):
                if pool_delta < float(self.audit_label_shuffle_min_drop_db_pool):
                    if bool(self.audit_pool_as_warn):
                        all_flags.append("WARN_POOL_DROP_SMALL")
                    else:
                        if gate_ready:
                            all_flags.append("RED_FLAG_POOL_DROP_TOO_SMALL")
                        else:
                            all_flags.append("EARLY_WARN_POOL_DROP_SMALL")

        if math.isfinite(delta_signal_zero) and delta_signal_zero < float(self.audit_signal_zero_min_drop_db):
            all_flags.append("RED_FLAG_SIGNAL_ZERO_TOO_HIGH")

        debug_repro_payload = {"triggered": False, "reason": "disabled"}
        should_debug_repro = bool(self.audit_debug_repro)
        if (
            not should_debug_repro
            and first_shuffle_tag is not None
            and math.isfinite(label_shuffle_applied_fraction)
            and label_shuffle_applied_fraction >= 0.95
            and math.isfinite(delta_shuffle)
            and delta_shuffle < float(self.audit_repro_delta_thr_db)
        ):
            should_debug_repro = True
        if should_debug_repro:
            debug_repro_payload = self._run_debug_repro(epoch=int(epoch), tag=str(tag), weights_path=weights_path)
            if bool(debug_repro_payload.get("triggered")):
                repro_psnr_normal = _safe_float(debug_repro_payload.get("normal_psnr_roi"), float("nan"))
                repro_psnr_shuffle = _safe_float(debug_repro_payload.get("label_shuffle_psnr_roi"), float("nan"))
                if math.isfinite(psnr_normal) and math.isfinite(repro_psnr_normal):
                    if abs(psnr_normal - repro_psnr_normal) > 1e-4:
                        all_flags.append("AUDIT_LABEL_SHUFFLE_MISMATCH")
                if math.isfinite(psnr_shuffle) and math.isfinite(repro_psnr_shuffle):
                    if abs(psnr_shuffle - repro_psnr_shuffle) > 1e-4:
                        all_flags.append("AUDIT_LABEL_SHUFFLE_MISMATCH")

        # per-epoch full record
        full_metrics = {
            k: self._collect_mode_metric_snapshot(v) for k, v in mode_results.items()
        }
        elapsed_vals = [
            _safe_float(v.get("elapsed_s"), float("nan"))
            for v in mode_results.values()
            if math.isfinite(_safe_float(v.get("elapsed_s"), float("nan")))
        ]
        audit_elapsed_total_s = float(sum(elapsed_vals)) if elapsed_vals else float("nan")
        audit_elapsed_max_s = float(max(elapsed_vals)) if elapsed_vals else float("nan")
        audit_elapsed_avg_s = float(audit_elapsed_total_s / max(1, len(elapsed_vals))) if elapsed_vals else float("nan")
        metrics_record = {
            "epoch": int(epoch),
            "tag": str(tag),
            "timestamp": float(time.time()),
            "stop_reason": str(stop_reason),
            "model_family": str(self.model_family),
            "model_output_mode": str(self.model_output_mode),
            "train_npz_path": str(self.train_npz),
            "val_npz_path": str(self.val_npz),
            "train_sha1": self.runtime_check.get("train_sha1"),
            "val_sha1": self.runtime_check.get("val_sha1"),
            "train_chips": self.runtime_check.get("train_chip_ids", []),
            "val_chips": self.runtime_check.get("val_chip_ids", []),
            "chip_intersection": self.runtime_check.get("chip_intersection", []),
            "git_commit": self.runtime_check.get("git_commit_hash"),
            "ref_pool_path": (str(self.audit_ref_pool_npz) if self.audit_ref_pool_npz is not None else (str(self.audit_ref_pool_dir) if self.audit_ref_pool_dir is not None else None)),
            "mode_results": full_metrics,
            "psnr_roi_normal": psnr_normal,
            "psnr_roi_refscale0": psnr_refscale0,
            "delta0": delta0,
            "delta_cross": delta_cross,
            "delta_shuffle": delta_shuffle,
            "psnr_roi_label_shuffle_farthest": farthest_psnr,
            "delta_shuffle_farthest": farthest_delta,
            "psnr_roi_label_shuffle_pool": pool_psnr,
            "delta_shuffle_pool": pool_delta,
            "psnr_roi_label_shuffle_strong": strong_shuffle_psnr,
            "delta_shuffle_strong": strong_shuffle_delta,
            "label_shuffle_strong_mode_tag": strong_shuffle_tag,
            "label_shuffle_strong_requested_mode": strong_requested_mode,
            "label_shuffle_strong_executed_mode": strong_executed_mode,
            "label_shuffle_strong_reason": strong_reason,
            "label_shuffle_pool_mode_tag": pool_tag,
            "label_shuffle_pool_requested_mode": pool_requested_mode,
            "label_shuffle_pool_executed_mode": pool_executed_mode,
            "label_shuffle_pool_reason": pool_reason,
            "delta_signal_zero": delta_signal_zero,
            "label_shuffle_applied": bool(label_shuffle_applied),
            "label_shuffle_applied_fraction": label_shuffle_applied_fraction,
            "label_shuffle_exact_match_fraction_strong": strong_exact_match_fraction,
            "label_pool_sample_strategy": str(pool_sample_strategy),
            "label_pool_selected_mse_roi_stats": dict(pool_selected_mse_roi_stats),
            "label_pool_selected_mse_roi_p50": _safe_float(pool_selected_mse_roi_stats.get("p50"), float("nan")),
            "label_pool_selected_mse_sanity_ok": pool_selected_mse_sanity_ok,
            "label_pool_selected_mse_sanity_note": pool_selected_mse_sanity_note,
            "gt_retrieval_top1_acc": strong_gt_retrieval_top1,
            "gt_retrieval_top1_gt_frequency": strong_gt_top1_freq,
            "crosschip_requested": bool(cross_req),
            "crosschip_executed": cross_exec,
            "ref_pool_candidate_count": cross_pool_candidates,
            "debug_repro": debug_repro_payload,
            "audit_elapsed_total_s": audit_elapsed_total_s,
            "audit_elapsed_max_s": audit_elapsed_max_s,
            "audit_elapsed_avg_s": audit_elapsed_avg_s,
            "flags": sorted(set(str(x) for x in all_flags)),
            "failures": failure_details,
        }
        _append_jsonl(self.audit_metrics_jsonl, metrics_record)

        trend_row = {
            "epoch": int(epoch),
            "tag": str(tag),
            "model_family": str(self.model_family),
            "model_output_mode": str(self.model_output_mode),
            "psnr_roi_normal": psnr_normal,
            "psnr_roi_refscale0": psnr_refscale0,
            "delta0": delta0,
            "delta_cross": delta_cross,
            "delta_shuffle": delta_shuffle,
            "psnr_roi_label_shuffle_farthest": farthest_psnr,
            "delta_shuffle_farthest": farthest_delta,
            "psnr_roi_label_shuffle_pool": pool_psnr,
            "delta_shuffle_pool": pool_delta,
            "psnr_roi_label_shuffle_strong": strong_shuffle_psnr,
            "delta_shuffle_strong": strong_shuffle_delta,
            "label_shuffle_strong_mode_tag": strong_shuffle_tag,
            "delta_signal_zero": delta_signal_zero,
            "label_shuffle_applied": bool(label_shuffle_applied),
            "label_shuffle_applied_fraction": label_shuffle_applied_fraction,
            "label_shuffle_exact_match_fraction_strong": strong_exact_match_fraction,
            "label_pool_sample_strategy": str(pool_sample_strategy),
            "label_pool_selected_mse_roi_p50": _safe_float(pool_selected_mse_roi_stats.get("p50"), float("nan")),
            "label_pool_selected_mse_sanity_ok": pool_selected_mse_sanity_ok,
            "gt_retrieval_top1_acc": strong_gt_retrieval_top1,
            "gt_retrieval_top1_gt_frequency": strong_gt_top1_freq,
            "audit_elapsed_total_s": audit_elapsed_total_s,
            "audit_elapsed_max_s": audit_elapsed_max_s,
            "audit_elapsed_avg_s": audit_elapsed_avg_s,
            "flags": ";".join(sorted(set(str(x) for x in all_flags))),
            "crosschip_requested": int(bool(cross_req)),
            "crosschip_executed": ("" if cross_exec is None else cross_exec),
        }
        _append_csv_row(self.audit_trends_csv, trend_row)

        _append_jsonl(
            self.audit_flags_jsonl,
            {
                "epoch": int(epoch),
                "tag": str(tag),
                "flag_codes": sorted(set(str(x) for x in all_flags)),
                "snapshot_metrics": {
                    "psnr_roi_normal": psnr_normal,
                    "psnr_roi_refscale0": psnr_refscale0,
                    "delta0": delta0,
                    "delta_cross": delta_cross,
                    "delta_shuffle": delta_shuffle,
                    "delta_shuffle_farthest": farthest_delta,
                    "delta_shuffle_pool": pool_delta,
                    "delta_signal_zero": delta_signal_zero,
                },
                "reason_detail": {
                    "mode_failures": failure_details,
                    "crosschip_requested": bool(cross_req),
                    "crosschip_executed": cross_exec,
                },
            },
        )

        # sentinel
        self._save_sentinel_png(tag=str(tag), weights_path=weights_path)

        self.completed_tags.add(tag_norm)
        if all_flags and self.audit_hard_fail:
            raise RuntimeError(f"Audit hard-fail at epoch={epoch}, tag={tag}, flags={sorted(set(all_flags))}")

    def on_epoch_end(self, payload: Dict[str, Any]) -> None:
        epoch = int(payload.get("epoch", 0))
        if not self.should_run_epoch(epoch):
            return
        tag = f"epoch_{epoch:04d}"
        weights_path = self._save_epoch_checkpoint(payload, epoch=epoch, tag=tag)
        self._run_audit(
            epoch=epoch,
            tag=tag,
            weights_path=weights_path,
            stop_reason="periodic",
        )

    def on_train_end(self, payload: Dict[str, Any]) -> None:
        if not self.audit_on_train_end:
            return
        epoch_final = int(payload.get("epoch_final", 0))
        epoch_best = int(payload.get("epoch_best", 0))
        stop_reason = str(payload.get("stop_reason", "unknown"))

        if epoch_final > 0:
            tag_final = "epoch_final"
            weights_final = self._save_epoch_checkpoint(payload, epoch=epoch_final, tag=tag_final)
            self._run_audit(
                epoch=epoch_final,
                tag=tag_final,
                weights_path=weights_final,
                stop_reason=stop_reason,
            )

        if self.audit_on_best and epoch_best > 0 and epoch_best != epoch_final:
            best_ckpt = payload.get("best_ckpt_path", None)
            if best_ckpt is not None and Path(best_ckpt).exists():
                self._run_audit(
                    epoch=epoch_best,
                    tag="epoch_best",
                    weights_path=Path(best_ckpt),
                    stop_reason=stop_reason,
                )
            else:
                _append_jsonl(
                    self.audit_flags_jsonl,
                    {
                        "epoch": int(epoch_best),
                        "tag": "epoch_best",
                        "flag_codes": ["AUDIT_EVAL_FAILED"],
                        "snapshot_metrics": {},
                        "reason_detail": {"message": "best_ckpt_path missing for epoch_best audit"},
                    },
                )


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
    lambda_rgmean: Optional[float] = typer.Option(None, "--lambda-rgmean", help="ROI-mean ratio loss权重（显式传入时覆盖preset）"),
    ratio_eps: float = typer.Option(1e-4, "--ratio-eps", help="ratio/logratio 数值稳定 epsilon"),
    ratio_weight_mode: str = typer.Option("none", "--ratio-weight-mode", help="none|sum_gt|sum_gt_pow"),
    ratio_gamma: float = typer.Option(1.0, "--ratio-gamma", help="ratio weight gamma (sum_gt_pow)"),
    ratio_valid_min_g: float = typer.Option(0.02, "--ratio-valid-min-g", help="ratio/logratio valid门控阈值(G_gt>=x)"),
    lambda_delta: float = typer.Option(0.0, "--lambda-delta", help="Residual delta regularization weight"),
    lambda_ccm_reg: float = typer.Option(0.0, "--lambda-ccm-reg", help="CCM regularization weight"),
    ccm_reg_alpha_b: float = typer.Option(1.0, "--ccm-reg-alpha-b", help="CCM regularization alpha on bias term"),
    model_family: str = typer.Option("ref_unet", "--model-family", help="模型族: ref_unet|ccm_affine_v1|ccm_smallres_v1|ccm_smallres_v2"),
    ccm_sm_scale: float = typer.Option(0.1, "--ccm-sm-scale", help="CCM matrix delta scale"),
    ccm_sb_scale: float = typer.Option(0.05, "--ccm-sb-scale", help="CCM bias delta scale"),
    delta_small_scale: float = typer.Option(0.10, "--delta-small-scale", help="ccm_smallres_v1 residual amplitude scale"),
    g_guardrail_floor: float = typer.Option(0.02, "--g-guardrail-floor", help="ccm_smallres_v2 G-channel guardrail floor"),
    g_guardrail_drop_max: float = typer.Option(0.05, "--g-guardrail-drop-max", help="ccm_smallres_v2 max allowed G drop vs pred_ccm"),
    g_guardrail_enabled: bool = typer.Option(True, "--g-guardrail-enabled/--no-g-guardrail-enabled", help="Enable ccm_smallres_v2 G guardrail"),
    model_output_mode: str = typer.Option("direct", "--model-output-mode", help="模型输出模式: direct|residual"),
    ratio_mode: str = typer.Option("pixel", "--ratio-mode", help="ratio模式: pixel|roi_mean"),
    ratio_mask: str = typer.Option("auto", "--ratio-mask", help="ratio像素掩膜: auto|full|roi|brightness"),
    ratio_brightness_g_min: float = typer.Option(0.02, "--ratio-brightness-g-min", help="brightness ratio mask阈值(G_gt>=x)"),
    ratio_denom_min: Optional[float] = typer.Option(None, "--ratio-denom-min", help="pseudo-ratio denominator clamp (None=legacy)"),
    rgmean_form: str = typer.Option("log", "--rgmean-form", help="ROI-mean ratio形式: log|l2"),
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
    early_stop: bool = typer.Option(True, "--early-stop/--no-early-stop", help="启用基于ROI-PSNR的early stopping"),
    early_stop_patience: int = typer.Option(30, "--early-stop-patience", help="early stop patience (epochs)"),
    early_stop_min_delta: float = typer.Option(0.01, "--early-stop-min-delta", help="early stop最小提升阈值"),
    early_stop_min_epochs: int = typer.Option(40, "--early-stop-min-epochs", help="early stop最小训练轮数"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="详细日志"),
    audit_epochs: str = typer.Option("", "--audit-epochs", help="审计epoch列表，如 1,3,5,10"),
    audit_every: int = typer.Option(0, "--audit-every", help="每N个epoch审计一次（与audit-epochs互斥）"),
    audit_modes: Optional[str] = typer.Option(None, "--audit-modes", help="审计模式列表"),
    audit_label_shuffle_mode: str = typer.Option(
        "cross_gtindex_farthest",
        "--audit-label-shuffle-mode",
        help="label_shuffle模式: any|cross_gtindex|cross_gtindex_farthest|cross_chip_pool|cross_chip_pool_farthest",
    ),
    audit_label_pool_npz: Optional[Path] = typer.Option(None, "--audit-label-pool-npz", help="label cross-chip pool npz"),
    audit_label_pool_dir: Optional[Path] = typer.Option(None, "--audit-label-pool-dir", help="label cross-chip pool dir"),
    audit_label_pool_allow_same_chip: bool = typer.Option(
        False,
        "--audit-label-pool-allow-same-chip/--no-audit-label-pool-allow-same-chip",
        help="label pool是否允许同chip候选（默认否）",
    ),
    audit_label_pool_sample: str = typer.Option(
        "farthest",
        "--audit-label-pool-sample",
        help="cross-chip label pool策略: random|farthest|topk_farthest",
    ),
    audit_label_pool_topk: int = typer.Option(8, "--audit-label-pool-topk", help="topk_farthest 的K值"),
    audit_label_pool_max_candidates: int = typer.Option(0, "--audit-label-pool-max-candidates", help="label pool每样本最大候选数(0=不限制)"),
    audit_exact_match_eps: float = typer.Option(
        1e-12,
        "--audit-exact-match-eps",
        help="label shuffle exact-match epsilon",
    ),
    audit_ref_scales: str = typer.Option("0,0.2,0.5,1.0", "--audit-ref-scales", help="ref_scale 审计列表"),
    audit_max_batches: int = typer.Option(0, "--audit-max-batches", help="审计时最多评测批次数，0=全量"),
    audit_device: str = typer.Option("same", "--audit-device", help="same|cpu|cuda"),
    audit_hard_fail: bool = typer.Option(False, "--audit-hard-fail/--no-audit-hard-fail", help="审计触发flag是否中止训练"),
    audit_strict_modes: bool = typer.Option(False, "--audit-strict-modes/--no-audit-strict-modes", help="cross-chip不可用时是否严格失败"),
    audit_ref_pool_npz: Optional[Path] = typer.Option(None, "--audit-ref-pool-npz", help="cross-chip ref pool npz"),
    audit_ref_pool_dir: Optional[Path] = typer.Option(None, "--audit-ref-pool-dir", help="cross-chip ref pool dir"),
    audit_on_train_end: bool = typer.Option(True, "--audit-on-train-end/--no-audit-on-train-end", help="训练结束后补跑审计"),
    audit_on_best: bool = typer.Option(True, "--audit-on-best/--no-audit-on-best", help="训练结束时审计best模型"),
    audit_debug_repro: bool = typer.Option(False, "--audit-debug-repro/--no-audit-debug-repro", help="运行normal/label_shuffle双跑复现"),
    audit_repro_delta_thr_db: float = typer.Option(2.0, "--audit-repro-delta-thr-db", help="触发自动复现的delta_shuffle阈值"),
    audit_ref_flag_warmup_epochs: int = typer.Option(5, "--audit-ref-flag-warmup-epochs", help="ref相关flag warmup epoch"),
    audit_psnr_gate_db: float = typer.Option(19.0, "--audit-psnr-gate-db", help="label_shuffle红线触发的PSNR门槛"),
    sentinel_k: int = typer.Option(16, "--sentinel-k", help="sentinel样本数量"),
    sentinel_seed: int = typer.Option(123, "--sentinel-seed", help="sentinel采样种子"),
    sentinel_ids_file: Optional[Path] = typer.Option(None, "--sentinel-ids-file", help="固定sentinel索引文件"),
    audit_ref0_max_drop_db: float = typer.Option(3.0, "--audit-ref0-max-drop-db", help="ref_scale=0 相对normal最大允许降幅"),
    audit_label_shuffle_min_drop_db_farthest: float = typer.Option(3.0, "--audit-label-shuffle-min-drop-db-farthest", help="cross_gtindex_farthest 最小降幅阈值"),
    audit_label_shuffle_min_drop_db_pool: float = typer.Option(3.0, "--audit-label-shuffle-min-drop-db-pool", help="cross_chip_pool 最小降幅阈值"),
    audit_pool_as_warn: bool = typer.Option(True, "--audit-pool-as-warn/--no-audit-pool-as-warn", help="pool降幅不足默认仅告警(非红旗)"),
    audit_label_shuffle_min_drop_db: Optional[float] = typer.Option(None, "--audit-label-shuffle-min-drop-db", help="(legacy) 同时设置farthest/pool阈值"),
    audit_signal_zero_min_drop_db: float = typer.Option(3.0, "--audit-signal-zero-min-drop-db", help="signal_zero最小降幅阈值"),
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
            lambda_rgmean=lambda_rgmean,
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
    ratio_mode = str(ratio_mode).strip().lower()
    model_output_mode = str(model_output_mode).strip().lower()
    model_family = str(model_family).strip().lower()
    rgmean_form = str(rgmean_form).strip().lower()
    if model_family not in ("ref_unet", "ccm_affine_v1", "ccm_smallres_v1", "ccm_smallres_v2"):
        console.print(f"[bold red]Error: unsupported --model-family={model_family}[/bold red]")
        raise typer.Exit(code=1)
    if ratio_mode not in ("pixel", "roi_mean"):
        console.print(f"[bold red]Error: unsupported --ratio-mode={ratio_mode}[/bold red]")
        raise typer.Exit(code=1)
    if model_output_mode not in ("direct", "residual"):
        console.print(f"[bold red]Error: unsupported --model-output-mode={model_output_mode}[/bold red]")
        raise typer.Exit(code=1)
    if rgmean_form not in ("log", "l2"):
        console.print(f"[bold red]Error: unsupported --rgmean-form={rgmean_form}[/bold red]")
        raise typer.Exit(code=1)
    try:
        ratio_mask_effective = resolve_ratio_mask_effective(
            ratio_mask_effective=str(ratio_mask),
            use_roi_mask=bool(use_roi_mask),
        )
    except ValueError as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        raise typer.Exit(code=1)
    if ratio_denom_min is not None and float(ratio_denom_min) <= 0.0:
        console.print("[bold red]Error: --ratio-denom-min must be > 0 when specified.[/bold red]")
        raise typer.Exit(code=1)
    if float(lambda_delta) < 0.0:
        console.print("[bold red]Error: --lambda-delta must be >= 0.[/bold red]")
        raise typer.Exit(code=1)
    if float(lambda_ccm_reg) < 0.0:
        console.print("[bold red]Error: --lambda-ccm-reg must be >= 0.[/bold red]")
        raise typer.Exit(code=1)
    if float(ccm_reg_alpha_b) < 0.0:
        console.print("[bold red]Error: --ccm-reg-alpha-b must be >= 0.[/bold red]")
        raise typer.Exit(code=1)
    if float(ccm_sm_scale) <= 0.0 or float(ccm_sb_scale) <= 0.0:
        console.print("[bold red]Error: --ccm-sm-scale/--ccm-sb-scale must be > 0.[/bold red]")
        raise typer.Exit(code=1)
    if float(delta_small_scale) <= 0.0:
        console.print("[bold red]Error: --delta-small-scale must be > 0.[/bold red]")
        raise typer.Exit(code=1)
    if float(g_guardrail_floor) < 0.0:
        console.print("[bold red]Error: --g-guardrail-floor must be >= 0.[/bold red]")
        raise typer.Exit(code=1)
    if float(g_guardrail_drop_max) < 0.0:
        console.print("[bold red]Error: --g-guardrail-drop-max must be >= 0.[/bold red]")
        raise typer.Exit(code=1)
    if model_family not in ("ccm_affine_v1", "ccm_smallres_v1", "ccm_smallres_v2") and float(lambda_ccm_reg) > 0.0:
        console.print("[bold red]Error: --lambda-ccm-reg>0 requires --model-family ccm_affine_v1|ccm_smallres_v1|ccm_smallres_v2.[/bold red]")
        raise typer.Exit(code=1)

    lam_ratio_eff = float(effective_lambdas.get("lambda_ratio", 0.0))
    lam_logratio_eff = float(effective_lambdas.get("lambda_logratio", 0.0))
    lam_rgmean_eff = float(effective_lambdas.get("lambda_rgmean", 0.0))
    if ratio_mode == "roi_mean":
        if lam_rgmean_eff <= 0.0:
            console.print("[bold red]Error: ratio_mode=roi_mean requires lambda_rgmean > 0.[/bold red]")
            raise typer.Exit(code=1)
        if abs(lam_ratio_eff) > 1e-12 or abs(lam_logratio_eff) > 1e-12:
            console.print(
                "[bold red]Error: ratio_mode=roi_mean forbids lambda_ratio/lambda_logratio (must both be 0).[/bold red]"
            )
            raise typer.Exit(code=1)
    else:
        if abs(lam_rgmean_eff) > 1e-12:
            console.print("[bold red]Error: ratio_mode=pixel requires lambda_rgmean == 0.[/bold red]")
            raise typer.Exit(code=1)

    console.print(
        "Early stop: "
        f"{'ON' if early_stop else 'OFF'} "
        f"(patience={int(early_stop_patience)}, min_delta={float(early_stop_min_delta)}, min_epochs={int(early_stop_min_epochs)})"
    )
    console.print(
        "Loss preset/effective lambdas: "
        f"{loss_preset} -> cos={effective_lambdas['lambda_cos']}, "
        f"ratio={effective_lambdas['lambda_ratio']}, "
        f"logratio={effective_lambdas['lambda_logratio']}, "
        f"rgmean={effective_lambdas['lambda_rgmean']}, "
        f"delta={float(lambda_delta)}, ccm_reg={float(lambda_ccm_reg)} "
        f"(model_family={model_family})"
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

    if int(audit_every) > 0 and str(audit_epochs).strip():
        console.print("[bold red]Error: --audit-epochs and --audit-every are mutually exclusive.[/bold red]")
        raise typer.Exit(code=1)
    audit_epoch_set: Set[int] = set()
    if str(audit_epochs).strip():
        try:
            audit_epoch_set = set(_parse_int_csv(str(audit_epochs)))
        except Exception as e:
            console.print(f"[bold red]Error parsing --audit-epochs: {e}[/bold red]")
            raise typer.Exit(code=1)
    elif int(audit_every) > 0:
        audit_epoch_set = set(range(int(audit_every), int(epochs) + 1, int(audit_every)))

    audit_enabled = bool(len(audit_epoch_set) > 0)
    audit_modes_list: List[str] = []
    audit_ref_scales_list: List[float] = []
    if audit_enabled:
        if val_abs is None:
            console.print("[bold red]Error: audit requires --val-npz (val_real holdout).[/bold red]")
            raise typer.Exit(code=1)
        if str(audit_device).lower() not in ("same", "cpu", "cuda"):
            console.print("[bold red]Error: --audit-device must be same|cpu|cuda.[/bold red]")
            raise typer.Exit(code=1)
        if audit_ref_pool_npz is not None and audit_ref_pool_dir is not None:
            console.print("[bold red]Error: only one of --audit-ref-pool-npz / --audit-ref-pool-dir is allowed.[/bold red]")
            raise typer.Exit(code=1)
        if audit_label_pool_npz is not None and audit_label_pool_dir is not None:
            console.print("[bold red]Error: only one of --audit-label-pool-npz / --audit-label-pool-dir is allowed.[/bold red]")
            raise typer.Exit(code=1)

        val_payload_for_audit = np.load(val_abs, allow_pickle=True)
        if "trace_is_augmented" in val_payload_for_audit.files:
            is_aug = np.asarray(val_payload_for_audit["trace_is_augmented"]).astype(np.int32)
            if is_aug.size > 0 and np.any(is_aug != 0):
                console.print("[bold red]Error: audit expects val_real (trace_is_augmented all 0).[/bold red]")
                raise typer.Exit(code=1)
        else:
            console.print("[bold red]Error: val NPZ missing trace_is_augmented; cannot enforce val_real audit contract.[/bold red]")
            raise typer.Exit(code=1)

        if ctx.get_parameter_source("audit_modes") == ParameterSource.COMMANDLINE and audit_modes is not None:
            audit_modes_list = _normalize_mode_tokens(str(audit_modes))
        else:
            audit_modes_list = ["label_shuffle", "ref_scale", "sig_zero", "ref_shuffle_same_chip"]
        allowed_modes = {
            "label_shuffle",
            "label_shuffle_cross_gtindex_farthest",
            "label_shuffle_cross_chip_pool",
            "label_shuffle_cross_chip_pool_farthest",
            "ref_scale",
            "sig_zero",
            "ref_shuffle_same_chip",
            "ref_shuffle_cross_chip",
        }
        bad_modes = [m for m in audit_modes_list if m not in allowed_modes]
        if bad_modes:
            console.print(f"[bold red]Error: unsupported audit modes: {bad_modes}[/bold red]")
            raise typer.Exit(code=1)
        valid_ls_modes = {"any", "cross_gtindex", "cross_gtindex_farthest", "cross_chip_pool", "cross_chip_pool_farthest"}
        audit_label_shuffle_mode = str(audit_label_shuffle_mode).strip().lower()
        if audit_label_shuffle_mode not in valid_ls_modes:
            console.print(
                f"[bold red]Error: --audit-label-shuffle-mode must be one of {sorted(valid_ls_modes)}, got {audit_label_shuffle_mode}[/bold red]"
            )
            raise typer.Exit(code=1)
        pool_sample_opts = {"random", "farthest", "topk_farthest"}
        audit_label_pool_sample = str(audit_label_pool_sample).strip().lower()
        if audit_label_pool_sample not in pool_sample_opts:
            console.print(
                f"[bold red]Error: --audit-label-pool-sample must be one of {sorted(pool_sample_opts)}, got {audit_label_pool_sample}[/bold red]"
            )
            raise typer.Exit(code=1)
        if int(audit_label_pool_topk) <= 0:
            console.print("[bold red]Error: --audit-label-pool-topk must be > 0.[/bold red]")
            raise typer.Exit(code=1)
        if int(audit_label_pool_max_candidates) < 0:
            console.print("[bold red]Error: --audit-label-pool-max-candidates must be >= 0.[/bold red]")
            raise typer.Exit(code=1)

        # legacy single threshold fallback: only applies when both new thresholds are not explicitly set.
        if (
            audit_label_shuffle_min_drop_db is not None
            and ctx.get_parameter_source("audit_label_shuffle_min_drop_db") == ParameterSource.COMMANDLINE
            and ctx.get_parameter_source("audit_label_shuffle_min_drop_db_farthest") != ParameterSource.COMMANDLINE
            and ctx.get_parameter_source("audit_label_shuffle_min_drop_db_pool") != ParameterSource.COMMANDLINE
        ):
            audit_label_shuffle_min_drop_db_farthest = float(audit_label_shuffle_min_drop_db)
            audit_label_shuffle_min_drop_db_pool = float(audit_label_shuffle_min_drop_db)

        try:
            audit_ref_scales_list = _parse_float_csv(str(audit_ref_scales))
        except Exception as e:
            console.print(f"[bold red]Error parsing --audit-ref-scales: {e}[/bold red]")
            raise typer.Exit(code=1)
        if not audit_ref_scales_list:
            audit_ref_scales_list = [0.0, 1.0]
        if all(abs(float(v)) > 1e-12 for v in audit_ref_scales_list):
            audit_ref_scales_list = [0.0] + audit_ref_scales_list
        console.print(
            f"Audit enabled: epochs={sorted(audit_epoch_set)} "
            f"modes={audit_modes_list} label_mode={audit_label_shuffle_mode} "
            f"pool_sample={audit_label_pool_sample} ref_scales={audit_ref_scales_list} device={audit_device}"
        )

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
    if int(early_stop_patience) <= 0:
        console.print("[bold red]Error: --early-stop-patience must be > 0[/bold red]")
        raise typer.Exit(code=1)
    if float(early_stop_min_delta) < 0.0:
        console.print("[bold red]Error: --early-stop-min-delta must be >= 0[/bold red]")
        raise typer.Exit(code=1)
    if int(early_stop_min_epochs) < 1:
        console.print("[bold red]Error: --early-stop-min-epochs must be >= 1[/bold red]")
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

    audit_runner: Optional[PeriodicAuditRunner] = None
    if audit_enabled and val_abs is not None:
        audit_runner = PeriodicAuditRunner(
            output_dir=output_dir,
            eval_script=Path(__file__).resolve().parent / "eval_stage2_roi_metrics.py",
            train_npz=train_abs,
            val_npz=val_abs,
            runtime_check=runtime_check,
            audit_epochs=audit_epoch_set,
            audit_modes=audit_modes_list,
            audit_ref_scales=audit_ref_scales_list,
            audit_max_batches=int(audit_max_batches),
            audit_device=str(audit_device).lower(),
            audit_hard_fail=bool(audit_hard_fail),
            audit_strict_modes=bool(audit_strict_modes),
            audit_ref_pool_npz=audit_ref_pool_npz,
            audit_ref_pool_dir=audit_ref_pool_dir,
            audit_label_shuffle_mode=str(audit_label_shuffle_mode),
            audit_label_pool_npz=audit_label_pool_npz,
            audit_label_pool_dir=audit_label_pool_dir,
            audit_label_pool_allow_same_chip=bool(audit_label_pool_allow_same_chip),
            audit_label_pool_sample=str(audit_label_pool_sample),
            audit_label_pool_topk=int(audit_label_pool_topk),
            audit_label_pool_max_candidates=int(audit_label_pool_max_candidates),
            audit_exact_match_eps=float(audit_exact_match_eps),
            audit_on_train_end=bool(audit_on_train_end),
            audit_on_best=bool(audit_on_best),
            audit_debug_repro=bool(audit_debug_repro),
            audit_repro_delta_thr_db=float(audit_repro_delta_thr_db),
            audit_ref_flag_warmup_epochs=int(audit_ref_flag_warmup_epochs),
            audit_psnr_gate_db=float(audit_psnr_gate_db),
            sentinel_k=int(sentinel_k),
            sentinel_seed=int(sentinel_seed),
            sentinel_ids_file=sentinel_ids_file,
            train_device_arg=str(device),
            roi_radius=int(roi_radius),
            audit_ref0_max_drop_db=float(audit_ref0_max_drop_db),
            audit_label_shuffle_min_drop_db_farthest=float(audit_label_shuffle_min_drop_db_farthest),
            audit_label_shuffle_min_drop_db_pool=float(audit_label_shuffle_min_drop_db_pool),
            audit_pool_as_warn=bool(audit_pool_as_warn),
            audit_signal_zero_min_drop_db=float(audit_signal_zero_min_drop_db),
            model_output_mode=str(model_output_mode),
            model_family=str(model_family),
            ccm_sm_scale=float(ccm_sm_scale),
            ccm_sb_scale=float(ccm_sb_scale),
            delta_small_scale=float(delta_small_scale),
            g_guardrail_floor=float(g_guardrail_floor),
            g_guardrail_drop_max=float(g_guardrail_drop_max),
            g_guardrail_enabled=bool(g_guardrail_enabled),
        )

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
    signal_channels = int(first_batch[0].shape[1])
    ref_channels = int(first_batch[1].shape[1])
    console.print(f"signal channels: expected 3, got {signal_channels}")
    console.print(f"ref_in channels: expected 9, got {ref_channels}")
    if signal_channels != 3:
        console.print("[bold red]Error: signal_in channel mismatch. Abort training.[/bold red]")
        raise typer.Exit(code=1)
    if ref_channels != 9:
        console.print("[bold red]Error: ref_in channel mismatch. Abort training.[/bold red]")
        raise typer.Exit(code=1)
    
    # ==================== 初始化模型 ====================
    console.print("[bold]Initializing model...[/bold]")
    
    model = _build_stage2_model(
        model_family=str(model_family),
        signal_channels=3,
        ref_channels=9,
        out_channels=3,
        ccm_sm_scale=float(ccm_sm_scale),
        ccm_sb_scale=float(ccm_sb_scale),
        delta_small_scale=float(delta_small_scale),
        g_guardrail_floor=float(g_guardrail_floor),
        g_guardrail_drop_max=float(g_guardrail_drop_max),
        g_guardrail_enabled=bool(g_guardrail_enabled),
    ).to(device_obj)
    console.print("Model in_channels: signal=3, ref=9, total=12")
    console.print(f"Model family: {model_family}")
    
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
        lambda_rgmean=effective_lambdas["lambda_rgmean"],
        ratio_eps=ratio_eps,
        ratio_weight_mode=ratio_weight_mode,
        ratio_gamma=ratio_gamma,
        use_roi_mask=use_roi_mask,
        ratio_mode=ratio_mode,
        ratio_mask_effective=ratio_mask_effective,
        ratio_brightness_g_min=ratio_brightness_g_min,
        ratio_denom_min=ratio_denom_min,
        ratio_valid_min_g=ratio_valid_min_g,
        lambda_delta=float(lambda_delta),
        lambda_ccm_reg=float(lambda_ccm_reg),
        ccm_reg_alpha_b=float(ccm_reg_alpha_b),
        rgmean_form=rgmean_form,
        cosine_scope="full",
    ).to(device_obj)
    
    console.print(
        "Loss: Composite "
        f"(preset={loss_preset}, roi_radius={roi_radius}, edge={edge_weight}, "
        f"lambda_cos={effective_lambdas['lambda_cos']}, lambda_ratio={effective_lambdas['lambda_ratio']}, "
        f"lambda_logratio={effective_lambdas['lambda_logratio']}, lambda_rgmean={effective_lambdas['lambda_rgmean']}, "
        f"ratio_mode={ratio_mode}, ratio_mask_input={ratio_mask}, ratio_mask_effective={ratio_mask_effective}, "
        f"ratio_brightness_g_min={ratio_brightness_g_min}, ratio_denom_min={ratio_denom_min}, "
        f"rgmean_form={rgmean_form}, ratio_eps={ratio_eps}, "
        f"ratio_weight_mode={ratio_weight_mode}, ratio_gamma={ratio_gamma}, "
        f"ratio_valid_min_g={ratio_valid_min_g}, use_roi_mask={use_roi_mask}, "
        f"model_output_mode={model_output_mode}, lambda_delta={float(lambda_delta)}, "
        f"model_family={model_family}, ccm_sm_scale={float(ccm_sm_scale)}, "
        f"ccm_sb_scale={float(ccm_sb_scale)}, delta_small_scale={float(delta_small_scale)}, "
        f"g_guardrail_floor={float(g_guardrail_floor)}, g_guardrail_drop_max={float(g_guardrail_drop_max)}, "
        f"g_guardrail_enabled={bool(g_guardrail_enabled)}, "
        f"lambda_ccm_reg={float(lambda_ccm_reg)}, "
        f"ccm_reg_alpha_b={float(ccm_reg_alpha_b)})"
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
            "model_family": str(model_family),
            "ccm_sm_scale": float(ccm_sm_scale),
            "ccm_sb_scale": float(ccm_sb_scale),
            "delta_small_scale": float(delta_small_scale),
            "g_guardrail_floor": float(g_guardrail_floor),
            "g_guardrail_drop_max": float(g_guardrail_drop_max),
            "g_guardrail_enabled": bool(g_guardrail_enabled),
            "lambda_cos_effective": float(effective_lambdas["lambda_cos"]),
            "lambda_ratio_effective": float(effective_lambdas["lambda_ratio"]),
            "lambda_logratio_effective": float(effective_lambdas["lambda_logratio"]),
            "lambda_rgmean_effective": float(effective_lambdas["lambda_rgmean"]),
            "lambda_delta_effective": float(lambda_delta),
            "lambda_ccm_reg_effective": float(lambda_ccm_reg),
            "ccm_reg_alpha_b": float(ccm_reg_alpha_b),
            "lambda_cos_input": float(lambda_cos),
            "lambda_ratio_input": (None if lambda_ratio is None else float(lambda_ratio)),
            "lambda_logratio_input": (None if lambda_logratio is None else float(lambda_logratio)),
            "lambda_rgmean_input": (None if lambda_rgmean is None else float(lambda_rgmean)),
            "lambda_delta_input": float(lambda_delta),
            "lambda_ccm_reg_input": float(lambda_ccm_reg),
            "ratio_mode": str(ratio_mode),
            "model_output_mode": str(model_output_mode),
            "ratio_mask_input": str(ratio_mask),
            "ratio_mask_effective": str(ratio_mask_effective),
            "ratio_brightness_g_min": float(ratio_brightness_g_min),
            "ratio_denom_min": (None if ratio_denom_min is None else float(ratio_denom_min)),
            "rgmean_form": str(rgmean_form),
            "ratio_eps": float(ratio_eps),
            "ratio_weight_mode": str(ratio_weight_mode),
            "ratio_gamma": float(ratio_gamma),
            "ratio_valid_min_g": float(ratio_valid_min_g),
            "use_roi_mask": bool(use_roi_mask),
            "roi_radius": int(roi_radius),
            "roi_mask_source": "microfluidics_chip.stage2_correction.roi_utils.build_circular_roi_mask_torch",
            "edge_weight": float(edge_weight),
            "cosine_scope": "full",
        },
        "optimizer": {
            "lr": float(lr),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "early_stop_enabled": bool(early_stop),
            "early_stop_patience": int(early_stop_patience),
            "early_stop_min_delta": float(early_stop_min_delta),
            "early_stop_min_epochs": int(early_stop_min_epochs),
        },
        "audit": {
            "enabled": bool(audit_enabled),
            "audit_epochs": sorted(int(x) for x in audit_epoch_set),
            "audit_every": int(audit_every),
            "audit_modes": audit_modes_list,
            "audit_label_shuffle_mode": str(audit_label_shuffle_mode),
            "audit_label_pool_npz": (str(audit_label_pool_npz.resolve()) if audit_label_pool_npz is not None else None),
            "audit_label_pool_dir": (str(audit_label_pool_dir.resolve()) if audit_label_pool_dir is not None else None),
            "audit_label_pool_allow_same_chip": bool(audit_label_pool_allow_same_chip),
            "audit_label_pool_sample": str(audit_label_pool_sample),
            "audit_label_pool_topk": int(audit_label_pool_topk),
            "audit_label_pool_max_candidates": int(audit_label_pool_max_candidates),
            "audit_exact_match_eps": float(audit_exact_match_eps),
            "audit_ref_scales": audit_ref_scales_list,
            "audit_max_batches": int(audit_max_batches),
            "audit_device": str(audit_device),
            "audit_hard_fail": bool(audit_hard_fail),
            "audit_strict_modes": bool(audit_strict_modes),
            "audit_ref_pool_npz": (str(audit_ref_pool_npz.resolve()) if audit_ref_pool_npz is not None else None),
            "audit_ref_pool_dir": (str(audit_ref_pool_dir.resolve()) if audit_ref_pool_dir is not None else None),
            "audit_on_train_end": bool(audit_on_train_end),
            "audit_on_best": bool(audit_on_best),
            "audit_debug_repro": bool(audit_debug_repro),
            "audit_repro_delta_thr_db": float(audit_repro_delta_thr_db),
            "audit_ref_flag_warmup_epochs": int(audit_ref_flag_warmup_epochs),
            "audit_psnr_gate_db": float(audit_psnr_gate_db),
            "sentinel_k": int(sentinel_k),
            "sentinel_seed": int(sentinel_seed),
            "sentinel_ids_file": (str(sentinel_ids_file.resolve()) if sentinel_ids_file is not None else None),
            "audit_ref0_max_drop_db": float(audit_ref0_max_drop_db),
            "audit_label_shuffle_min_drop_db_farthest": float(audit_label_shuffle_min_drop_db_farthest),
            "audit_label_shuffle_min_drop_db_pool": float(audit_label_shuffle_min_drop_db_pool),
            "audit_pool_as_warn": bool(audit_pool_as_warn),
            "audit_label_shuffle_min_drop_db_legacy_input": (None if audit_label_shuffle_min_drop_db is None else float(audit_label_shuffle_min_drop_db)),
            "audit_signal_zero_min_drop_db": float(audit_signal_zero_min_drop_db),
            "model_family": str(model_family),
            "ccm_sm_scale": float(ccm_sm_scale),
            "ccm_sb_scale": float(ccm_sb_scale),
            "delta_small_scale": float(delta_small_scale),
            "g_guardrail_floor": float(g_guardrail_floor),
            "g_guardrail_drop_max": float(g_guardrail_drop_max),
            "g_guardrail_enabled": bool(g_guardrail_enabled),
            "model_output_mode": str(model_output_mode),
        },
    }
    _write_json(output_dir / "run_config.json", run_config)
    
    # ==================== 训练 ====================
    console.print("[bold]Starting training...[/bold]")

    def _on_epoch_end(payload: Dict[str, Any]) -> None:
        if audit_runner is None:
            return
        audit_runner.on_epoch_end(payload)

    def _on_train_end(payload: Dict[str, Any]) -> None:
        if audit_runner is None:
            return
        audit_runner.on_train_end(payload)
    
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        device=device_obj,
        epochs=epochs,
        lr=lr,
        save_dir=output_dir,
        visualize_every=visualize_every,
        on_epoch_end=_on_epoch_end if audit_runner is not None else None,
        on_train_end=_on_train_end if audit_runner is not None else None,
        early_stop=bool(early_stop),
        early_stop_patience=int(early_stop_patience),
        early_stop_min_delta=float(early_stop_min_delta),
        early_stop_min_epochs=int(early_stop_min_epochs),
        model_output_mode=str(model_output_mode),
    )
    
    # ==================== 汇总 ====================
    history_payload = dict(history.get("history", {}))
    history_payload["best_epoch"] = int(history.get("best_epoch", 0))
    history_payload["best_psnr_roi"] = float(history.get("best_psnr_roi", history.get("best_psnr", float("nan"))))
    history_payload["best_psnr_full_at_best"] = float(history.get("best_psnr_full_at_best", float("nan")))
    history_payload["final_epoch"] = int(history.get("final_epoch", 0))
    history_payload["stop_epoch"] = int(history.get("stop_epoch", history.get("final_epoch", 0)))
    history_payload["stop_reason"] = str(history.get("stop_reason", "unknown"))
    history_payload["early_stop_triggered"] = bool(history.get("early_stop_triggered", False))
    _write_json(output_dir / "metrics_history.json", history_payload)
    _write_history_csv(output_dir / "metrics_history.csv", history_payload)

    run_config["run_result"] = {
        "best_epoch": int(history.get("best_epoch", 0)),
        "best_psnr_roi": float(history.get("best_psnr_roi", history.get("best_psnr", float("nan")))),
        "best_psnr_full_at_best": float(history.get("best_psnr_full_at_best", float("nan"))),
        "final_epoch": int(history.get("final_epoch", 0)),
        "stop_epoch": int(history.get("stop_epoch", history.get("final_epoch", 0))),
        "stop_reason": str(history.get("stop_reason", "unknown")),
        "early_stop_triggered": bool(history.get("early_stop_triggered", False)),
    }
    _write_json(output_dir / "run_config.json", run_config)

    console.print("\n[bold green]Training Complete![/bold green]")
    best_roi = float(history.get('best_psnr_roi', history.get('best_psnr', float('nan'))))
    best_full = float(history.get('best_psnr_full_at_best', float('nan')))
    stop_epoch = int(history.get("stop_epoch", history.get("final_epoch", 0)))
    stop_reason = str(history.get("stop_reason", "unknown"))
    console.print(f"Best ROI-PSNR: {best_roi:.2f} dB (Epoch {history['best_epoch']})")
    if torch.isfinite(torch.tensor(best_full)):
        console.print(f"Full-PSNR at best ROI epoch: {best_full:.2f} dB")
    console.print(f"Stop: epoch={stop_epoch}, reason={stop_reason}")
    console.print(f"Model saved to: {output_dir / 'best_model.pth'}")
    console.print(f"Run config: {output_dir / 'run_config.json'}")
    console.print(f"History JSON: {output_dir / 'metrics_history.json'}")
    console.print(f"History CSV: {output_dir / 'metrics_history.csv'}")


if __name__ == "__main__":
    app()
