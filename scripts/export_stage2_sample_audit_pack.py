#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from microfluidics_chip.stage2_correction.models.dual_stream_unet import RefGuidedUNet
from microfluidics_chip.stage2_correction.models.ccm_affine_v1 import CCMAffineV1
from microfluidics_chip.stage2_correction.models.ccm_smallres_v1 import CCMSmallResV1
from microfluidics_chip.stage2_correction.models.ccm_smallres_v2 import CCMSmallResV2
from microfluidics_chip.stage2_correction.output_decode import decode_stage2_output


def _safe_float(v: Any, default: float = float("nan")) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _pick_weights(run_dir: Path) -> Path:
    for name in ("best_model.pth", "best.pth", "final_model.pth"):
        p = run_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No model weights found under {run_dir}")


def _parse_chip(s: str) -> str:
    m = re.search(r"chip(\d+)", s)
    if m:
        return f"chip{m.group(1)}"
    return "unknown"


def _build_roi_mask(h: int, w: int, radius: int) -> np.ndarray:
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= float(radius) ** 2


def _roi_mean(x_hw3: np.ndarray, mask_hw: np.ndarray, ch: int) -> float:
    return float(np.mean(x_hw3[..., ch][mask_hw]))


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
        raise ValueError(f"Expected (N,H,W,3), got {arr.shape}")
    return arr[:, :, :, ::-1].copy()


def _bgr9_to_rgb9_stack_batch(x: np.ndarray) -> np.ndarray:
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


def _load_npz_triplet(npz_path: Path) -> Dict[str, np.ndarray]:
    d = np.load(npz_path, allow_pickle=True)
    for k in ("target_in", "ref_in", "labels"):
        if k not in d.files:
            raise RuntimeError(f"{npz_path} missing key: {k}")
    # NPZ stores cv2-native BGR channels; export logic uses RGB semantics.
    target = _bgr3_to_rgb3_batch(_normalize_float01(d["target_in"]))
    ref = _bgr9_to_rgb9_stack_batch(_normalize_float01(d["ref_in"]))
    labels = _bgr3_to_rgb3_batch(_normalize_float01(d["labels"]))
    return {
        "target_in": target,
        "ref_in": ref,
        "labels": labels,
    }


def _nhwc_to_bchw(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.transpose(x, (0, 3, 1, 2)).astype(np.float32, copy=False))


def _bchw_to_nhwc(x: torch.Tensor) -> np.ndarray:
    return np.transpose(x.detach().cpu().numpy(), (0, 2, 3, 1))


def _load_run_cfg(run_dir: Path) -> Dict[str, Any]:
    cfg_path = run_dir / "run_config.json"
    if not cfg_path.exists():
        return {}
    return _read_json(cfg_path)


def _cfg_get(cfg: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = cfg
    for k in keys:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur


@dataclass
class Scheme:
    run_tag: str
    model_family: str
    model_output_mode: str
    weights: Optional[Path]
    ccm_sm_scale: float = 0.1
    ccm_sb_scale: float = 0.05
    delta_small_scale: float = 0.10
    g_guardrail_floor: float = 0.02
    g_guardrail_drop_max: float = 0.05
    g_guardrail_enabled: bool = True


def _build_model(s: Scheme) -> torch.nn.Module:
    fam = s.model_family
    if fam == "ref_unet":
        return RefGuidedUNet(signal_channels=3, ref_channels=9, out_channels=3)
    if fam == "ccm_affine_v1":
        return CCMAffineV1(signal_channels=3, ref_channels=9, out_channels=3, sm_scale=s.ccm_sm_scale, sb_scale=s.ccm_sb_scale)
    if fam == "ccm_smallres_v1":
        return CCMSmallResV1(
            signal_channels=3,
            ref_channels=9,
            out_channels=3,
            sm_scale=s.ccm_sm_scale,
            sb_scale=s.ccm_sb_scale,
            delta_small_scale=s.delta_small_scale,
        )
    if fam == "ccm_smallres_v2":
        return CCMSmallResV2(
            signal_channels=3,
            ref_channels=9,
            out_channels=3,
            sm_scale=s.ccm_sm_scale,
            sb_scale=s.ccm_sb_scale,
            delta_small_scale=s.delta_small_scale,
            g_guardrail_floor=s.g_guardrail_floor,
            g_guardrail_drop_max=s.g_guardrail_drop_max,
            g_guardrail_enabled=s.g_guardrail_enabled,
        )
    raise RuntimeError(f"Unsupported model_family: {fam}")


def _load_scheme_from_run(run_dir: Path) -> Scheme:
    cfg = _load_run_cfg(run_dir)
    loss = cfg.get("loss", {}) if isinstance(cfg, dict) else {}

    model_family = str(
        loss.get("model_family", cfg.get("model_family", "ref_unet"))
    ).strip().lower()
    model_output_mode = str(
        loss.get("model_output_mode", cfg.get("model_output_mode", "direct"))
    ).strip().lower()

    return Scheme(
        run_tag=run_dir.name,
        model_family=model_family,
        model_output_mode=model_output_mode,
        weights=_pick_weights(run_dir),
        ccm_sm_scale=float(loss.get("ccm_sm_scale", cfg.get("ccm_sm_scale", 0.1))),
        ccm_sb_scale=float(loss.get("ccm_sb_scale", cfg.get("ccm_sb_scale", 0.05))),
        delta_small_scale=float(loss.get("delta_small_scale", cfg.get("delta_small_scale", 0.10))),
        g_guardrail_floor=float(loss.get("g_guardrail_floor", cfg.get("g_guardrail_floor", 0.02))),
        g_guardrail_drop_max=float(loss.get("g_guardrail_drop_max", cfg.get("g_guardrail_drop_max", 0.05))),
        g_guardrail_enabled=bool(loss.get("g_guardrail_enabled", cfg.get("g_guardrail_enabled", True))),
    )


def _predict_for_indices(
    scheme: Scheme,
    signal_nhwc: np.ndarray,
    ref_nhwc: np.ndarray,
    indices: Sequence[int],
    device: torch.device,
) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.int64)
    sig = _nhwc_to_bchw(signal_nhwc[idx]).to(device)
    ref = _nhwc_to_bchw(ref_nhwc[idx]).to(device)

    if scheme.model_family == "no_correction":
        return signal_nhwc[idx].copy()

    model = _build_model(scheme).to(device)
    ckpt = torch.load(str(scheme.weights), map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    with torch.no_grad():
        out = model(sig, ref)
        if scheme.model_family in ("ccm_affine_v1", "ccm_smallres_v1", "ccm_smallres_v2"):
            if not (isinstance(out, tuple) and len(out) >= 1):
                raise RuntimeError(f"{scheme.model_family} must return (pred, aux)")
            pred = out[0]
        else:
            raw = out
            pred, _, _ = decode_stage2_output(
                raw_out=raw,
                signal_in=sig,
                mode=scheme.model_output_mode,
                check_sigmoid=(scheme.model_output_mode == "residual"),
                context=f"sample_pack:{scheme.run_tag}",
            )
        pred = torch.clamp(pred, 0.0, 1.0)
    return _bchw_to_nhwc(pred)


def _select_indices_by_risk(per_sample_csv: Path, n_low: int, n_mid: int, n_high: int) -> List[int]:
    rows = list(csv.DictReader(per_sample_csv.open("r", encoding="utf-8", newline="")))
    if not rows:
        return []
    vals: List[Tuple[int, float]] = []
    for r in rows:
        idx = int(float(r.get("global_index", r.get("index", 0))))
        d = _safe_float(r.get("psnr_roi_delta", float("nan")), float("nan"))
        if math.isfinite(d):
            vals.append((idx, d))
    if not vals:
        return []
    vals_sorted = sorted(vals, key=lambda z: z[1])  # low to high
    hi = [x[0] for x in vals_sorted[: max(0, n_high)]]
    lo = [x[0] for x in vals_sorted[-max(0, n_low) :]] if n_low > 0 else []

    arr = np.asarray([v for _, v in vals_sorted], dtype=np.float64)
    med = float(np.median(arr))
    mids = sorted(vals_sorted, key=lambda z: abs(z[1] - med))[: max(0, n_mid)]
    mid_idx = [x[0] for x in mids]

    out: List[int] = []
    for i in hi + mid_idx + lo:
        if i not in out:
            out.append(i)
    return out


def _plot_combined_sample(
    input_img: np.ndarray,
    gt_img: np.ndarray,
    pred_by_scheme: Dict[str, np.ndarray],
    out_png: Path,
    title: str,
) -> None:
    schemes = list(pred_by_scheme.keys())
    ncols = 2 + len(schemes)
    fig, axs = plt.subplots(2, ncols, figsize=(3.2 * ncols, 6.2), constrained_layout=True)

    err_before = np.abs(input_img - gt_img)

    axs[0, 0].imshow(np.clip(input_img, 0, 1))
    axs[0, 0].set_title("input")
    axs[0, 0].axis("off")

    axs[0, 1].imshow(np.clip(gt_img, 0, 1))
    axs[0, 1].set_title("gt")
    axs[0, 1].axis("off")

    axs[1, 0].imshow(np.clip(err_before, 0, 1))
    axs[1, 0].set_title("error_before")
    axs[1, 0].axis("off")

    axs[1, 1].axis("off")
    axs[1, 1].set_title("-")

    for j, k in enumerate(schemes, start=2):
        pred = pred_by_scheme[k]
        err_after = np.abs(pred - gt_img)
        axs[0, j].imshow(np.clip(pred, 0, 1))
        axs[0, j].set_title(f"pred:{k}")
        axs[0, j].axis("off")
        axs[1, j].imshow(np.clip(err_after, 0, 1))
        axs[1, j].set_title(f"err_after:{k}")
        axs[1, j].axis("off")

    fig.suptitle(title, fontsize=10)
    _ensure_dir(out_png.parent)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def _default_scheme_runs() -> Dict[str, Dict[str, str]]:
    return {
        "chip008": {
            "no_correction": "",
            "ccm_affine_v1": "runs/stage2_ccm_chip008_e40_reg1e3",
            "residual_A": "runs/stage2_donoharm_chip008_matrix_gpu_20260226_133251/mode_residual_ld_0p01",
            "residual_C": "runs/stage2_residual_roi_mean_chip008_lrg_0p02_ld_0p01",
            "ccm_smallres_v1_P1": "runs/stage2_ccm_smallres_chip008_P1_ld0p01_reg1e3",
            "ccm_smallres_v2_gd0p03": "runs/stage2_ccm_smallres_v2_chip008_gd0p03_ld0p01_reg1e3_gf0p02",
            "ccm_smallres_v2_gd0p05": "runs/stage2_ccm_smallres_v2_chip008_P1_ld0p01_reg1e3_gf0p02_gd0p05",
            "ccm_smallres_v2_gd0p07": "runs/stage2_ccm_smallres_v2_chip008_gd0p07_ld0p01_reg1e3_gf0p02",
        },
        "chip006": {
            "no_correction": "",
            "residual_A": "runs/stage2_finalgate_chip006_A_pixel_ld_0p01",
            "residual_B": "runs/stage2_finalgate_chip006_B_pixel_ld_0p02",
            "residual_C": "runs/stage2_finalgate_chip006_C_roi_mean_lrg_0p02_ld_0p01",
        },
    }


def _build_scheme_objects(mapping: Dict[str, str]) -> Dict[str, Scheme]:
    out: Dict[str, Scheme] = {}
    for tag, run_path in mapping.items():
        if tag == "no_correction":
            out[tag] = Scheme(run_tag=tag, model_family="no_correction", model_output_mode="direct", weights=None)
            continue
        rd = Path(run_path)
        if not rd.exists():
            continue
        try:
            out[tag] = _load_scheme_from_run(rd)
            out[tag].run_tag = tag
        except Exception:
            continue
    return out


def export_sample_pack(out_dir: Path, roi_radius: int = 20, device_str: str = "cpu") -> Dict[str, Any]:
    _ensure_dir(out_dir)
    examples_dir = out_dir / "examples"
    sample_npz_dir = out_dir / "sample_npz"
    _ensure_dir(examples_dir)
    _ensure_dir(sample_npz_dir)

    run_map = _default_scheme_runs()
    chip_npz = {
        "chip008": Path("runs/rebuild_stage2_loco_v1/folds/val_chip008/val_real.npz"),
        "chip006": Path("runs/rebuild_stage2_loco_v1/folds/val_chip006/val_real.npz"),
    }
    risk_ref_csv = {
        "chip008": Path("runs/stage2_ccm_smallres_v2_chip008_P1_ld0p01_reg1e3_gf0p02_gd0p05/eval_channel_fixed_r2g1/roi_metrics_per_sample.csv"),
        "chip006": Path("runs/stage2_finalgate_chip006_A_pixel_ld_0p01/eval/roi_metrics_per_sample.csv"),
    }

    n_plan = {
        "chip008": (2, 2, 2),  # low, mid, high
        "chip006": (1, 2, 1),
    }

    device = torch.device(device_str if torch.cuda.is_available() and device_str.startswith("cuda") else "cpu")

    manifest_rows: List[Dict[str, Any]] = []

    for chip_id in ["chip008", "chip006"]:
        npz_path = chip_npz[chip_id]
        if not npz_path.exists():
            continue

        ref_csv = risk_ref_csv[chip_id]
        n_low, n_mid, n_high = n_plan[chip_id]
        if ref_csv.exists():
            indices = _select_indices_by_risk(ref_csv, n_low=n_low, n_mid=n_mid, n_high=n_high)
        else:
            indices = list(range(max(0, n_low + n_mid + n_high)))

        data = _load_npz_triplet(npz_path)
        target = np.clip(data["target_in"], 0.0, 1.0)
        ref = np.clip(data["ref_in"], 0.0, 1.0)
        gt = np.clip(data["labels"], 0.0, 1.0)

        h, w = target.shape[1], target.shape[2]
        mask = _build_roi_mask(h, w, roi_radius)

        schemes = _build_scheme_objects(run_map.get(chip_id, {}))
        pred_by_scheme_all: Dict[str, np.ndarray] = {}
        for sk, sch in schemes.items():
            pred_by_scheme_all[sk] = _predict_for_indices(sch, target, ref, indices, device=device)

        for local_i, sample_idx in enumerate(indices):
            if sample_idx < 0 or sample_idx >= target.shape[0]:
                continue
            input_img = target[sample_idx]
            gt_img = gt[sample_idx]

            pred_by_scheme = {sk: pred_by_scheme_all[sk][local_i] for sk in pred_by_scheme_all.keys()}

            r_mean = _roi_mean(gt_img, mask, 0)
            g_mean = _roi_mean(gt_img, mask, 1)
            rg = r_mean / (g_mean + 1e-8)

            tier = "mid"
            if local_i < n_high:
                tier = "high_risk"
            elif local_i >= len(indices) - n_low:
                tier = "low_risk"

            title = f"{chip_id} idx={sample_idx} tier={tier} RG_gt={rg:.3f}"
            out_png = examples_dir / f"{chip_id}_idx{sample_idx:04d}.png"
            _plot_combined_sample(input_img, gt_img, pred_by_scheme, out_png, title)

            npz_out = sample_npz_dir / f"sample_{chip_id}_{sample_idx:04d}.npz"
            save_dict: Dict[str, Any] = {
                "input": input_img.astype(np.float32),
                "gt": gt_img.astype(np.float32),
                "mask": mask.astype(np.uint8),
            }
            for sk, pred in pred_by_scheme.items():
                key = f"pred_{re.sub(r'[^a-zA-Z0-9_]', '_', sk)}"
                save_dict[key] = pred.astype(np.float32)
            np.savez_compressed(npz_out, **save_dict)

            manifest_rows.append(
                {
                    "chip_id": chip_id,
                    "sample_index": int(sample_idx),
                    "tier": tier,
                    "source_npz": str(npz_path.resolve()),
                    "example_png": str(out_png.resolve()),
                    "sample_npz": str(npz_out.resolve()),
                    "n_schemes": int(len(pred_by_scheme)),
                    "schemes": ";".join(list(pred_by_scheme.keys())),
                    "R_mean_gt": r_mean,
                    "G_mean_gt": g_mean,
                    "RG_gt": rg,
                }
            )

    _ensure_dir(out_dir)
    with (out_dir / "sample_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        if manifest_rows:
            fields = list(manifest_rows[0].keys())
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(manifest_rows)
        else:
            f.write("")

    return {
        "out_dir": str(out_dir.resolve()),
        "n_samples": len(manifest_rows),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export sample audit pack (input/pred/gt/error panels)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--roi-radius", type=int, default=20)
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    meta = export_sample_pack(out_dir=args.out_dir, roi_radius=int(args.roi_radius), device_str=str(args.device))
    print(f"[OK] sample audit pack: {meta['out_dir']} (n={meta['n_samples']})")


if __name__ == "__main__":
    main()
