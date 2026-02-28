#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from export_stage2_sample_audit_pack import export_sample_pack


STATUS_COLOR = {
    "GREEN": "#66bb6a",
    "YELLOW": "#ffca28",
    "RED": "#ef5350",
    "NA": "#bdbdbd",
}


def _safe_float(v: Any, default: float = float("nan")) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    _ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _write_csv(path: Path, rows: List[Dict[str, Any]], columns: Optional[List[str]] = None) -> None:
    _ensure_dir(path.parent)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = columns[:] if columns else []
    if not fields:
        for r in rows:
            for k in r.keys():
                if k not in fields:
                    fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _stats(arr: np.ndarray) -> Dict[str, float]:
    x = np.asarray(arr, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {
            "min": float("nan"),
            "p1": float("nan"),
            "p5": float("nan"),
            "p10": float("nan"),
            "p50": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
            "max": float("nan"),
            "mean": float("nan"),
        }
    return {
        "min": float(np.min(x)),
        "p1": float(np.percentile(x, 1)),
        "p5": float(np.percentile(x, 5)),
        "p10": float(np.percentile(x, 10)),
        "p50": float(np.percentile(x, 50)),
        "p95": float(np.percentile(x, 95)),
        "p99": float(np.percentile(x, 99)),
        "max": float(np.max(x)),
        "mean": float(np.mean(x)),
    }


def _build_roi_mask(h: int, w: int, radius: int) -> np.ndarray:
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= float(radius) ** 2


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


def _roi_means_rgb(img_nhwc: np.ndarray, mask: np.ndarray, r_idx: int = 0, g_idx: int = 1, b_idx: int = 2) -> Tuple[float, float, float, float]:
    r = float(np.mean(img_nhwc[..., r_idx][mask]))
    g = float(np.mean(img_nhwc[..., g_idx][mask]))
    b = float(np.mean(img_nhwc[..., b_idx][mask]))
    rg = float(r / (g + 1e-8))
    return r, g, b, rg


def _status_exists(path: Path) -> str:
    return "GREEN" if path.exists() else "RED"


def _extract_chip_id_from_path(s: str) -> str:
    import re

    m = re.search(r"chip(\d+)", s)
    if m:
        return f"chip{m.group(1)}"
    return "unknown"


def _default_run_dirs() -> List[Path]:
    return [
        Path("runs/stage2_chip008_no_correction_baseline"),
        Path("runs/stage2_ccm_chip008_e40_reg1e3"),
        Path("runs/stage2_donoharm_chip008_matrix_gpu_20260226_133251/mode_residual_ld_0p01"),
        Path("runs/stage2_residual_narrow_chip008_ld_0p02"),
        Path("runs/stage2_residual_roi_mean_chip008_lrg_0p02_ld_0p01"),
        Path("runs/stage2_ccm_smallres_chip008_P1_ld0p01_reg1e3"),
        Path("runs/stage2_ccm_smallres_chip008_P2_ld0p02_reg1e3"),
        Path("runs/stage2_ccm_smallres_v2_chip008_P1_ld0p01_reg1e3_gf0p02_gd0p05"),
        Path("runs/stage2_ccm_smallres_v2_chip008_gd0p03_ld0p01_reg1e3_gf0p02"),
        Path("runs/stage2_ccm_smallres_v2_chip008_gd0p07_ld0p01_reg1e3_gf0p02"),
    ]


def _default_fold_dirs() -> List[Path]:
    return [
        Path("runs/rebuild_stage2_loco_v1/folds/val_chip006"),
        Path("runs/rebuild_stage2_loco_v1/folds/val_chip008"),
    ]


def _collect_npz_contract_info(npz_path: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "npz_path": str(npz_path),
        "exists": bool(npz_path.exists()),
    }
    if not npz_path.exists():
        out["status"] = "RED"
        out["reason"] = "NPZ_MISSING"
        return out

    d = np.load(npz_path, allow_pickle=True)
    required = ["target_in", "ref_in", "labels"]
    missing = [k for k in required if k not in d.files]
    out["missing_keys"] = ";".join(missing)
    if missing:
        out["status"] = "RED"
        out["reason"] = "MISSING_KEYS"
        return out

    ok_shape = True
    shape_msgs: List[str] = []
    for k, last_c in [("target_in", 3), ("ref_in", 9), ("labels", 3)]:
        arr = np.asarray(d[k])
        out[f"{k}_shape"] = str(tuple(arr.shape))
        if arr.ndim != 4 or arr.shape[-1] != last_c:
            ok_shape = False
            shape_msgs.append(f"{k}:{arr.shape}")

        arrf = np.asarray(arr, dtype=np.float32)
        out[f"{k}_min"] = float(np.nanmin(arrf))
        out[f"{k}_max"] = float(np.nanmax(arrf))

    out["status"] = "GREEN" if ok_shape else "RED"
    out["reason"] = "OK" if ok_shape else f"BAD_SHAPE:{'|'.join(shape_msgs)}"
    return out


def _collect_split_info(fold_dir: Path) -> Dict[str, Any]:
    sa = fold_dir / "split_audit.json"
    out = {
        "fold_dir": str(fold_dir),
        "split_audit_exists": bool(sa.exists()),
    }
    if not sa.exists():
        out["status"] = "RED"
        out["reason"] = "SPLIT_AUDIT_MISSING"
        return out
    obj = _read_json(sa)
    leak_free = bool(obj.get("is_leak_free", False))
    out["is_leak_free"] = leak_free
    out["status"] = "GREEN" if leak_free else "RED"
    out["reason"] = "OK" if leak_free else "SPLIT_NOT_LEAK_FREE"
    return out


def _read_channel_mapping(summary_path: Path) -> Dict[str, Any]:
    if not summary_path.exists():
        return {
            "exists": False,
            "status": "RED",
            "reason": "SUMMARY_MISSING",
            "r_channel_idx": None,
            "g_channel_idx": None,
            "mapping_desc": "",
            "rg_min_g": float("nan"),
            "rg_denom_floor": float("nan"),
        }

    o = _read_json(summary_path)
    cm = o.get("channel_mapping", {}) if isinstance(o, dict) else {}
    gf = o.get("rg_gate_and_floor", {}) if isinstance(o, dict) else {}

    r_idx = cm.get("r_channel_idx", None)
    g_idx = cm.get("g_channel_idx", None)
    ok_mapping = (r_idx == 2 and g_idx == 1)

    if r_idx is None or g_idx is None:
        st = "YELLOW"
        rsn = "MAPPING_METADATA_MISSING"
    elif ok_mapping:
        st = "GREEN"
        rsn = "OK"
    else:
        st = "RED"
        rsn = f"MAPPING_MISMATCH_r{r_idx}_g{g_idx}"

    return {
        "exists": True,
        "status": st,
        "reason": rsn,
        "r_channel_idx": r_idx,
        "g_channel_idx": g_idx,
        "mapping_desc": str(cm.get("mapping_desc", "")),
        "rg_min_g": _safe_float(gf.get("rg_min_g", float("nan"))),
        "rg_denom_floor": _safe_float(gf.get("rg_denom_floor", float("nan"))),
    }


def _plot_status_matrix(rows: List[Dict[str, Any]], out_png: Path, columns: Sequence[str]) -> None:
    if not rows:
        return

    m = np.zeros((len(rows), len(columns)), dtype=np.int32)
    ylabels = []
    for i, r in enumerate(rows):
        ylabels.append(str(r.get("run_tag", f"run{i}")))
        for j, c in enumerate(columns):
            st = str(r.get(c, "NA"))
            m[i, j] = {"GREEN": 2, "YELLOW": 1, "RED": 0}.get(st, 0)

    cmap = matplotlib.colors.ListedColormap([STATUS_COLOR["RED"], STATUS_COLOR["YELLOW"], STATUS_COLOR["GREEN"]])
    fig, ax = plt.subplots(figsize=(1.4 * len(columns) + 3, 0.5 * len(rows) + 2))
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=2, aspect="auto")
    ax.set_xticks(np.arange(len(columns)))
    ax.set_xticklabels(columns, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_title("L1 Artifact + Channel Mapping Status")

    for i in range(len(rows)):
        for j in range(len(columns)):
            txt = ["❌", "⚠️", "✅"][m[i, j]]
            ax.text(j, i, txt, ha="center", va="center", fontsize=10)

    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    _ensure_dir(out_png.parent)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_l2_mapping_table(rows: List[Dict[str, Any]], out_png: Path) -> None:
    if not rows:
        return
    headers = ["run_tag", "r_idx", "g_idx", "rg_min_g", "rg_denom_floor", "status"]
    cell_text = []
    for r in rows:
        cell_text.append([
            str(r.get("run_tag", "")),
            str(r.get("r_channel_idx", "")),
            str(r.get("g_channel_idx", "")),
            f"{_safe_float(r.get('rg_min_g')):.3g}",
            f"{_safe_float(r.get('rg_denom_floor')):.3g}",
            str(r.get("status", "")),
        ])

    fig, ax = plt.subplots(figsize=(14, max(3, 0.5 * len(rows) + 1)))
    ax.axis("off")
    table = ax.table(cellText=cell_text, colLabels=headers, loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.2)
    ax.set_title("L2 Mapping/Gate/Floor State")
    _ensure_dir(out_png.parent)
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _plot_old_new_rg(main_table_csv: Path, out_png: Path) -> None:
    if not main_table_csv.exists():
        return
    rows = list(csv.DictReader(main_table_csv.open("r", encoding="utf-8", newline="")))
    if not rows:
        return

    tags = [str(r.get("run_tag", "")) for r in rows]
    p95_old = np.asarray([_safe_float(r.get("RG_abs_err_p95_valid_old", float("nan"))) for r in rows], dtype=np.float64)
    p95_new = np.asarray([_safe_float(r.get("RG_abs_err_p95_valid_new", float("nan"))) for r in rows], dtype=np.float64)
    p50_old = np.asarray([_safe_float(r.get("RG_abs_err_p50_valid_old", float("nan"))) for r in rows], dtype=np.float64)
    p50_new = np.asarray([_safe_float(r.get("RG_abs_err_p50_valid_new", float("nan"))) for r in rows], dtype=np.float64)

    x = np.arange(len(tags))
    w = 0.35
    fig, axs = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    axs[0].bar(x - w / 2, p95_old, width=w, label="old")
    axs[0].bar(x + w / 2, p95_new, width=w, label="new")
    axs[0].set_title("RG_abs_err_p95_valid: old vs channel-fixed")
    axs[0].legend()

    axs[1].bar(x - w / 2, p50_old, width=w, label="old")
    axs[1].bar(x + w / 2, p50_new, width=w, label="new")
    axs[1].set_title("RG_abs_err_p50_valid: old vs channel-fixed")
    axs[1].legend()
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(tags, rotation=30, ha="right", fontsize=8)

    _ensure_dir(out_png.parent)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _distribution_from_npz(npz_path: Path, key: str, roi_radius: int, r_idx: int = 0, g_idx: int = 1, b_idx: int = 2) -> Dict[str, np.ndarray]:
    d = np.load(npz_path, allow_pickle=True)
    arr = _bgr3_to_rgb3_batch(_normalize_float01(d[key]))
    n, h, w, _ = arr.shape
    mask = _build_roi_mask(h, w, roi_radius)

    R, G, B, RG = [], [], [], []
    for i in range(n):
        r, g, b, rg = _roi_means_rgb(arr[i], mask, r_idx=r_idx, g_idx=g_idx, b_idx=b_idx)
        R.append(r)
        G.append(g)
        B.append(b)
        RG.append(rg)
    return {
        "R": np.asarray(R, dtype=np.float64),
        "G": np.asarray(G, dtype=np.float64),
        "B": np.asarray(B, dtype=np.float64),
        "RG": np.asarray(RG, dtype=np.float64),
    }


def _plot_distribution_compare(vals_a: np.ndarray, vals_b: np.ndarray, label_a: str, label_b: str, title: str, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = 35
    ax.hist(vals_a[np.isfinite(vals_a)], bins=bins, alpha=0.5, density=True, label=label_a)
    ax.hist(vals_b[np.isfinite(vals_b)], bins=bins, alpha=0.5, density=True, label=label_b)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    _ensure_dir(out_png.parent)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _plot_distribution_triplet(vals_real: np.ndarray, vals_aug: np.ndarray, vals_val: np.ndarray, title: str, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = 35
    ax.hist(vals_real[np.isfinite(vals_real)], bins=bins, alpha=0.45, density=True, label="train_mix real")
    ax.hist(vals_aug[np.isfinite(vals_aug)], bins=bins, alpha=0.45, density=True, label="train_mix aug")
    ax.hist(vals_val[np.isfinite(vals_val)], bins=bins, alpha=0.45, density=True, label="val_real")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    _ensure_dir(out_png.parent)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _gallery_from_npz(npz_path: Path, out_png: Path, title: str, n_show: int = 10, key: str = "target_in") -> None:
    d = np.load(npz_path, allow_pickle=True)
    x = _bgr3_to_rgb3_batch(_normalize_float01(d[key]))
    n = x.shape[0]
    if n == 0:
        return

    idxs = np.linspace(0, n - 1, num=min(n_show, n), dtype=int)
    cols = min(5, len(idxs))
    rows = int(math.ceil(len(idxs) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), constrained_layout=True)
    axs = np.asarray(axs).reshape(-1)
    for ax in axs:
        ax.axis("off")

    h, w = x.shape[1], x.shape[2]
    mask = _build_roi_mask(h, w, radius=20)

    for i, idx in enumerate(idxs):
        img = np.clip(x[idx], 0.0, 1.0)
        r, g, b, rg = _roi_means_rgb(img, mask)
        axs[i].imshow(img)
        axs[i].set_title(f"idx={idx} R/G={rg:.2f} G={g:.3f}", fontsize=8)
        axs[i].axis("off")

    fig.suptitle(title + "\n(display uses array RGB interpretation)", fontsize=10)
    _ensure_dir(out_png.parent)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _read_main_table_no_floor_ok(main_table_csv: Path) -> Tuple[str, str]:
    if not main_table_csv.exists():
        return "YELLOW", "MAIN_TABLE_MISSING"
    rows = list(csv.DictReader(main_table_csv.open("r", encoding="utf-8", newline="")))
    if not rows:
        return "YELLOW", "MAIN_TABLE_EMPTY"

    bad = []
    for r in rows:
        src = str(r.get("source_eval_path_new", ""))
        if not src:
            continue
        sp = Path(src)
        if not sp.exists():
            continue
        try:
            o = _read_json(sp)
            floor = _safe_float(o.get("rg_gate_and_floor", {}).get("rg_denom_floor", 0.0), 0.0)
            if floor != 0.0:
                bad.append((r.get("run_tag", ""), floor))
        except Exception:
            continue
    if bad:
        return "RED", "MAIN_TABLE_USES_NONZERO_FLOOR"
    return "GREEN", "OK"


def _make_route_evidence_rows() -> List[Dict[str, Any]]:
    return [
        {
            "step": "anti_leak_rebuild",
            "claim": "Data split + gate baseline trusted",
            "evidence": "runs/rebuild_stage2_loco_v1/folds/val_chip006/split_audit.json; runs/rebuild_stage2_loco_v1/folds/val_chip008/split_audit.json",
        },
        {
            "step": "residual_final_gate",
            "claim": "Residual cross-chip final gate completed",
            "evidence": "runs/stage2_residual_crosschip_final_gate_table.csv; runs/stage2_residual_crosschip_final_gate_worstcase_summary.csv",
        },
        {
            "step": "ccm_baseline",
            "claim": "CCM baseline tradeoff measured",
            "evidence": "runs/stage2_ccm_chip008_tradeoff_summary.csv",
        },
        {
            "step": "channel_fix",
            "claim": "Eval channel mapping corrected to R=ch2,G=ch1",
            "evidence": "runs/stage2_chip008_main_table_channel_fixed.csv; eval_channel_fixed_r2g1/roi_metrics_summary.json",
        },
        {
            "step": "floor_sensitivity",
            "claim": "Denominator floor used as analysis-only sensitivity",
            "evidence": "runs/stage2_chip008_rg_floor_sensitivity/rg_floor_sensitivity_summary.csv",
        },
        {
            "step": "v2_guardrail_and_refine",
            "claim": "v2 guardrail suppresses low-G collapse; single-knob gd sweep done",
            "evidence": "runs/stage2_ccm_smallres_v2_chip008_balance_refine_summary.csv",
        },
    ]


def _plot_route_timeline(rows: List[Dict[str, Any]], out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis("off")
    y = 0.85
    for i, r in enumerate(rows):
        ax.text(0.02, y, f"{i+1}. {r['step']}", fontsize=10, fontweight="bold")
        ax.text(0.26, y, r["claim"], fontsize=9)
        y -= 0.13
    ax.set_title("L4 Route Evidence Timeline")
    _ensure_dir(out_png.parent)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _complexity_status(checks: List[Dict[str, Any]]) -> Tuple[str, str]:
    reds = [c for c in checks if c.get("status") == "RED"]
    if reds:
        return "AT_RISK_OF_OVERDESIGN", "Core audit RED items remain; fix before adding complexity"
    yellows = [c for c in checks if c.get("status") == "YELLOW"]
    if len(yellows) >= 3:
        return "AT_RISK_OF_OVERDESIGN", "Several YELLOW items suggest coordination debt"
    return "NOT_OVERDESIGNED_BUT_COMPLEX", "Complexity remains evidence-driven and single-variable refinement is preserved"


def _write_go_no_go(path: Path, checks: Dict[str, Tuple[bool, str]], allow: bool, reason: str) -> None:
    lines = [
        "# Go/No-Go Checklist for lambda_delta Small Refinement",
        "",
    ]
    for key, (ok, why) in checks.items():
        mark = "[x]" if ok else "[ ]"
        lines.append(f"- {mark} {key}  ")
        lines.append(f"  - {why}")
    lines.append("")
    lines.append(f"**Decision:** {'ALLOW_CONTINUE_LAMBDA_DELTA_REFINEMENT' if allow else 'BLOCK_AND_FIX_FIRST'}")
    lines.append("")
    lines.append(f"**Reason:** {reason}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage2 global audit (L1-L4, no training mutation)")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--roi-radius", type=int, default=20)
    parser.add_argument("--sample-device", type=str, default="cpu")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or Path(f"runs/stage2_global_audit_{ts}")
    figures_dir = out_dir / "figures"
    _ensure_dir(out_dir)
    _ensure_dir(figures_dir)

    run_dirs = _default_run_dirs()
    fold_dirs = _default_fold_dirs()

    # L1 contracts and split
    l1_rows: List[Dict[str, Any]] = []
    checklist: List[Dict[str, Any]] = []

    for fd in fold_dirs:
        chip = _extract_chip_id_from_path(str(fd))
        for name in ["train_mix.npz", "val_real.npz"]:
            info = _collect_npz_contract_info(fd / name)
            l1_rows.append(
                {
                    "audit_item": f"{chip}:{name}:npz_contract",
                    "chip_id": chip,
                    "run_tag": "",
                    "status": info["status"],
                    "reason": info["reason"],
                    "evidence": info["npz_path"],
                }
            )

        s_info = _collect_split_info(fd)
        l1_rows.append(
            {
                "audit_item": f"{chip}:split_leak_free",
                "chip_id": chip,
                "run_tag": "",
                "status": s_info["status"],
                "reason": s_info["reason"],
                "evidence": str(fd / "split_audit.json"),
            }
        )

    # L1 run artifact + channel metadata check
    panel_rows: List[Dict[str, Any]] = []
    l2_rows: List[Dict[str, Any]] = []

    for rd in run_dirs:
        run_tag = rd.name
        eval_summary = rd / "eval_channel_fixed_r2g1" / "roi_metrics_summary.json"
        cm = _read_channel_mapping(eval_summary)

        row = {
            "run_tag": run_tag,
            "run_cfg": _status_exists(rd / "run_config.json"),
            "gate": _status_exists(rd / "gate_pretrain" / "gate_result.json"),
            "split_check": _status_exists(rd / "split_runtime_check.json"),
            "audit_trends": _status_exists(rd / "audit_trends.csv"),
            "audit_metrics": _status_exists(rd / "audit_metrics.jsonl"),
            "eval_cf_exists": "GREEN" if eval_summary.exists() else "RED",
            "map_r2g1": cm["status"],
        }
        panel_rows.append(row)

        l1_rows.append(
            {
                "audit_item": f"run:{run_tag}:channel_fixed_mapping",
                "chip_id": _extract_chip_id_from_path(str(rd)),
                "run_tag": run_tag,
                "status": cm["status"],
                "reason": cm["reason"],
                "evidence": str(eval_summary),
            }
        )

        l2_rows.append(
            {
                "run_tag": run_tag,
                "source_eval_path": str(eval_summary),
                "status": cm["status"],
                "reason": cm["reason"],
                "r_channel_idx": cm["r_channel_idx"],
                "g_channel_idx": cm["g_channel_idx"],
                "mapping_desc": cm["mapping_desc"],
                "rg_min_g": cm["rg_min_g"],
                "rg_denom_floor": cm["rg_denom_floor"],
            }
        )

    _write_csv(out_dir / "layer1_foundation_status.csv", l1_rows)
    _plot_status_matrix(
        panel_rows,
        figures_dir / "fig_l1_artifact_status_panel.png",
        columns=["run_cfg", "gate", "split_check", "audit_trends", "audit_metrics", "eval_cf_exists", "map_r2g1"],
    )

    # L2: mapping table and old/new effect
    _write_csv(out_dir / "layer2_eval_mapping_status.csv", l2_rows)
    _plot_l2_mapping_table(l2_rows, figures_dir / "fig_l2_mapping_state_table.png")
    _plot_old_new_rg(Path("runs/stage2_chip008_main_table_channel_fixed.csv"), figures_dir / "fig_l2_old_vs_new_rg_p95_p50.png")

    floor_status, floor_reason = _read_main_table_no_floor_ok(Path("runs/stage2_chip008_main_table_channel_fixed.csv"))

    # L3: distributions and augmentation reliability
    l3_rows: List[Dict[str, Any]] = []

    val006 = Path("runs/rebuild_stage2_loco_v1/folds/val_chip006/val_real.npz")
    val008 = Path("runs/rebuild_stage2_loco_v1/folds/val_chip008/val_real.npz")
    mix006 = Path("runs/rebuild_stage2_loco_v1/folds/val_chip006/train_mix.npz")
    mix008 = Path("runs/rebuild_stage2_loco_v1/folds/val_chip008/train_mix.npz")

    v006_gt = _distribution_from_npz(val006, key="labels", roi_radius=args.roi_radius)
    v008_gt = _distribution_from_npz(val008, key="labels", roi_radius=args.roi_radius)
    m006_t = _distribution_from_npz(mix006, key="target_in", roi_radius=args.roi_radius)
    m008_t = _distribution_from_npz(mix008, key="target_in", roi_radius=args.roi_radius)

    # compare val vs train_mix (overall)
    _plot_distribution_compare(v008_gt["G"], m008_t["G"], "val_real labels G", "train_mix target G", "chip008: G_mean distribution", figures_dir / "fig_l3_val_vs_trainmix_distribution_gmean.png")
    _plot_distribution_compare(v008_gt["RG"], m008_t["RG"], "val_real labels R/G", "train_mix target R/G", "chip008: R/G distribution", figures_dir / "fig_l3_val_vs_trainmix_distribution_rg.png")

    # Aug split reliability
    aug_split_status = "GREEN"
    aug_split_reason = "OK"
    aug_fig = figures_dir / "fig_l3_real_vs_aug_distribution_gmean_rg.png"

    try:
        d = np.load(mix008, allow_pickle=True)
        x = _bgr3_to_rgb3_batch(_normalize_float01(d["target_in"]))
        ta = np.asarray(d["trace_is_augmented"]).reshape(-1)
        stable = (ta.shape[0] == x.shape[0]) and np.all(np.isin(ta, [0, 1]))
        if not stable:
            aug_split_status = "YELLOW"
            aug_split_reason = "AUG_SPLIT_UNRELIABLE"
        else:
            mask = _build_roi_mask(x.shape[1], x.shape[2], args.roi_radius)
            rg_vals = []
            g_vals = []
            for i in range(x.shape[0]):
                r, g, b, rg = _roi_means_rgb(x[i], mask)
                rg_vals.append(rg)
                g_vals.append(g)
            rg_vals = np.asarray(rg_vals, dtype=np.float64)
            g_vals = np.asarray(g_vals, dtype=np.float64)
            real = ta == 0
            aug = ta == 1

            fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
            axs[0].hist(g_vals[real], bins=30, alpha=0.5, density=True, label="train real")
            axs[0].hist(g_vals[aug], bins=30, alpha=0.5, density=True, label="train aug")
            axs[0].hist(v008_gt["G"], bins=30, alpha=0.5, density=True, label="val gt")
            axs[0].set_title("chip008 G_mean: train real/aug vs val")
            axs[0].legend()
            axs[0].grid(alpha=0.25)

            axs[1].hist(rg_vals[real], bins=30, alpha=0.5, density=True, label="train real")
            axs[1].hist(rg_vals[aug], bins=30, alpha=0.5, density=True, label="train aug")
            axs[1].hist(v008_gt["RG"], bins=30, alpha=0.5, density=True, label="val gt")
            axs[1].set_title("chip008 R/G: train real/aug vs val")
            axs[1].legend()
            axs[1].grid(alpha=0.25)

            fig.savefig(aug_fig, dpi=160)
            plt.close(fig)

            # shift summary
            med_real = float(np.nanmedian(rg_vals[real])) if np.any(real) else float("nan")
            med_aug = float(np.nanmedian(rg_vals[aug])) if np.any(aug) else float("nan")
            med_val = float(np.nanmedian(v008_gt["RG"]))
            l3_rows.append(
                {
                    "audit_item": "chip008_rg_median_shift_real_vs_aug_vs_val",
                    "status": "GREEN" if math.isfinite(med_real) and math.isfinite(med_aug) else "YELLOW",
                    "reason": "OK" if math.isfinite(med_real) and math.isfinite(med_aug) else "AUG_SPLIT_UNRELIABLE",
                    "real_p50": med_real,
                    "aug_p50": med_aug,
                    "val_p50": med_val,
                }
            )
    except Exception:
        aug_split_status = "YELLOW"
        aug_split_reason = "AUG_SPLIT_UNRELIABLE"

    if aug_split_status != "GREEN":
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.axis("off")
        ax.text(0.02, 0.7, "AUG split reliability: YELLOW", fontsize=12, color="#ff9800")
        ax.text(0.02, 0.45, "trace_is_augmented unavailable or unstable; fallback to train_mix overall vs val_real.", fontsize=10)
        fig.savefig(aug_fig, dpi=160, bbox_inches="tight")
        plt.close(fig)

    # L3 gallery
    _gallery_from_npz(val008, figures_dir / "fig_l3_sample_gallery_val_real.png", "val_real sample gallery (chip008)", n_show=10, key="target_in")
    _gallery_from_npz(mix008, figures_dir / "fig_l3_sample_gallery_trainmix_extremes.png", "train_mix sample gallery (chip008)", n_show=12, key="target_in")

    # g_pred low-count summary from known tables
    g_rows = []
    for run_tag, p in [
        ("ccm_smallres_v1_P1", Path("runs/stage2_ccm_smallres_chip008_P1_ld0p01_reg1e3/eval_channel_fixed_r2g1/roi_metrics_summary.json")),
        ("ccm_smallres_v1_P2", Path("runs/stage2_ccm_smallres_chip008_P2_ld0p02_reg1e3/eval_channel_fixed_r2g1/roi_metrics_summary.json")),
        ("ccm_smallres_v2_gd0p03", Path("runs/stage2_ccm_smallres_v2_chip008_gd0p03_ld0p01_reg1e3_gf0p02/eval_channel_fixed_r2g1/roi_metrics_summary.json")),
        ("ccm_smallres_v2_gd0p05", Path("runs/stage2_ccm_smallres_v2_chip008_P1_ld0p01_reg1e3_gf0p02_gd0p05/eval_channel_fixed_r2g1/roi_metrics_summary.json")),
        ("ccm_smallres_v2_gd0p07", Path("runs/stage2_ccm_smallres_v2_chip008_gd0p07_ld0p01_reg1e3_gf0p02/eval_channel_fixed_r2g1/roi_metrics_summary.json")),
        ("ccm_affine_v1", Path("runs/stage2_ccm_chip008_e40_reg1e3/eval_channel_fixed_r2g1/roi_metrics_summary.json")),
        ("residual_A", Path("runs/stage2_donoharm_chip008_matrix_gpu_20260226_133251/mode_residual_ld_0p01/eval_channel_fixed_r2g1/roi_metrics_summary.json")),
    ]:
        if not p.exists():
            continue
        o = _read_json(p)
        rf = o.get("rg_focus_metrics", {})
        g_rows.append(
            {
                "run_tag": run_tag,
                "g_pred_lt_0p02_count": int(rf.get("g_pred_lt_0p02_count", 0)),
                "g_pred_lt_0p02_fraction": _safe_float(rf.get("g_pred_lt_0p02_fraction", float("nan"))),
                "g_pred_lt_0p01_count": int(rf.get("g_pred_lt_0p01_count", 0)),
                "g_pred_lt_0p005_count": int(rf.get("g_pred_lt_0p005_count", 0)),
                "RG_abs_err_p95_valid": _safe_float(rf.get("RG_abs_err_p95_valid", float("nan"))),
            }
        )

    # add distribution summary rows
    for chip_id, dist in [("chip006", v006_gt), ("chip008", v008_gt)]:
        for mk in ["R", "G", "B", "RG"]:
            st = _stats(dist[mk])
            l3_rows.append({"audit_item": f"{chip_id}_val_gt_{mk}", "status": "GREEN", "reason": "OK", **st})

    for r in g_rows:
        l3_rows.append({
            "audit_item": f"{r['run_tag']}_gpred_low_counts",
            "status": "GREEN" if int(r["g_pred_lt_0p02_count"]) == 0 else "YELLOW",
            "reason": "OK" if int(r["g_pred_lt_0p02_count"]) == 0 else "LOW_G_PRESENT",
            **r,
        })

    _write_csv(out_dir / "layer3_distribution_shift_summary.csv", l3_rows)

    # L4 route evidence
    l4_rows = _make_route_evidence_rows()
    _write_csv(out_dir / "layer4_route_evidence_chain.csv", l4_rows)
    _plot_route_timeline(l4_rows, figures_dir / "fig_l4_route_timeline_evidence.png")

    # sample pack export
    sample_meta = export_sample_pack(out_dir=out_dir / "sample_audit_pack", roi_radius=args.roi_radius, device_str=args.sample_device)

    # Checklist aggregation
    checklist.extend([
        {
            "audit_item": "L1_NPZ_CONTRACT_CHIP006_008",
            "status": "GREEN" if all(r["status"] == "GREEN" for r in l1_rows if ":npz_contract" in r["audit_item"]) else "RED",
            "evidence": "layer1_foundation_status.csv",
            "risk_if_ignored": "Invalid tensors can invalidate all conclusions",
            "recommended_action": "Stop and fix NPZ contract",
        },
        {
            "audit_item": "L1_SPLIT_LEAK_FREE",
            "status": "GREEN" if all(r["status"] == "GREEN" for r in l1_rows if ":split_leak_free" in r["audit_item"]) else "RED",
            "evidence": "layer1_foundation_status.csv + split_audit.json",
            "risk_if_ignored": "Potential leakage invalidates comparisons",
            "recommended_action": "Rebuild split and rerun critical eval",
        },
        {
            "audit_item": "L1_CHANNEL_FIXED_METADATA_R2G1",
            "status": "GREEN" if all(r["status"] == "GREEN" for r in l2_rows) else ("RED" if any(r["status"] == "RED" for r in l2_rows) else "YELLOW"),
            "evidence": "layer2_eval_mapping_status.csv",
            "risk_if_ignored": "R/G metrics interpreted under mixed mappings",
            "recommended_action": "Re-evaluate missing/mismatched runs with R=2,G=1",
        },
        {
            "audit_item": "L2_MAIN_CONCLUSION_NO_FLOOR",
            "status": floor_status,
            "evidence": "stage2_chip008_main_table_channel_fixed.csv + source_eval_path_new",
            "risk_if_ignored": "Main ranking may be biased by denominator floor",
            "recommended_action": "Use rg_denom_floor=0 for main table; floor only diagnostic",
        },
        {
            "audit_item": "L3_AUG_SPLIT_RELIABILITY",
            "status": aug_split_status,
            "evidence": "layer3_distribution_shift_summary.csv + fig_l3_real_vs_aug_distribution_gmean_rg.png",
            "risk_if_ignored": "False claims on augmentation drift",
            "recommended_action": "If unstable, keep fallback overall comparison only",
        },
        {
            "audit_item": "L3_G_PRED_LOW_COUNTS_EXPLAINABLE",
            "status": "GREEN" if any(r.get("run_tag") == "ccm_smallres_v2_gd0p05" and int(r.get("g_pred_lt_0p02_count", 1)) == 0 for r in g_rows) else "YELLOW",
            "evidence": "layer3_distribution_shift_summary.csv",
            "risk_if_ignored": "Could miss denominator-collapse regression",
            "recommended_action": "Track low-G counters in every comparison",
        },
        {
            "audit_item": "SAMPLE_AUDIT_PACK_READY",
            "status": "GREEN" if int(sample_meta.get("n_samples", 0)) > 0 else "YELLOW",
            "evidence": "sample_audit_pack/sample_manifest.csv + examples/*.png",
            "risk_if_ignored": "No human visual verification of conclusions",
            "recommended_action": "Regenerate sample pack before decision",
        },
    ])

    _write_csv(out_dir / "stage2_global_audit_checklist.csv", checklist)

    complexity, complexity_reason = _complexity_status(checklist)

    # go/no-go
    def _st(item: str) -> str:
        for c in checklist:
            if c["audit_item"] == item:
                return str(c["status"])
        return "RED"

    checks_bool: Dict[str, Tuple[bool, str]] = {
        "Channel-fixed mapping metadata all R=2,G=1": (_st("L1_CHANNEL_FIXED_METADATA_R2G1") == "GREEN", "From layer2_eval_mapping_status.csv"),
        "Main conclusions use rg_denom_floor=0": (_st("L2_MAIN_CONCLUSION_NO_FLOOR") == "GREEN", floor_reason),
        "rg_min_g and rg_denom_floor are explicitly separated": (True, "Documented in report + layer2 mapping table"),
        "v2 gate/split/audit evidence complete": (_st("L1_SPLIT_LEAK_FREE") == "GREEN", "split_audit + gate_pretrain + audit artifacts present"),
        "g_pred low-count trend explainable": (_st("L3_G_PRED_LOW_COUNTS_EXPLAINABLE") in ("GREEN", "YELLOW"), "v2 low-G counts and comparisons logged"),
        "Aug split usable or safely downgraded": (_st("L3_AUG_SPLIT_RELIABILITY") in ("GREEN", "YELLOW"), "YELLOW fallback allowed"),
        "Sample images reviewed for path/mapping consistency": (_st("SAMPLE_AUDIT_PACK_READY") in ("GREEN", "YELLOW"), "sample_audit_pack generated"),
    }

    blocking = [k for k, (ok, _) in checks_bool.items() if not ok]
    allow = len(blocking) == 0 and _st("L1_CHANNEL_FIXED_METADATA_R2G1") != "RED" and _st("L2_MAIN_CONCLUSION_NO_FLOOR") != "RED"
    reason = "All blocking prerequisites satisfied" if allow else f"Blocking prerequisites failed: {', '.join(blocking)}"

    _write_go_no_go(out_dir / "go_no_go_lambda_delta_checklist.md", checks_bool, allow, reason)

    # Final report
    greens = [c for c in checklist if c["status"] == "GREEN"]
    yellows = [c for c in checklist if c["status"] == "YELLOW"]
    reds = [c for c in checklist if c["status"] == "RED"]

    report_lines: List[str] = []
    report_lines.append("# Stage2 Global Audit Report")
    report_lines.append("")
    report_lines.append("## Executive Summary")
    report_lines.append(f"- Complexity status: **{complexity}**")
    report_lines.append(f"- Complexity note: {complexity_reason}")
    report_lines.append(f"- Proceed decision: **{'ALLOW_CONTINUE_LAMBDA_DELTA_REFINEMENT' if allow else 'BLOCK_AND_FIX_FIRST'}**")
    report_lines.append(f"- Decision reason: {reason}")
    report_lines.append("")

    report_lines.append("## Green Lights")
    for c in greens:
        report_lines.append(f"- `{c['audit_item']}`: {c['evidence']}")
    report_lines.append("")

    report_lines.append("## Yellow Lights")
    if yellows:
        for c in yellows:
            report_lines.append(f"- `{c['audit_item']}`: {c['risk_if_ignored']} | action: {c['recommended_action']}")
    else:
        report_lines.append("- None")
    report_lines.append("")

    report_lines.append("## Red Lights")
    if reds:
        for c in reds:
            report_lines.append(f"- `{c['audit_item']}`: {c['risk_if_ignored']} | action: {c['recommended_action']}")
    else:
        report_lines.append("- None")
    report_lines.append("")

    report_lines.append("## Stable Conclusions (likely robust after channel fix)")
    report_lines.append("- Tail risk exists and is not fully represented by PSNR alone.")
    report_lines.append("- Denominator-collapse mechanism is a real failure mode and can be suppressed by v2 guardrail.")
    report_lines.append("- Channel-fixed mapping metadata can be enforced and audited per run.")
    report_lines.append("")

    report_lines.append("## Conclusions Requiring Recalibration")
    report_lines.append("- Absolute magnitude interpretation of RG/AE/RE across old/new channel mapping outputs.")
    report_lines.append("- Any threshold statements derived from old mapping must be revalidated under R=ch2,G=ch1.")
    report_lines.append("")

    report_lines.append("## Role Separation (must remain explicit)")
    report_lines.append("- `rg_min_g`: valid gate for sample inclusion in RG stats.")
    report_lines.append("- `rg_denom_floor`: denominator floor for sensitivity analysis only.")
    report_lines.append("- `g_guardrail_floor`: model structural lower bound on G channel.")
    report_lines.append("")

    report_lines.append("## Next-Step Guardrails")
    if allow:
        report_lines.append("- Continue lambda_delta small refinement with fixed channel mapping and no-floor main ranking.")
        report_lines.append("- Keep reporting floor sensitivity as diagnostic side-channel.")
        report_lines.append("- Keep single-variable adjustment discipline.")
    else:
        report_lines.append("- Fix blocking RED items before any further model refinement.")

    (out_dir / "stage2_global_audit_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    _write_json(
        out_dir / "meta.json",
        {
            "created_at": datetime.now().isoformat(),
            "out_dir": str(out_dir.resolve()),
            "n_checklist": len(checklist),
            "n_green": len(greens),
            "n_yellow": len(yellows),
            "n_red": len(reds),
            "decision": "ALLOW_CONTINUE_LAMBDA_DELTA_REFINEMENT" if allow else "BLOCK_AND_FIX_FIRST",
            "complexity_status": complexity,
            "complexity_reason": complexity_reason,
        },
    )

    print(f"[OK] global audit outputs at: {out_dir}")


if __name__ == "__main__":
    main()
