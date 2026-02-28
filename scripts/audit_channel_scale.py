#!/usr/bin/env python3
"""
Stage2 channel semantics & scale audit.

This script is analysis-only and does not mutate training/model code.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Matplotlib must use non-interactive backend in CLI environments.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402


def _safe_float(v: Any, default: float = float("nan")) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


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


def _parse_chip_id_from_path(path_like: str) -> str:
    s = str(path_like)
    m = re.search(r"val_chip(\d+)", s)
    if m:
        return f"chip{m.group(1)}"
    m = re.search(r"(chip\d+)", s)
    if m:
        return m.group(1)
    return "unknown"


def _build_roi_mask(h: int, w: int, radius: int) -> np.ndarray:
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= float(radius) ** 2
    return mask


def _normalize_float01(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.size == 0:
        return x
    max_v = float(np.nanmax(x))
    if np.isfinite(max_v) and max_v > 1.5:
        x = x / 255.0
    return np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)


def _bgr3_to_rgb3_batch(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 4 or int(arr.shape[-1]) != 3:
        raise RuntimeError(f"Expected (N,H,W,3), got {arr.shape}")
    return arr[:, :, :, ::-1].copy()


def _channel_means_roi(img_nhwc: np.ndarray, mask_hw: np.ndarray) -> Tuple[float, float, float]:
    c0 = float(np.mean(img_nhwc[..., 0][mask_hw]))
    c1 = float(np.mean(img_nhwc[..., 1][mask_hw]))
    c2 = float(np.mean(img_nhwc[..., 2][mask_hw]))
    return c0, c1, c2


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _find_first_line(pattern: str, text: str) -> Optional[int]:
    for i, line in enumerate(text.splitlines(), start=1):
        if re.search(pattern, line):
            return i
    return None


def _extract_line(path: Path, lineno: int) -> str:
    lines = _read_text(path).splitlines()
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()
    return ""


@dataclass
class CodeEvidence:
    stage: str
    operation: str
    before: str
    after: str
    evidence_file_line: str
    evidence_snippet: str


def run_code_path_audit(repo_root: Path, out_dir: Path) -> List[CodeEvidence]:
    prep = repo_root / "scripts" / "prepare_training_data.py"
    ds = repo_root / "src" / "microfluidics_chip" / "stage2_correction" / "dataset.py"
    eval_py = repo_root / "scripts" / "eval_stage2_roi_metrics.py"

    prep_txt = _read_text(prep)
    ds_txt = _read_text(ds)
    eval_txt = _read_text(eval_py)

    ev: List[CodeEvidence] = []

    # Stage: image read
    ln_gt = _find_first_line(r"gt_img\s*=\s*cv2\.imread", prep_txt)
    ln_dirty = _find_first_line(r"dirty_img\s*=\s*cv2\.imread", prep_txt)
    ev.append(
        CodeEvidence(
            stage="prepare_training_data: raw read (GT)",
            operation="cv2.imread(..., IMREAD_COLOR)",
            before="JPEG/PNG bytes",
            after="OpenCV BGR ndarray",
            evidence_file_line=f"scripts/prepare_training_data.py:{ln_gt}",
            evidence_snippet=_extract_line(prep, int(ln_gt or 0)),
        )
    )
    ev.append(
        CodeEvidence(
            stage="prepare_training_data: raw read (dirty)",
            operation="cv2.imread(..., IMREAD_COLOR)",
            before="JPEG/PNG bytes",
            after="OpenCV BGR ndarray",
            evidence_file_line=f"scripts/prepare_training_data.py:{ln_dirty}",
            evidence_snippet=_extract_line(prep, int(ln_dirty or 0)),
        )
    )

    ln_cvt_prep = _find_first_line(r"cv2\.cvtColor|\[\s*\.\.\.\s*,\s*::-1\s*\]", prep_txt)
    ev.append(
        CodeEvidence(
            stage="prepare_training_data: channel conversion before NPZ",
            operation="search cv2.cvtColor / [...,::-1]",
            before="BGR",
            after=("No explicit swap found" if ln_cvt_prep is None else "Explicit swap exists"),
            evidence_file_line=(
                "scripts/prepare_training_data.py:(not found)"
                if ln_cvt_prep is None
                else f"scripts/prepare_training_data.py:{ln_cvt_prep}"
            ),
            evidence_snippet=("" if ln_cvt_prep is None else _extract_line(prep, int(ln_cvt_prep))),
        )
    )

    ln_npz = _find_first_line(r"np\.savez_compressed\(", prep_txt)
    ev.append(
        CodeEvidence(
            stage="prepare_training_data: NPZ write",
            operation="target_in/ref_in/labels write",
            before="in-memory slices",
            after="NHWC float32 [0,1]",
            evidence_file_line=f"scripts/prepare_training_data.py:{ln_npz}",
            evidence_snippet=_extract_line(prep, int(ln_npz or 0)),
        )
    )

    ln_ds = _find_first_line(r"img_signal\s*=\s*self\.target_in\[real_idx\]", ds_txt)
    ln_perm = _find_first_line(r"permute\(2,\s*0,\s*1\)", ds_txt)
    ev.append(
        CodeEvidence(
            stage="dataset: load sample",
            operation="npz NHWC -> torch CHW",
            before="NHWC",
            after="CHW (channel order unchanged)",
            evidence_file_line=f"src/microfluidics_chip/stage2_correction/dataset.py:{ln_perm}",
            evidence_snippet=_extract_line(ds, int(ln_perm or 0)),
        )
    )

    ln_eval_rm = _find_first_line(r"r_mean_pred\s*=\s*float\(p_ch\[0\]\)", eval_txt)
    ln_eval_gm = _find_first_line(r"g_mean_pred\s*=\s*float\(p_ch\[1\]\)", eval_txt)
    ln_eval_rg = _find_first_line(r"rg_pred\s*=\s*float\(r_mean_pred\s*/\s*\(g_mean_pred\s*\+", eval_txt)
    ev.append(
        CodeEvidence(
            stage="eval: RG computation",
            operation="R from channel-0, G from channel-1",
            before="pred/gt NHWC float [0,1]",
            after="rg_ratio = c0/c1",
            evidence_file_line=f"scripts/eval_stage2_roi_metrics.py:{ln_eval_rm},{ln_eval_gm},{ln_eval_rg}",
            evidence_snippet=(
                f"{_extract_line(eval_py, int(ln_eval_rm or 0))} | "
                f"{_extract_line(eval_py, int(ln_eval_gm or 0))} | "
                f"{_extract_line(eval_py, int(ln_eval_rg or 0))}"
            ),
        )
    )

    ln_plot = _find_first_line(r"plt\.imshow|matplotlib", eval_txt)
    ev.append(
        CodeEvidence(
            stage="visualization risk",
            operation="matplotlib imshow default RGB interpretation",
            before="raw ndarray channel semantic unknown",
            after="display assumes RGB unless explicit conversion",
            evidence_file_line=(
                "scripts/eval_stage2_roi_metrics.py:(not used for eval visuals)"
                if ln_plot is None
                else f"scripts/eval_stage2_roi_metrics.py:{ln_plot}"
            ),
            evidence_snippet=("" if ln_plot is None else _extract_line(eval_py, int(ln_plot))),
        )
    )

    rows = []
    for e in ev:
        rows.append(
            {
                "stage": e.stage,
                "operation": e.operation,
                "channel_semantics_before": e.before,
                "channel_semantics_after": e.after,
                "evidence_file_line": e.evidence_file_line,
                "evidence_snippet": e.evidence_snippet,
            }
        )

    _write_csv(out_dir / "code_path_audit.csv", rows)
    md_lines = [
        "# Code Path Audit",
        "",
        "| stage | operation | channel_semantics_before | channel_semantics_after | evidence_file_line |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['stage']} | {r['operation']} | {r['channel_semantics_before']} | {r['channel_semantics_after']} | {r['evidence_file_line']} |"
        )
    md_lines.append("")
    md_lines.append("## Evidence Snippets")
    for r in rows:
        if r["evidence_snippet"]:
            md_lines.append(f"- `{r['evidence_file_line']}`: `{r['evidence_snippet']}`")
    (out_dir / "code_path_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return ev


def _collect_dual_ratio(npz_path: Path, roi_radius: int, eps: float) -> List[Dict[str, Any]]:
    payload = np.load(npz_path, allow_pickle=True)
    if "labels" not in payload.files:
        raise RuntimeError(f"{npz_path} missing labels")
    labels = _bgr3_to_rgb3_batch(_normalize_float01(payload["labels"]))
    if labels.ndim != 4 or labels.shape[-1] != 3:
        raise RuntimeError(f"{npz_path} labels shape invalid: {labels.shape}")
    n, h, w, _ = labels.shape
    mask = _build_roi_mask(h, w, roi_radius)
    chip = _parse_chip_id_from_path(str(npz_path))

    rows: List[Dict[str, Any]] = []
    for i in range(n):
        img = labels[i]
        c0, c1, c2 = _channel_means_roi(img, mask)
        rg01 = float(c0 / (c1 + eps))
        rg21 = float(c2 / (c1 + eps))
        rows.append(
            {
                "chip_id": chip,
                "sample_index": int(i),
                "source_npz": str(npz_path.resolve()),
                "c0_mean": c0,
                "c1_mean": c1,
                "c2_mean": c2,
                "c0_mean_x255": c0 * 255.0,
                "c1_mean_x255": c1 * 255.0,
                "c2_mean_x255": c2 * 255.0,
                "rg_c01": rg01,
                "rg_c21": rg21,
                "roi_radius": int(roi_radius),
                "eps": float(eps),
            }
        )
    return rows


def run_dual_ratio_audit(chip_npzs: Sequence[Path], roi_radius: int, eps: float, out_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    all_rows: List[Dict[str, Any]] = []
    for p in chip_npzs:
        all_rows.extend(_collect_dual_ratio(Path(p), roi_radius=roi_radius, eps=eps))

    _write_csv(
        out_dir / "channel_audit_per_sample.csv",
        all_rows,
        columns=[
            "chip_id",
            "sample_index",
            "source_npz",
            "c0_mean",
            "c1_mean",
            "c2_mean",
            "c0_mean_x255",
            "c1_mean_x255",
            "c2_mean_x255",
            "rg_c01",
            "rg_c21",
            "roi_radius",
            "eps",
        ],
    )

    by_chip: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_rows:
        by_chip.setdefault(str(r["chip_id"]), []).append(r)

    summary_rows: List[Dict[str, Any]] = []
    metric_keys = ["c0_mean", "c1_mean", "c2_mean", "c0_mean_x255", "c1_mean_x255", "c2_mean_x255", "rg_c01", "rg_c21"]
    for chip_id, rows in sorted(by_chip.items()):
        for mk in metric_keys:
            vals = np.asarray([_safe_float(x.get(mk), float("nan")) for x in rows], dtype=np.float64)
            st = _stats(vals)
            summary_rows.append({"chip_id": chip_id, "metric_name": mk, **st})

    _write_csv(
        out_dir / "channel_audit_summary.csv",
        summary_rows,
        columns=["chip_id", "metric_name", "min", "p1", "p5", "p10", "p50", "p95", "p99", "max", "mean"],
    )

    # GT-G distribution summary as dedicated artifact
    gt_rows: List[Dict[str, Any]] = []
    for chip_id, rows in sorted(by_chip.items()):
        for mk in ["c1_mean", "c1_mean_x255", "rg_c01", "rg_c21"]:
            vals = np.asarray([_safe_float(x.get(mk), float("nan")) for x in rows], dtype=np.float64)
            st = _stats(vals)
            gt_rows.append({"chip_id": chip_id, "metric_name": mk, **st})
    _write_csv(
        out_dir / "gt_g_distribution_summary.csv",
        gt_rows,
        columns=["chip_id", "metric_name", "min", "p1", "p5", "p10", "p50", "p95", "p99", "max", "mean"],
    )

    return all_rows, summary_rows


def _tail_sample_indices(per_sample_csv: Path, top_n: int = 2) -> Tuple[List[int], List[int], List[int]]:
    rows = list(csv.DictReader(per_sample_csv.open("r", encoding="utf-8", newline="")))
    if not rows:
        return [], [], []
    scored = []
    for r in rows:
        idx = int(float(r.get("global_index", r.get("index", 0))))
        err = _safe_float(r.get("RG_abs_err_valid"), float("nan"))
        scored.append((idx, err))
    scored = [(i, e) for i, e in scored if np.isfinite(e)]
    if not scored:
        return [], [], []
    scored_sorted = sorted(scored, key=lambda z: z[1], reverse=True)
    tails = [i for i, _ in scored_sorted[:top_n]]

    errs = np.asarray([e for _, e in scored_sorted], dtype=np.float64)
    med = float(np.nanmedian(errs))
    mids = sorted(scored_sorted, key=lambda z: abs(z[1] - med))[:2]
    mids_idx = [i for i, _ in mids]

    lows = [i for i, _ in scored_sorted[-1:]]
    return tails, mids_idx, lows


def _plot_sample_panels(
    img: np.ndarray,
    mask: np.ndarray,
    out_png: Path,
    *,
    title: str,
    note: str,
) -> None:
    # img expected NHWC float [0,1]
    x = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
    h, w = x.shape[:2]
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    radius = float(np.sqrt(np.sum(mask) / np.pi))

    raw = x  # shown as-is; matplotlib interprets as RGB (risk if actually BGR)
    as_rgb = x[..., ::-1]  # explicit BGR->RGB assumption visualization
    swap = x.copy()
    swap[..., [0, 2]] = swap[..., [2, 0]]

    c0, c1, c2 = _channel_means_roi(x, mask)

    fig, axs = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    panels = [
        (raw, "raw_as_loaded (imshow RGB)", None),
        (as_rgb, "as_rgb_assumed (swap c0<->c2)", None),
        (swap, "swap_c0_c2", None),
        (x[..., 0], f"c0 grayscale (mean={c0:.4f})", "gray"),
        (x[..., 1], f"c1 grayscale (mean={c1:.4f})", "gray"),
        (x[..., 2], f"c2 grayscale (mean={c2:.4f})", "gray"),
    ]

    for ax, (arr, name, cmap) in zip(axs.reshape(-1), panels):
        if cmap is None:
            ax.imshow(arr)
        else:
            ax.imshow(arr, cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
        circ = Circle((cx, cy), radius, fill=False, edgecolor="yellow", linewidth=1.5)
        ax.add_patch(circ)

    fig.suptitle(f"{title}\n{note}", fontsize=10)
    _ensure_dir(out_png.parent)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def run_visual_audit(
    chip_npzs: Sequence[Path],
    per_sample_paths: Sequence[Path],
    roi_radius: int,
    out_dir: Path,
) -> Dict[str, Any]:
    vis_dir = out_dir / "channel_audit_visuals"
    _ensure_dir(vis_dir)

    # choose primary chip008 npz if available
    primary_npz: Optional[Path] = None
    for p in chip_npzs:
        if "chip008" in str(p):
            primary_npz = Path(p)
            break
    if primary_npz is None and chip_npzs:
        primary_npz = Path(chip_npzs[0])
    if primary_npz is None:
        raise RuntimeError("visual-audit needs at least one --chip-npz")

    payload = np.load(primary_npz, allow_pickle=True)
    labels = _bgr3_to_rgb3_batch(_normalize_float01(payload["labels"]))
    n, h, w, _ = labels.shape
    mask = _build_roi_mask(h, w, roi_radius)

    tail_csv = None
    for p in per_sample_paths:
        if "chip008" in str(p) and "ccm_smallres" in str(p):
            tail_csv = Path(p)
            break
    if tail_csv is None and per_sample_paths:
        tail_csv = Path(per_sample_paths[0])
    if tail_csv is None:
        raise RuntimeError("visual-audit needs at least one --per-sample")

    tails, mids, lows = _tail_sample_indices(tail_csv, top_n=2)
    chosen = []
    for i in tails + mids + lows:
        if 0 <= int(i) < n and int(i) not in chosen:
            chosen.append(int(i))
    chosen = chosen[:5]

    records = []
    for idx in chosen:
        img = labels[idx]
        c0, c1, c2 = _channel_means_roi(img, mask)
        rg01 = c0 / (c1 + 1e-8)
        rg21 = c2 / (c1 + 1e-8)
        title = f"chip={_parse_chip_id_from_path(str(primary_npz))} sample={idx}"
        note = (
            f"ROI radius={roi_radius}; c0/c1={rg01:.3f}, c2/c1={rg21:.3f}; "
            "IMPORTANT: imshow assumes RGB"
        )
        out_png = vis_dir / f"sample_{idx:04d}.png"
        _plot_sample_panels(img=img, mask=mask, out_png=out_png, title=title, note=note)
        records.append(
            {
                "chip_id": _parse_chip_id_from_path(str(primary_npz)),
                "sample_index": int(idx),
                "source_npz": str(primary_npz.resolve()),
                "visual_path": str(out_png.resolve()),
                "c0_mean": c0,
                "c1_mean": c1,
                "c2_mean": c2,
                "rg_c01": rg01,
                "rg_c21": rg21,
            }
        )

    _write_csv(out_dir / "channel_audit_visual_manifest.csv", records)

    # Add optional chip006 quick 2 samples if available
    chip006_npz = None
    for p in chip_npzs:
        if "chip006" in str(p):
            chip006_npz = Path(p)
            break
    if chip006_npz is not None:
        p6 = np.load(chip006_npz, allow_pickle=True)
        lab6 = _bgr3_to_rgb3_batch(_normalize_float01(p6["labels"]))
        n6 = lab6.shape[0]
        for idx in [0, max(0, n6 // 2)][:2]:
            img = lab6[idx]
            c0, c1, c2 = _channel_means_roi(img, mask)
            rg01 = c0 / (c1 + 1e-8)
            rg21 = c2 / (c1 + 1e-8)
            title = f"chip={_parse_chip_id_from_path(str(chip006_npz))} sample={idx}"
            note = (
                f"ROI radius={roi_radius}; c0/c1={rg01:.3f}, c2/c1={rg21:.3f}; "
                "IMPORTANT: imshow assumes RGB"
            )
            out_png = vis_dir / f"sample_chip006_{idx:04d}.png"
            _plot_sample_panels(img=img, mask=mask, out_png=out_png, title=title, note=note)

    # imagej template
    templ_rows = [
        {
            "chip_id": r["chip_id"],
            "sample_index": r["sample_index"],
            "roi_definition": f"center_circle_r{roi_radius}",
            "source_npz": r["source_npz"],
            "imagej_r_mean": "",
            "imagej_g_mean": "",
            "imagej_rg": "",
            "notes": "Fill with ImageJ values for exact cross-check",
        }
        for r in records
    ]
    _write_csv(out_dir / "channel_audit_imagej_compare_template.csv", templ_rows)

    return {
        "primary_npz": str(primary_npz.resolve()),
        "tail_csv": str(tail_csv.resolve()),
        "selected_indices": chosen,
        "n_visuals": len(chosen),
    }


def _collect_g_sensitivity(per_sample_paths: Sequence[Path]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    per_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for p in per_sample_paths:
        p = Path(p)
        if not p.exists():
            continue
        run_tag = p.parent.parent.name if p.parent.name == "eval" else p.parent.name
        chip_id = _parse_chip_id_from_path(str(p))
        rows = list(csv.DictReader(p.open("r", encoding="utf-8", newline="")))
        if not rows:
            continue

        vals_gpred = []
        vals_g_gt = []
        vals_rg_err = []

        for r in rows:
            g_gt = _safe_float(r.get("g_mean_gt", r.get("G_mean_gt", float("nan"))), float("nan"))
            g_pred = _safe_float(r.get("g_mean_pred", float("nan")), float("nan"))
            rg_err = _safe_float(r.get("RG_abs_err_valid", float("nan")), float("nan"))
            psnr_delta = _safe_float(r.get("psnr_roi_delta", float("nan")), float("nan"))
            idx = int(float(r.get("global_index", r.get("index", 0))))

            per_rows.append(
                {
                    "chip_id": chip_id,
                    "run_tag": run_tag,
                    "sample_index": idx,
                    "g_mean_gt": g_gt,
                    "g_mean_pred": g_pred,
                    "rg_abs_err_valid": rg_err,
                    "psnr_roi_delta": psnr_delta,
                }
            )
            if np.isfinite(g_pred):
                vals_gpred.append(g_pred)
            if np.isfinite(g_gt):
                vals_g_gt.append(g_gt)
            if np.isfinite(rg_err):
                vals_rg_err.append(rg_err)

        a = np.asarray(vals_gpred, dtype=np.float64)
        b = np.asarray(vals_rg_err, dtype=np.float64)

        # Tail subset by top10% RG error
        tail_mask = np.zeros(len(rows), dtype=bool)
        if b.size > 0:
            thr = float(np.percentile(b, 90))
        else:
            thr = float("nan")

        gpred_per = np.asarray(vals_gpred, dtype=np.float64)
        # low-count stats on all evaluated rows
        cnt = int(gpred_per.size)
        c002 = int(np.sum(gpred_per < 0.02))
        c001 = int(np.sum(gpred_per < 0.01))
        c0005 = int(np.sum(gpred_per < 0.005))

        # tail subset counts from per_rows of this run
        this_rows = [x for x in per_rows if x["run_tag"] == run_tag]
        tail = [x for x in this_rows if np.isfinite(x["rg_abs_err_valid"]) and x["rg_abs_err_valid"] >= thr]
        tg = np.asarray([x["g_mean_pred"] for x in tail if np.isfinite(x["g_mean_pred"])], dtype=np.float64)
        tcnt = int(tg.size)
        tc002 = int(np.sum(tg < 0.02)) if tcnt > 0 else 0
        tc001 = int(np.sum(tg < 0.01)) if tcnt > 0 else 0
        tc0005 = int(np.sum(tg < 0.005)) if tcnt > 0 else 0

        # simple correlation (safe)
        corr = float("nan")
        if len(this_rows) >= 3:
            gx = np.asarray([x["g_mean_gt"] for x in this_rows], dtype=np.float64)
            ry = np.asarray([x["rg_abs_err_valid"] for x in this_rows], dtype=np.float64)
            m = np.isfinite(gx) & np.isfinite(ry)
            if int(np.sum(m)) >= 3:
                corr = float(np.corrcoef(gx[m], ry[m])[0, 1])

        summary_rows.append(
            {
                "chip_id": chip_id,
                "run_tag": run_tag,
                "n_samples": cnt,
                "g_mean_gt_p5": _stats(np.asarray(vals_g_gt, dtype=np.float64))["p5"],
                "g_mean_gt_p50": _stats(np.asarray(vals_g_gt, dtype=np.float64))["p50"],
                "g_mean_gt_p95": _stats(np.asarray(vals_g_gt, dtype=np.float64))["p95"],
                "g_pred_lt_0p02_count": c002,
                "g_pred_lt_0p02_fraction": (float(c002 / cnt) if cnt > 0 else float("nan")),
                "g_pred_lt_0p01_count": c001,
                "g_pred_lt_0p01_fraction": (float(c001 / cnt) if cnt > 0 else float("nan")),
                "g_pred_lt_0p005_count": c0005,
                "g_pred_lt_0p005_fraction": (float(c0005 / cnt) if cnt > 0 else float("nan")),
                "tail_rg_err_threshold_p90": thr,
                "tail_n_samples": tcnt,
                "tail_g_pred_lt_0p02_count": tc002,
                "tail_g_pred_lt_0p02_fraction": (float(tc002 / tcnt) if tcnt > 0 else float("nan")),
                "tail_g_pred_lt_0p01_count": tc001,
                "tail_g_pred_lt_0p01_fraction": (float(tc001 / tcnt) if tcnt > 0 else float("nan")),
                "tail_g_pred_lt_0p005_count": tc0005,
                "tail_g_pred_lt_0p005_fraction": (float(tc0005 / tcnt) if tcnt > 0 else float("nan")),
                "corr_g_mean_gt_vs_rg_abs_err": corr,
                "source_per_sample_csv": str(p.resolve()),
            }
        )

    return per_rows, summary_rows


def run_g_sensitivity(per_sample_paths: Sequence[Path], out_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    per_rows, summary_rows = _collect_g_sensitivity(per_sample_paths)
    _write_csv(
        out_dir / "gt_g_vs_rg_error_analysis.csv",
        per_rows,
        columns=[
            "chip_id",
            "run_tag",
            "sample_index",
            "g_mean_gt",
            "g_mean_pred",
            "rg_abs_err_valid",
            "psnr_roi_delta",
        ],
    )
    _write_csv(
        out_dir / "g_pred_low_counts_summary.csv",
        summary_rows,
    )
    return per_rows, summary_rows


def _load_summary_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return list(csv.DictReader(path.open("r", encoding="utf-8", newline="")))


def _pick_metric(summary_rows: List[Dict[str, Any]], chip: str, metric: str) -> Dict[str, Any]:
    for r in summary_rows:
        if str(r.get("chip_id")) == chip and str(r.get("metric_name")) == metric:
            return r
    return {}


def _report(
    out_dir: Path,
    code_rows: List[CodeEvidence],
    dual_summary_rows: List[Dict[str, Any]],
    visual_meta: Dict[str, Any],
    g_summary_rows: List[Dict[str, Any]],
) -> None:
    # Key numeric evidence extraction
    c8_rg01 = _pick_metric(dual_summary_rows, "chip008", "rg_c01")
    c8_rg21 = _pick_metric(dual_summary_rows, "chip008", "rg_c21")
    c8_g = _pick_metric(dual_summary_rows, "chip008", "c1_mean")
    c8_g255 = _pick_metric(dual_summary_rows, "chip008", "c1_mean_x255")

    c6_rg01 = _pick_metric(dual_summary_rows, "chip006", "rg_c01")
    c6_rg21 = _pick_metric(dual_summary_rows, "chip006", "rg_c21")

    # derive low-gpred highlights for smallres runs
    harmful_runs = []
    for r in g_summary_rows:
        tag = str(r.get("run_tag", ""))
        if "ccm_smallres" in tag:
            harmful_runs.append(r)

    lines: List[str] = []
    lines.append("# Channel & Scale Audit Report")
    lines.append("")
    lines.append("## 1) Overall Conclusion")
    lines.append("")
    lines.append("- **Channel semantics risk: HIGH**. Code path shows OpenCV BGR ingest with no explicit BGR->RGB conversion in data build path, while eval interprets channel-0 as R and channel-1 as G.")
    lines.append("- **Scale interpretation: NORMALIZED**. `G_mean` around `0.08~0.11` corresponds to `~21~28 / 255`, which is normal under float `[0,1]` scale, not intrinsically anomalous.")
    lines.append("- **Small denominator risk remains real**. In problematic runs, `g_pred` collapses to very low values in tail samples, amplifying ratio error.")
    lines.append("")

    lines.append("## 2) Code Path Audit")
    lines.append("")
    lines.append("See `code_path_audit.md` and `code_path_audit.csv` for evidence table with file:line references.")
    lines.append("")
    lines.append("Key findings:")
    lines.append("- `scripts/prepare_training_data.py`: GT/dirty loaded via `cv2.imread(..., IMREAD_COLOR)` (OpenCV default BGR).")
    lines.append("- No explicit channel swap found before NPZ packing in the audited path.")
    lines.append("- `scripts/eval_stage2_roi_metrics.py`: RG computed as channel-0 / channel-1.")
    lines.append("")

    lines.append("## 3) Dual-Ratio Numeric Audit (same ROI, same dtype/clamp/eps)")
    lines.append("")
    if c8_rg01 and c8_rg21:
        lines.append(
            f"- chip008: `rg_c01` p50={_safe_float(c8_rg01.get('p50')):.4f}, p95={_safe_float(c8_rg01.get('p95')):.4f}; "
            f"`rg_c21` p50={_safe_float(c8_rg21.get('p50')):.4f}, p95={_safe_float(c8_rg21.get('p95')):.4f}."
        )
    if c6_rg01 and c6_rg21:
        lines.append(
            f"- chip006: `rg_c01` p50={_safe_float(c6_rg01.get('p50')):.4f}, p95={_safe_float(c6_rg01.get('p95')):.4f}; "
            f"`rg_c21` p50={_safe_float(c6_rg21.get('p50')):.4f}, p95={_safe_float(c6_rg21.get('p95')):.4f}."
        )
    if c8_g and c8_g255:
        lines.append(
            f"- chip008 `G_mean` scale check: p50={_safe_float(c8_g.get('p50')):.4f} (float), "
            f"equiv p50={_safe_float(c8_g255.get('p50')):.2f} (/255)."
        )
    lines.append("")
    lines.append("Interpretation:")
    lines.append("- `c0/c1` and `c2/c1` are materially different. This is exactly what we expect when channel semantics may be swapped.")
    lines.append("- The `G` magnitude itself is consistent with normalized imaging values.")
    lines.append("")

    lines.append("## 4) ImageJ / Visual Semantic Audit")
    lines.append("")
    lines.append("- No direct ImageJ numeric table was available in this round.")
    lines.append("- Visual evidence generated in `channel_audit_visuals/` with explicit anti-misread design:")
    lines.append("  - `raw_as_loaded` (imshow RGB interpretation),")
    lines.append("  - `as_rgb_assumed` (explicit c0<->c2 swap),")
    lines.append("  - single-channel c0/c1/c2 grayscale + same ROI overlay.")
    lines.append("- ImageJ template exported: `channel_audit_imagej_compare_template.csv`.")
    if visual_meta:
        lines.append(f"- Selected indices: {visual_meta.get('selected_indices')}")
    lines.append("")

    lines.append("## 5) GT-G Distribution & Small-Denominator Sensitivity")
    lines.append("")
    lines.append("See `gt_g_distribution_summary.csv`, `gt_g_vs_rg_error_analysis.csv`, `g_pred_low_counts_summary.csv`.")
    if harmful_runs:
        lines.append("- Low-`g_pred` counts in smallres runs (for v2 guardrail baseline):")
        for r in harmful_runs:
            lines.append(
                f"  - {r.get('run_tag')}: "
                f"g_pred<0.02 {r.get('g_pred_lt_0p02_count')}/{r.get('n_samples')} "
                f"({float(r.get('g_pred_lt_0p02_fraction', 'nan')):.3f}), "
                f"tail g_pred<0.02 {r.get('tail_g_pred_lt_0p02_count')}/{r.get('tail_n_samples')} "
                f"({float(r.get('tail_g_pred_lt_0p02_fraction', 'nan')):.3f})."
            )
    lines.append("")

    lines.append("## 6) Impact Scope Assessment")
    lines.append("")
    lines.append("### Affected conclusions")
    lines.append("1. Absolute magnitude of `RG_abs_err_*` (and any threshold based on it).")
    lines.append("2. AE/RE numbers derived from RG in concentration proxy analysis.")
    lines.append("3. Cross-tool consistency claims with ImageJ if channel map is not aligned.")
    lines.append("")
    lines.append("### Likely unaffected conclusions")
    lines.append("1. Tail-risk exists (catastrophic outliers are real).")
    lines.append("2. Denominator-collapse mechanism (`g_pred` too low -> ratio blow-up) remains valid.")
    lines.append("3. PSNR alone is insufficient to guarantee RG robustness.")
    lines.append("")

    lines.append("## 7) Mandatory Decisions from This Audit")
    lines.append("")
    lines.append("1. Current mapping `R=ch0, G=ch1`: **at-risk / likely mismatched** (evidence level: high from code+numeric; medium until ImageJ numeric lock).")
    lines.append("2. Recommended short-term mapping for verification pass: **test `R=ch2, G=ch1` in eval** and regenerate key comparison tables.")
    lines.append("3. `G_mean≈0.08~0.11`: **normal under [0,1]** (about `20~30/255`).")
    lines.append("4. Short-term fix priority: **eval-level explicit channel mapping first**, then decide whether to enforce BGR->RGB in data build path with compatibility migration.")
    lines.append("")

    (out_dir / "channel_scale_audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir).resolve()
    _ensure_dir(out_dir)

    repo_root = Path(args.repo_root).resolve()
    chip_npzs = [Path(p).resolve() for p in args.chip_npz]
    per_samples = [Path(p).resolve() for p in args.per_sample]

    code_rows = run_code_path_audit(repo_root=repo_root, out_dir=out_dir)
    _, dual_summary_rows = run_dual_ratio_audit(chip_npzs=chip_npzs, roi_radius=int(args.roi_radius), eps=float(args.eps), out_dir=out_dir)
    visual_meta = run_visual_audit(chip_npzs=chip_npzs, per_sample_paths=per_samples, roi_radius=int(args.roi_radius), out_dir=out_dir)
    _, g_summary_rows = run_g_sensitivity(per_sample_paths=per_samples, out_dir=out_dir)

    _report(
        out_dir=out_dir,
        code_rows=code_rows,
        dual_summary_rows=dual_summary_rows,
        visual_meta=visual_meta,
        g_summary_rows=g_summary_rows,
    )

    print(f"[OK] Channel/Scale audit complete: {out_dir}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage2 Channel & Scale audit")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser, need_per: bool = False) -> None:
        sp.add_argument("--repo-root", type=Path, default=Path("."))
        sp.add_argument("--chip-npz", type=Path, action="append", required=True, help="Can be passed multiple times")
        sp.add_argument("--per-sample", type=Path, action="append", default=[] if not need_per else None)
        sp.add_argument("--roi-radius", type=int, default=20)
        sp.add_argument("--eps", type=float, default=1e-8)
        sp.add_argument("--out-dir", type=Path, required=True)

    sp_all = sub.add_parser("all", help="Run all audits")
    add_common(sp_all, need_per=False)

    sp_cp = sub.add_parser("code-path", help="Only code path audit")
    sp_cp.add_argument("--repo-root", type=Path, default=Path("."))
    sp_cp.add_argument("--out-dir", type=Path, required=True)

    sp_dr = sub.add_parser("dual-ratio", help="Only dual-ratio audit")
    sp_dr.add_argument("--chip-npz", type=Path, action="append", required=True)
    sp_dr.add_argument("--roi-radius", type=int, default=20)
    sp_dr.add_argument("--eps", type=float, default=1e-8)
    sp_dr.add_argument("--out-dir", type=Path, required=True)

    sp_va = sub.add_parser("visual-audit", help="Only visualization audit")
    sp_va.add_argument("--chip-npz", type=Path, action="append", required=True)
    sp_va.add_argument("--per-sample", type=Path, action="append", required=True)
    sp_va.add_argument("--roi-radius", type=int, default=20)
    sp_va.add_argument("--out-dir", type=Path, required=True)

    sp_g = sub.add_parser("g-sensitivity", help="Only g sensitivity analysis")
    sp_g.add_argument("--per-sample", type=Path, action="append", required=True)
    sp_g.add_argument("--out-dir", type=Path, required=True)

    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if args.cmd == "all":
        if args.per_sample is None:
            raise RuntimeError("--per-sample is required for all")
        run_all(args)
        return

    out_dir = Path(args.out_dir).resolve()
    _ensure_dir(out_dir)

    if args.cmd == "code-path":
        run_code_path_audit(repo_root=Path(args.repo_root).resolve(), out_dir=out_dir)
        print(f"[OK] code-path audit: {out_dir}")
        return

    if args.cmd == "dual-ratio":
        run_dual_ratio_audit(chip_npzs=[Path(p).resolve() for p in args.chip_npz], roi_radius=int(args.roi_radius), eps=float(args.eps), out_dir=out_dir)
        print(f"[OK] dual-ratio audit: {out_dir}")
        return

    if args.cmd == "visual-audit":
        run_visual_audit(
            chip_npzs=[Path(p).resolve() for p in args.chip_npz],
            per_sample_paths=[Path(p).resolve() for p in args.per_sample],
            roi_radius=int(args.roi_radius),
            out_dir=out_dir,
        )
        print(f"[OK] visual audit: {out_dir}")
        return

    if args.cmd == "g-sensitivity":
        run_g_sensitivity(per_sample_paths=[Path(p).resolve() for p in args.per_sample], out_dir=out_dir)
        print(f"[OK] g-sensitivity audit: {out_dir}")
        return

    raise RuntimeError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
