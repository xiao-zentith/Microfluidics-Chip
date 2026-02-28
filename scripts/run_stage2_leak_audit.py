#!/usr/bin/env python3
"""
Stage2 leak audit controller: hard gates + contrastive evidence chain.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from microfluidics_chip.stage2_correction.models.dual_stream_unet import RefGuidedUNet
from microfluidics_chip.stage2_correction.roi_utils import build_circular_roi_mask_np


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for r in rows:
        for k in r.keys():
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


def _sha1(path: Path) -> str:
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


def _trace_chip_ids(npz: Path) -> List[str]:
    payload = np.load(npz.resolve(), allow_pickle=True)
    if "trace_chip_id" not in payload.files:
        return []
    arr = np.asarray(payload["trace_chip_id"])
    return sorted(set(str(x) for x in arr.tolist() if str(x)))


def _identity_near_zero_count(npz: Path, thr: float = 1e-6) -> int:
    payload = np.load(npz.resolve(), allow_pickle=True)
    if "target_in" not in payload.files or "labels" not in payload.files:
        return -1
    x = _bgr3_to_rgb3_batch(_normalize_float01(payload["target_in"]))
    y = _bgr3_to_rgb3_batch(_normalize_float01(payload["labels"]))
    if x.shape != y.shape or x.ndim != 4:
        return -1
    diff = np.abs(x - y)
    m = diff.reshape(diff.shape[0], -1).max(axis=1)
    return int(np.sum(m < float(thr)))


def _fmt(v: Any, nd: int = 4) -> str:
    try:
        x = float(v)
    except Exception:
        return "nan"
    if not np.isfinite(x):
        return "nan"
    return f"{x:.{nd}f}"


@dataclass
class StepResult:
    name: str
    command: List[str]
    returncode: int
    stdout_log: str
    stderr_log: str


def _run_cmd(name: str, cmd: Sequence[str], run_dir: Path) -> StepResult:
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stdout_p = logs_dir / f"{name}.stdout.log"
    stderr_p = logs_dir / f"{name}.stderr.log"

    proc = subprocess.run(list(cmd), capture_output=True, text=True)
    stdout_p.write_text(proc.stdout or "", encoding="utf-8")
    stderr_p.write_text(proc.stderr or "", encoding="utf-8")

    return StepResult(
        name=name,
        command=list(cmd),
        returncode=int(proc.returncode),
        stdout_log=str(stdout_p.resolve()),
        stderr_log=str(stderr_p.resolve()),
    )


def _eval_summary(path: Path) -> Dict[str, Any]:
    j = _read_json(path)
    if not j:
        return {}
    metrics = j.get("metrics", {})
    rg = j.get("rg_ratio", {})
    return {
        "psnr_full_mean": float(metrics.get("psnr_full", {}).get("mean", float("nan"))),
        "psnr_roi_mean": float(metrics.get("psnr_roi", {}).get("mean", float("nan"))),
        "mse_roi_mean": float(metrics.get("mse_roi", {}).get("mean", float("nan"))),
        "rg_abs_p50": float(rg.get("abs_err", {}).get("p50", float("nan"))),
        "rg_abs_p95": float(rg.get("abs_err", {}).get("p95", float("nan"))),
        "rg_rel_p50": float(rg.get("rel_err", {}).get("p50", float("nan"))),
        "rg_rel_p95": float(rg.get("rel_err", {}).get("p95", float("nan"))),
    }


def _panel_image(images: List[np.ndarray], titles: List[str]) -> np.ndarray:
    cols = len(images)
    if cols == 0:
        return np.zeros((128, 128, 3), dtype=np.uint8)

    h = max(int(im.shape[0]) for im in images)
    w = max(int(im.shape[1]) for im in images)
    top = 24
    gap = 6
    canvas = np.zeros((top + h, cols * w + (cols + 1) * gap, 3), dtype=np.uint8)

    for i, (im, title) in enumerate(zip(images, titles)):
        x0 = gap + i * (w + gap)
        y0 = top
        view = im
        if view.ndim == 2:
            view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
        if view.shape[0] != h or view.shape[1] != w:
            view = cv2.resize(view, (w, h), interpolation=cv2.INTER_NEAREST)
        canvas[y0 : y0 + h, x0 : x0 + w] = view
        cv2.putText(canvas, title, (x0 + 2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
    return canvas


def _to_u8(img: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
    return np.rint(x * 255.0).astype(np.uint8)


def _error_to_u8(e: np.ndarray) -> np.ndarray:
    # map [0,1] absolute error to color heatmap
    g = np.clip(np.asarray(e, dtype=np.float32), 0.0, 1.0)
    g = np.rint(g * 255.0).astype(np.uint8)
    return cv2.applyColorMap(g, cv2.COLORMAP_TURBO)


def _run_viz_sanity(
    npz_path: Path,
    weights: Path,
    out_dir: Path,
    device: str,
    roi_radius: int,
    k: int,
    seed: int,
) -> Dict[str, Any]:
    viz_dir = out_dir / "viz_sanity_samples"
    viz_dir.mkdir(parents=True, exist_ok=True)

    payload = np.load(npz_path.resolve(), allow_pickle=True)
    # NPZ stores cv2-native BGR channels; audit visual sanity runs in RGB space.
    signal = _bgr3_to_rgb3_batch(_normalize_float01(payload["target_in"]))
    ref = _bgr9_to_rgb9_stack_batch(_normalize_float01(payload["ref_in"]))
    gt = _bgr3_to_rgb3_batch(_normalize_float01(payload["labels"]))

    n = int(signal.shape[0])
    if n <= 0:
        raise RuntimeError("viz sanity: empty NPZ")

    rng = np.random.default_rng(int(seed))
    if n <= int(k):
        indices = np.arange(n, dtype=np.int64)
    else:
        indices = np.sort(rng.choice(np.arange(n, dtype=np.int64), size=int(k), replace=False))

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    model = RefGuidedUNet(signal_channels=3, ref_channels=9, out_channels=3, features=[64, 128, 256, 512]).to(dev)
    model.load_state_dict(torch.load(weights.resolve(), map_location=dev))
    model.eval()

    h = int(signal.shape[1])
    w = int(signal.shape[2])
    roi_mask = build_circular_roi_mask_np(height=h, width=w, radius=int(roi_radius), dtype=np.float32)

    sample_paths: List[Dict[str, Any]] = []
    for idx in indices.tolist():
        x = signal[int(idx)]
        r = ref[int(idx)]
        y = gt[int(idx)]

        error_before = np.abs(x - y)
        error_before_ref = np.abs(signal[int(idx)] - gt[int(idx)])
        if not np.allclose(error_before, error_before_ref, atol=1e-8):
            dump_path = viz_dir / f"sample_dump_{int(idx)}.npz"
            np.savez_compressed(
                dump_path,
                input=x,
                gt=y,
                ref=r,
                error_before=error_before,
                error_before_ref=error_before_ref,
                roi_mask=roi_mask,
            )
            raise RuntimeError(
                "FAILED: viz/index mismatch "
                f"at idx={idx}, dump={dump_path}"
            )

        xb = torch.from_numpy(x[None]).permute(0, 3, 1, 2).float().to(dev)
        rb = torch.from_numpy(r[None]).permute(0, 3, 1, 2).float().to(dev)
        with torch.no_grad():
            pred = model(xb, rb)
            pred = torch.clamp(pred, 0.0, 1.0)
        p = pred.cpu().permute(0, 2, 3, 1).numpy()[0]
        error_after = np.abs(p - y)

        dump_path = viz_dir / f"sample_dump_{int(idx)}.npz"
        np.savez_compressed(
            dump_path,
            input=x,
            pred=p,
            gt=y,
            ref=r,
            error_before=error_before,
            error_after=error_after,
            roi_mask=roi_mask,
        )

        input_u8 = _to_u8(x)
        pred_u8 = _to_u8(p)
        gt_u8 = _to_u8(y)
        err_before_u8 = _error_to_u8(np.mean(error_before, axis=2))
        err_after_u8 = _error_to_u8(np.mean(error_after, axis=2))
        ref0_u8 = _to_u8(r[:, :, 0:3])

        panel = _panel_image(
            [input_u8, pred_u8, gt_u8, err_before_u8, err_after_u8, ref0_u8],
            ["input", "pred", "gt", "error_before", "error_after", "ref_first_slice"],
        )
        vis_path = viz_dir / f"sample_vis_{int(idx)}.png"
        cv2.imwrite(str(vis_path), panel)

        meta = {
            "index": int(idx),
            "diff_tl_max_abs": float(np.max(np.abs(x - y))),
            "diff_tl_mse": float(np.mean((x - y) ** 2)),
            "dump_npz": str(dump_path.resolve()),
            "vis_png": str(vis_path.resolve()),
        }
        meta_path = viz_dir / f"sample_meta_{int(idx)}.json"
        _write_json(meta_path, meta)

        sample_paths.append(
            {
                "index": int(idx),
                "dump": str(dump_path.resolve()),
                "vis": str(vis_path.resolve()),
                "meta": str(meta_path.resolve()),
            }
        )

    return {
        "status": "PASS",
        "k": int(len(sample_paths)),
        "samples": sample_paths,
        "dir": str(viz_dir.resolve()),
    }


def _make_report(
    run_dir: Path,
    manifest: Dict[str, Any],
    failures: List[str],
    hard_fail: bool,
) -> None:
    gate = _read_json(run_dir / "gate_result.json")
    split_ck = _read_json(run_dir / "split_runtime_check.json")
    id_scan = _read_json(run_dir / "npz_identity_scan.json")
    near_dup = _read_json(run_dir / "near_duplicate_summary.json")

    ref_rows: List[Dict[str, Any]] = []
    ref_csv = run_dir / "ref_ablation_metrics.csv"
    if ref_csv.exists():
        with ref_csv.open("r", encoding="utf-8") as f:
            ref_rows = list(csv.DictReader(f))

    def _row_by_mode(mode: str) -> Dict[str, Any]:
        for r in ref_rows:
            if str(r.get("mode", "")) == mode:
                return r
        return {}

    normal = _row_by_mode("normal")
    ref_zero = _row_by_mode("ref_zero")
    signal_zero = _row_by_mode("signal_zero")
    shuffle = _row_by_mode("label_shuffle")

    tl_rows: List[Dict[str, Any]] = []
    tl_csv = run_dir / "npz_identity_top50_tl.csv"
    if tl_csv.exists():
        with tl_csv.open("r", encoding="utf-8") as f:
            tl_rows = list(csv.DictReader(f))

    refcopy_rows: List[Dict[str, Any]] = []
    refcopy_csv = run_dir / "npz_identity_top50_refcopy.csv"
    if refcopy_csv.exists():
        with refcopy_csv.open("r", encoding="utf-8") as f:
            refcopy_rows = list(csv.DictReader(f))

    report = []
    report.append("# Stage2 Leak Audit Report")
    report.append("")
    report.append(f"- run_dir: `{run_dir}`")
    report.append(f"- hard_fail: `{hard_fail}`")
    report.append("")

    report.append("## A) NPZ Identity / Refcopy Gate")
    report.append(f"- identity scan: `npz_identity_scan.json`")
    report.append(f"- gate: `gate_result.json`")
    g_status = str(gate.get("status", "unknown"))
    report.append(f"- gate_status: `{g_status}`")
    if gate:
        fixed = gate.get("fixed", {})
        auto = gate.get("auto_p1", {})
        report.append(
            f"- fixed hard_fail: `{fixed.get('hard_fail')}`; auto_p1 hard_fail: `{auto.get('hard_fail')}`"
        )
        fixed_res = fixed.get("npz_results", []) if isinstance(fixed, dict) else []
        for item in fixed_res[:6]:
            report.append(
                "- "
                f"`{Path(str(item.get('npz_path', ''))).name}` "
                f"near_zero={item.get('near_zero_count')} "
                f"refcopy={item.get('refcopy_count')} "
                f"tau={item.get('tau_refcopy_value_used')}"
            )

    if tl_rows:
        report.append("- top identity suspects (diff_tl_max_abs asc):")
        for r in tl_rows[:5]:
            report.append(
                f"  - idx={r.get('index')} chip={r.get('trace_chip_id')} sample={r.get('trace_sample_id')} "
                f"parent={r.get('trace_aug_parent_sample_id')} diff={r.get('diff_tl_max_abs')}"
            )
    if refcopy_rows:
        report.append("- top refcopy suspects (diff_rl_min_mse asc):")
        for r in refcopy_rows[:5]:
            report.append(
                f"  - idx={r.get('index')} chip={r.get('trace_chip_id')} sample={r.get('trace_sample_id')} "
                f"diff_rl={r.get('diff_rl_min_mse')} affine={r.get('mse_affine_min')}"
            )

    report.append("")
    report.append("## B) Runtime Split Fingerprint")
    if split_ck:
        report.append(f"- train: `{split_ck.get('train_npz_abs_path')}`")
        report.append(f"- val: `{split_ck.get('val_npz_abs_path')}`")
        report.append(f"- chip_intersection: `{split_ck.get('chip_intersection', [])}`")
        report.append(f"- train_sha1: `{split_ck.get('train_sha1')}`")
        report.append(f"- val_sha1: `{split_ck.get('val_sha1')}`")

    report.append("")
    report.append("## C) Ablation Evidence (ref/signal/shuffle)")
    report.append("- metrics file: `ref_ablation_metrics.csv`")
    if normal:
        report.append(
            f"- normal PSNR_roi={normal.get('psnr_roi_mean')} RG_rel_p95={normal.get('rg_rel_p95')}"
        )
    if ref_zero:
        report.append(
            f"- ref_zero PSNR_roi={ref_zero.get('psnr_roi_mean')} RG_rel_p95={ref_zero.get('rg_rel_p95')}"
        )
    if signal_zero:
        report.append(
            f"- signal_zero PSNR_roi={signal_zero.get('psnr_roi_mean')} RG_rel_p95={signal_zero.get('rg_rel_p95')}"
        )
    if shuffle:
        report.append(
            f"- label_shuffle PSNR_roi={shuffle.get('psnr_roi_mean')} RG_rel_p95={shuffle.get('rg_rel_p95')}"
        )
    if normal and shuffle:
        try:
            drop = float(normal.get("psnr_roi_mean")) - float(shuffle.get("psnr_roi_mean"))
            report.append(f"- label_shuffle drop(PSNR_roi)={drop:.3f} dB")
        except Exception:
            pass
    report.append("- ref_scale sweep: `ref_scale_sweep.csv`")

    report.append("")
    report.append("## D) Visualization Sanity")
    viz = manifest.get("viz_sanity", {})
    report.append(f"- status: `{viz.get('status', 'unknown')}`")
    report.append(f"- samples dir: `{viz.get('dir', '')}`")
    sample_list = viz.get("samples", [])
    if isinstance(sample_list, list):
        for s in sample_list[:3]:
            report.append(f"- sample idx={s.get('index')} vis=`{s.get('vis')}` dump=`{s.get('dump')}`")
    if "error" in viz:
        report.append(f"- error: `{viz.get('error')}`")

    report.append("")
    report.append("## E) Cross-split Near-duplicate")
    if near_dup:
        report.append(
            f"- pair_count={near_dup.get('near_duplicate_pair_count')} threshold={near_dup.get('threshold')} "
            f"hash_method={near_dup.get('hash_method_version')}"
        )
        report.append(
            f"- val_with_near_duplicate_count={near_dup.get('val_with_near_duplicate_count')} "
            f"ratio={near_dup.get('val_with_near_duplicate_ratio')}"
        )

    report.append("")
    report.append("## Conclusion")
    if failures:
        report.append("- Audit status: **FAIL**")
        for x in failures:
            report.append(f"- {x}")
    else:
        report.append("- Audit status: **PASS**")
    if hard_fail:
        report.append("- 建议：先清洗/重建数据后再进行模型消融与对比。")
    else:
        report.append("- 建议：可在当前数据上继续做消融，但应保留本审计产物作为附录证据。")

    (run_dir / "leak_audit_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage2 leak audit v2 (hard gate + evidence chain).")
    parser.add_argument("--train-npz", type=Path, required=True, help="train_mix.npz (or train split)")
    parser.add_argument("--val-npz", type=Path, required=True, help="val_real.npz")
    parser.add_argument("--training-all-npz", type=Path, default=None, help="training_all.npz for identity scan + leaky split")
    parser.add_argument("--weights", type=Path, required=True, help="Best Stage2 weights")
    parser.add_argument("--output-root", type=Path, default=Path("runs"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--roi-radius", type=int, default=20)
    parser.add_argument("--rg-min-g", type=float, default=0.02)
    parser.add_argument("--tau-refcopy", type=str, default="1e-4")
    parser.add_argument("--tau-refcopy-auto", type=str, default="auto:p1")
    parser.add_argument("--tau-affine-refcopy", type=float, default=None)
    parser.add_argument("--topk-affine", type=int, default=200)
    parser.add_argument("--allow-identity-count", type=int, default=0)
    parser.add_argument("--allow-refcopy-count", type=int, default=0)
    parser.add_argument("--allow-affine-count", type=int, default=0)
    parser.add_argument("--fail-on-affine-refcopy", action="store_true")
    parser.add_argument("--ref-scale-list", type=str, default="0,0.25,0.5,0.75,1.0")
    parser.add_argument("--dhash-threshold", type=int, default=2)
    parser.add_argument("--viz-k", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-shuffle-drop-db", type=float, default=8.0)
    parser.add_argument("--max-shuffled-psnr-roi", type=float, default=20.0)
    parser.add_argument("--run-leaky-train", dest="run_leaky_train", action="store_true", default=True)
    parser.add_argument("--no-run-leaky-train", dest="run_leaky_train", action="store_false")
    parser.add_argument("--leaky-epochs", type=int, default=1)
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_root.resolve() / f"leak_audit_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    failures: List[str] = []
    hard_fail = False
    steps: List[Dict[str, Any]] = []

    npz_list: List[Path] = []
    if args.training_all_npz is not None:
        npz_list.append(args.training_all_npz.resolve())
    npz_list.append(args.train_npz.resolve())
    npz_list.append(args.val_npz.resolve())
    unique_npz = []
    seen = set()
    for p in npz_list:
        if str(p) not in seen:
            unique_npz.append(p)
            seen.add(str(p))

    # 1) identity scan
    id_cmd = [
        sys.executable,
        str((Path(__file__).resolve().parent / "audit_npz_identity_scan.py")),
        "--out-dir",
        str(run_dir),
        "--topk-affine",
        str(int(args.topk_affine)),
    ]
    for p in unique_npz:
        id_cmd.extend(["--npz", str(p)])
    id_step = _run_cmd("identity_scan", id_cmd, run_dir)
    steps.append(id_step.__dict__)
    if id_step.returncode != 0:
        failures.append("identity_scan_failed")
        hard_fail = True

    # 2) gate fixed + auto
    def _gate_once(tag: str, tau_refcopy: str) -> Dict[str, Any]:
        out = run_dir / f"gate_{tag}"
        cmd = [
            sys.executable,
            str((Path(__file__).resolve().parent / "gate_stage2_dataset.py")),
            "--out-dir",
            str(out),
            "--tau-refcopy",
            str(tau_refcopy),
            "--allow-identity-count",
            str(int(args.allow_identity_count)),
            "--allow-refcopy-count",
            str(int(args.allow_refcopy_count)),
            "--topk-affine",
            str(int(args.topk_affine)),
            "--allow-affine-count",
            str(int(args.allow_affine_count)),
        ]
        if args.tau_affine_refcopy is not None:
            cmd.extend(["--tau-affine-refcopy", str(float(args.tau_affine_refcopy))])
        if bool(args.fail_on_affine_refcopy):
            cmd.append("--fail-on-affine-refcopy")
        for p in unique_npz:
            cmd.extend(["--npz", str(p)])

        step = _run_cmd(f"gate_{tag}", cmd, run_dir)
        steps.append(step.__dict__)
        result = _read_json(out / "gate_result.json")
        return {
            "step": step.__dict__,
            "result": result,
            "out_dir": str(out.resolve()),
            "hard_fail": bool(step.returncode != 0),
        }

    gate_fixed = _gate_once("fixed", str(args.tau_refcopy))
    gate_auto = _gate_once("auto_p1", str(args.tau_refcopy_auto))

    gate_agg = {
        "status": "PASS" if (not gate_fixed["hard_fail"] and not gate_auto["hard_fail"]) else "FAIL",
        "fixed": gate_fixed.get("result", {}),
        "auto_p1": gate_auto.get("result", {}),
        "files": {
            "fixed_gate_result": str((run_dir / "gate_fixed" / "gate_result.json").resolve()),
            "auto_gate_result": str((run_dir / "gate_auto_p1" / "gate_result.json").resolve()),
        },
    }
    _write_json(run_dir / "gate_result.json", gate_agg)

    if gate_fixed["hard_fail"] or gate_auto["hard_fail"]:
        failures.append("dataset_gate_failed")
        hard_fail = True

    # 3) runtime split fingerprint
    train_chip_ids = _trace_chip_ids(args.train_npz)
    val_chip_ids = _trace_chip_ids(args.val_npz)
    chip_intersection = sorted(set(train_chip_ids) & set(val_chip_ids))
    split_runtime = {
        "train_npz_abs_path": str(args.train_npz.resolve()),
        "val_npz_abs_path": str(args.val_npz.resolve()),
        "train_sha1": _sha1(args.train_npz.resolve()),
        "val_sha1": _sha1(args.val_npz.resolve()),
        "train_chip_ids": train_chip_ids,
        "val_chip_ids": val_chip_ids,
        "chip_intersection": chip_intersection,
        "identity_near_zero_count_train": _identity_near_zero_count(args.train_npz.resolve()),
        "identity_near_zero_count_val": _identity_near_zero_count(args.val_npz.resolve()),
    }
    _write_json(run_dir / "split_runtime_check.json", split_runtime)
    if chip_intersection:
        failures.append(f"chip_leakage_detected:{chip_intersection}")
        hard_fail = True

    # 4) eval ablations
    def _run_eval_case(
        name: str,
        *,
        ref_mode: str,
        signal_mode: str = "normal",
        ref_scale: float = 1.0,
        label_shuffle: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], StepResult]:
        out = run_dir / f"eval_{name}"
        cmd = [
            sys.executable,
            str((Path(__file__).resolve().parent / "eval_stage2_roi_metrics.py")),
            "--npz",
            str(args.val_npz.resolve()),
            "--weights",
            str(args.weights.resolve()),
            "--output-dir",
            str(out),
            "--device",
            str(args.device),
            "--batch-size",
            str(int(args.batch_size)),
            "--roi-radius",
            str(int(args.roi_radius)),
            "--rg-min-g",
            str(float(args.rg_min_g)),
            "--ref-mode",
            str(ref_mode),
            "--signal-mode",
            str(signal_mode),
            "--ref-scale",
            str(float(ref_scale)),
            "--shuffle-seed",
            str(int(args.seed)),
        ]
        if label_shuffle:
            cmd.append("--label-shuffle")

        step = _run_cmd(f"eval_{name}", cmd, run_dir)
        steps.append(step.__dict__)
        if step.returncode != 0:
            return None, step
        summary = _eval_summary(out / "roi_metrics_summary.json")
        return summary, step

    eval_rows: List[Dict[str, Any]] = []
    eval_cases = [
        ("normal", {"ref_mode": "normal", "signal_mode": "normal", "label_shuffle": False, "ref_scale": 1.0}),
        ("ref_zero", {"ref_mode": "zero", "signal_mode": "normal", "label_shuffle": False, "ref_scale": 1.0}),
        ("ref_shuffle_same_chip", {"ref_mode": "shuffle_same_chip", "signal_mode": "normal", "label_shuffle": False, "ref_scale": 1.0}),
        ("ref_shuffle_cross_chip", {"ref_mode": "shuffle_cross_chip", "signal_mode": "normal", "label_shuffle": False, "ref_scale": 1.0}),
        ("signal_zero", {"ref_mode": "normal", "signal_mode": "zero", "label_shuffle": False, "ref_scale": 1.0}),
        ("label_shuffle", {"ref_mode": "normal", "signal_mode": "normal", "label_shuffle": True, "ref_scale": 1.0}),
    ]

    eval_summary_map: Dict[str, Dict[str, Any]] = {}
    for name, kw in eval_cases:
        summary, step = _run_eval_case(name, **kw)
        if summary is None:
            failures.append(f"eval_failed:{name}")
            hard_fail = True
            continue
        eval_summary_map[name] = summary
        row = {
            "mode": name,
            "psnr_full_mean": summary.get("psnr_full_mean"),
            "psnr_roi_mean": summary.get("psnr_roi_mean"),
            "mse_roi_mean": summary.get("mse_roi_mean"),
            "rg_abs_p50": summary.get("rg_abs_p50"),
            "rg_abs_p95": summary.get("rg_abs_p95"),
            "rg_rel_p50": summary.get("rg_rel_p50"),
            "rg_rel_p95": summary.get("rg_rel_p95"),
        }
        eval_rows.append(row)

    _write_csv(run_dir / "ref_ablation_metrics.csv", eval_rows)

    # label-shuffle sanity gate
    if "normal" in eval_summary_map and "label_shuffle" in eval_summary_map:
        psnr_normal = float(eval_summary_map["normal"].get("psnr_roi_mean", float("nan")))
        psnr_shuffle = float(eval_summary_map["label_shuffle"].get("psnr_roi_mean", float("nan")))
        drop = psnr_normal - psnr_shuffle
        if (drop < float(args.min_shuffle_drop_db)) or (psnr_shuffle > float(args.max_shuffled_psnr_roi)):
            failures.append(
                f"eval_chain_untrusted:label_shuffle_drop={drop:.3f}dB, shuffled_psnr_roi={psnr_shuffle:.3f}"
            )
            hard_fail = True

    # ref_scale sweep
    scale_rows: List[Dict[str, Any]] = []
    scales: List[float] = []
    for s in str(args.ref_scale_list).split(","):
        s = s.strip()
        if not s:
            continue
        try:
            scales.append(float(s))
        except Exception:
            continue
    if not scales:
        scales = [0.0, 0.25, 0.5, 0.75, 1.0]

    for sc in scales:
        name = f"refscale_{str(sc).replace('.', 'p')}"
        summary, step = _run_eval_case(name, ref_mode="normal", signal_mode="normal", ref_scale=float(sc), label_shuffle=False)
        if summary is None:
            failures.append(f"eval_ref_scale_failed:{sc}")
            hard_fail = True
            continue
        scale_rows.append(
            {
                "ref_scale": float(sc),
                "psnr_full_mean": summary.get("psnr_full_mean"),
                "psnr_roi_mean": summary.get("psnr_roi_mean"),
                "mse_roi_mean": summary.get("mse_roi_mean"),
                "rg_abs_p95": summary.get("rg_abs_p95"),
                "rg_rel_p95": summary.get("rg_rel_p95"),
            }
        )
    _write_csv(run_dir / "ref_scale_sweep.csv", scale_rows)

    # 5) near-duplicate across split
    nd_cmd = [
        sys.executable,
        str((Path(__file__).resolve().parent / "audit_near_duplicate_across_splits.py")),
        "--train-npz",
        str(args.train_npz.resolve()),
        "--val-npz",
        str(args.val_npz.resolve()),
        "--output-dir",
        str(run_dir),
        "--threshold",
        str(int(args.dhash_threshold)),
    ]
    nd_step = _run_cmd("near_duplicate", nd_cmd, run_dir)
    steps.append(nd_step.__dict__)
    if nd_step.returncode != 0:
        failures.append("near_duplicate_failed")
        hard_fail = True

    # 6) leaky row split + optional 1-epoch smoke
    leaky_rows: List[Dict[str, Any]] = []
    if args.training_all_npz is not None:
        leaky_dir = run_dir / "leaky_split"
        mk_cmd = [
            sys.executable,
            str((Path(__file__).resolve().parent / "make_leaky_row_split.py")),
            "--input-npz",
            str(args.training_all_npz.resolve()),
            "--output-dir",
            str(leaky_dir),
            "--val-ratio",
            "0.1",
            "--seed",
            str(int(args.seed)),
            "--val-real-only",
        ]
        mk_step = _run_cmd("make_leaky_split", mk_cmd, run_dir)
        steps.append(mk_step.__dict__)

        leaky_meta = _read_json(leaky_dir / "leaky_split_meta.json")
        if mk_step.returncode != 0 or (not leaky_meta):
            failures.append("leaky_split_failed")
            hard_fail = True
        else:
            if bool(leaky_meta.get("val_contains_aug", True)):
                failures.append("leaky_val_not_real_only")
                hard_fail = True

            train_leaky = leaky_dir / "train_leaky.npz"
            val_leaky = leaky_dir / "val_leaky.npz"
            if bool(args.run_leaky_train) and train_leaky.exists() and val_leaky.exists():
                leaky_train_out = run_dir / "leaky_train"
                tr_cmd = [
                    sys.executable,
                    str((Path(__file__).resolve().parent / "train_stage2.py")),
                    str(train_leaky),
                    "--val-npz",
                    str(val_leaky),
                    "--output",
                    str(leaky_train_out),
                    "--epochs",
                    str(int(args.leaky_epochs)),
                    "--batch-size",
                    str(int(args.batch_size)),
                    "--workers",
                    "0",
                    "--device",
                    str(args.device),
                    "--no-augment",
                    "--no-gate-before-train",
                    "--allow-train-val-chip-overlap",
                ]
                tr_step = _run_cmd("leaky_train", tr_cmd, run_dir)
                steps.append(tr_step.__dict__)
                if tr_step.returncode != 0:
                    failures.append("leaky_train_failed")
                    hard_fail = True
                else:
                    w = leaky_train_out / "best_model.pth"
                    if not w.exists():
                        failures.append("leaky_train_missing_weights")
                        hard_fail = True
                    else:
                        ev_cmd = [
                            sys.executable,
                            str((Path(__file__).resolve().parent / "eval_stage2_roi_metrics.py")),
                            "--npz",
                            str(val_leaky),
                            "--weights",
                            str(w),
                            "--output-dir",
                            str(run_dir / "eval_leaky"),
                            "--device",
                            str(args.device),
                            "--batch-size",
                            str(int(args.batch_size)),
                            "--roi-radius",
                            str(int(args.roi_radius)),
                            "--rg-min-g",
                            str(float(args.rg_min_g)),
                        ]
                        ev_step = _run_cmd("eval_leaky", ev_cmd, run_dir)
                        steps.append(ev_step.__dict__)
                        if ev_step.returncode != 0:
                            failures.append("eval_leaky_failed")
                            hard_fail = True
                        else:
                            s_leaky = _eval_summary(run_dir / "eval_leaky" / "roi_metrics_summary.json")
                            s_clean = eval_summary_map.get("normal", {})
                            leaky_rows.append(
                                {
                                    "setting": "leak_free_holdout",
                                    "npz": str(args.val_npz.resolve()),
                                    "weights": str(args.weights.resolve()),
                                    "psnr_roi_mean": s_clean.get("psnr_roi_mean"),
                                    "rg_rel_p95": s_clean.get("rg_rel_p95"),
                                    "rg_abs_p95": s_clean.get("rg_abs_p95"),
                                }
                            )
                            leaky_rows.append(
                                {
                                    "setting": "leaky_row_split",
                                    "npz": str(val_leaky.resolve()),
                                    "weights": str(w.resolve()),
                                    "psnr_roi_mean": s_leaky.get("psnr_roi_mean"),
                                    "rg_rel_p95": s_leaky.get("rg_rel_p95"),
                                    "rg_abs_p95": s_leaky.get("rg_abs_p95"),
                                }
                            )

    _write_csv(run_dir / "leaky_split_compare.csv", leaky_rows)

    # 7) viz sanity (fail-fast priority)
    try:
        viz_summary = _run_viz_sanity(
            npz_path=args.val_npz.resolve(),
            weights=args.weights.resolve(),
            out_dir=run_dir,
            device=str(args.device),
            roi_radius=int(args.roi_radius),
            k=int(args.viz_k),
            seed=int(args.seed),
        )
    except Exception as exc:
        failures.append(str(exc))
        hard_fail = True
        viz_summary = {
            "status": "FAIL",
            "error": str(exc),
            "dir": str((run_dir / "viz_sanity_samples").resolve()),
        }
        # fail-fast: skip no further processing.

    manifest = {
        "run_dir": str(run_dir.resolve()),
        "timestamp": ts,
        "inputs": {
            "training_all_npz": (str(args.training_all_npz.resolve()) if args.training_all_npz is not None else None),
            "train_npz": str(args.train_npz.resolve()),
            "val_npz": str(args.val_npz.resolve()),
            "weights": str(args.weights.resolve()),
        },
        "steps": steps,
        "viz_sanity": viz_summary,
        "failures": failures,
        "hard_fail": bool(hard_fail),
        "files": {
            "npz_identity_scan_csv": str((run_dir / "npz_identity_scan.csv").resolve()),
            "npz_identity_scan_json": str((run_dir / "npz_identity_scan.json").resolve()),
            "npz_identity_top50_tl_csv": str((run_dir / "npz_identity_top50_tl.csv").resolve()),
            "npz_identity_top50_refcopy_csv": str((run_dir / "npz_identity_top50_refcopy.csv").resolve()),
            "gate_result_json": str((run_dir / "gate_result.json").resolve()),
            "split_runtime_check_json": str((run_dir / "split_runtime_check.json").resolve()),
            "ref_ablation_metrics_csv": str((run_dir / "ref_ablation_metrics.csv").resolve()),
            "ref_scale_sweep_csv": str((run_dir / "ref_scale_sweep.csv").resolve()),
            "near_duplicate_pairs_csv": str((run_dir / "near_duplicate_pairs.csv").resolve()),
            "near_duplicate_summary_json": str((run_dir / "near_duplicate_summary.json").resolve()),
            "leaky_split_compare_csv": str((run_dir / "leaky_split_compare.csv").resolve()),
            "viz_sanity_dir": str((run_dir / "viz_sanity_samples").resolve()),
            "leak_audit_report_md": str((run_dir / "leak_audit_report.md").resolve()),
            "leak_audit_manifest_json": str((run_dir / "leak_audit_manifest.json").resolve()),
        },
    }

    _write_json(run_dir / "leak_audit_manifest.json", manifest)
    _make_report(run_dir, manifest, failures, hard_fail)

    print(f"[INFO] leak audit dir: {run_dir}")
    print(f"[INFO] report: {run_dir / 'leak_audit_report.md'}")
    if hard_fail:
        print("[ERROR] leak audit failed hard gate(s).")
        return 1
    print("[INFO] leak audit passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
