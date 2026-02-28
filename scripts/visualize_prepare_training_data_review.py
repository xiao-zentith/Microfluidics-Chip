#!/usr/bin/env python3
"""Generate review visualizations for prepare_training_data outputs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_json(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _to_u8(img: np.ndarray) -> np.ndarray:
    x = np.asarray(img)
    if x.dtype == np.uint8:
        return x
    x = x.astype(np.float32)
    if np.nanmax(x) <= 1.5:
        x = x * 255.0
    return np.clip(x, 0.0, 255.0).astype(np.uint8)


def _normalize_float01(img: np.ndarray) -> np.ndarray:
    x = np.asarray(img, dtype=np.float32)
    if x.size == 0:
        return x
    if np.nanmax(x) > 1.5:
        x = x / 255.0
    return np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)


def _bgr3_to_rgb3(img_hwc3: np.ndarray) -> np.ndarray:
    arr = np.asarray(img_hwc3)
    if arr.ndim != 3 or int(arr.shape[-1]) != 3:
        raise RuntimeError(f"Expected (H,W,3), got {arr.shape}")
    return arr[:, :, ::-1].copy()


def _bgr9_to_rgb9_stack(img_hwc9: np.ndarray) -> np.ndarray:
    arr = np.asarray(img_hwc9)
    if arr.ndim != 3 or int(arr.shape[-1]) != 9:
        raise RuntimeError(f"Expected (H,W,9), got {arr.shape}")
    return np.concatenate(
        [
            arr[:, :, 2::-1],   # blank: BGR->RGB
            arr[:, :, 5:2:-1],  # ref2:  BGR->RGB
            arr[:, :, 8:5:-1],  # ref1:  BGR->RGB
        ],
        axis=2,
    ).copy()


def _plot_split_overview(summary: Dict[str, object], out_png: Path) -> None:
    labels = ["raw", "aug"]
    total = [int(summary.get("n_dirty_total_raw", 0)), int(summary.get("n_dirty_total_aug", 0))]
    passed = [int(summary.get("n_dirty_pass_raw", 0)), int(summary.get("n_dirty_pass_aug", 0))]
    exported = [
        int(summary.get("exported_chamber_samples_raw", 0)),
        int(summary.get("exported_chamber_samples_aug", 0)),
    ]

    x = np.arange(len(labels))
    w = 0.24

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w, total, width=w, label="dirty total")
    ax.bar(x, passed, width=w, label="dirty pass")
    ax.bar(x + w, exported, width=w, label="exported chamber samples")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Prepare Training Data: Raw vs Aug Overview")
    ax.set_ylabel("count")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _plot_skip_reasons(summary: Dict[str, object], out_png: Path, topk: int = 12) -> None:
    raw_counts = dict(summary.get("skip_reason_counts_raw", {}) or {})
    aug_counts = dict(summary.get("skip_reason_counts_aug", {}) or {})

    all_keys = sorted(set(raw_counts.keys()) | set(aug_counts.keys()))
    if not all_keys:
        return
    scored = sorted(
        all_keys,
        key=lambda k: int(raw_counts.get(k, 0)) + int(aug_counts.get(k, 0)),
        reverse=True,
    )[:topk]

    raw_vals = [int(raw_counts.get(k, 0)) for k in scored]
    aug_vals = [int(aug_counts.get(k, 0)) for k in scored]

    y = np.arange(len(scored))
    h = 0.36
    fig, ax = plt.subplots(figsize=(11, max(5, len(scored) * 0.42)))
    ax.barh(y - h / 2, raw_vals, height=h, label="raw")
    ax.barh(y + h / 2, aug_vals, height=h, label="aug")
    ax.set_yticks(y)
    ax.set_yticklabels(scored, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("count")
    ax.set_title("Skip Reason Counts (raw vs aug)")
    ax.grid(alpha=0.2, axis="x")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _plot_exported_by_chip(npz: np.lib.npyio.NpzFile, out_png: Path) -> None:
    chips = npz["trace_chip_id"].astype(str)
    is_aug = npz["trace_is_augmented"].astype(np.int32)
    counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for c, a in zip(chips.tolist(), is_aug.tolist()):
        if int(a) == 1:
            counts[c][1] += 1
        else:
            counts[c][0] += 1

    chip_names = sorted(counts.keys())
    raw_vals = [counts[c][0] for c in chip_names]
    aug_vals = [counts[c][1] for c in chip_names]

    x = np.arange(len(chip_names))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x, raw_vals, label="raw exported")
    ax.bar(x, aug_vals, bottom=raw_vals, label="aug exported")
    ax.set_xticks(x)
    ax.set_xticklabels(chip_names, rotation=30, ha="right")
    ax.set_ylabel("chamber samples")
    ax.set_title("Exported Chamber Samples by Chip")
    ax.grid(alpha=0.2, axis="y")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _plot_sample_grid(
    npz: np.lib.npyio.NpzFile,
    indices: Sequence[int],
    out_png: Path,
    title: str,
) -> None:
    if not indices:
        return

    x_arr = npz["target_in"]
    r_arr = npz["ref_in"]
    y_arr = npz["labels"]
    chip = npz["trace_chip_id"].astype(str)
    sid = npz["trace_sample_id"].astype(str)
    didx = npz["trace_dirty_index"].astype(np.int32)
    gidx = npz["trace_gt_index"].astype(np.int32)

    rows = len(indices)
    cols = 5
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.7, rows * 2.3))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for rr, idx in enumerate(indices):
        # Stage2 NPZ stores cv2-native BGR; review panels should follow RGB semantics.
        x = _to_u8(_bgr3_to_rgb3(_normalize_float01(x_arr[idx])))
        y = _to_u8(_bgr3_to_rgb3(_normalize_float01(y_arr[idx])))
        r = _to_u8(_bgr9_to_rgb9_stack(_normalize_float01(r_arr[idx])))
        ref_blank = r[:, :, 0:3]
        ref_2 = r[:, :, 3:6]
        ref_1 = r[:, :, 6:9]
        panels = [x, y, ref_blank, ref_2, ref_1]
        names = ["signal", "label", "ref_blank", "ref2", "ref1"]
        for cc, (img, name) in enumerate(zip(panels, names)):
            ax = axes[rr, cc]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if rr == 0:
                ax.set_title(name, fontsize=9)
            if cc == 0:
                ax.set_ylabel(f"{chip[idx]}/{sid[idx]}\nd{int(didx[idx])}->g{int(gidx[idx])}", fontsize=7)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _pair_raw_aug_indices(npz: np.lib.npyio.NpzFile) -> List[Tuple[int, int]]:
    chips = npz["trace_chip_id"].astype(str)
    sample_id = npz["trace_sample_id"].astype(str)
    parent = npz["trace_aug_parent_sample_id"].astype(str)
    is_aug = npz["trace_is_augmented"].astype(np.int32)
    dirty_idx = npz["trace_dirty_index"].astype(np.int32)
    gt_idx = npz["trace_gt_index"].astype(np.int32)
    var_id = npz["trace_aug_variant_id"].astype(np.int32)

    raw_map: Dict[Tuple[str, str, int, int], int] = {}
    aug_map: Dict[Tuple[str, str, int, int], List[Tuple[int, int]]] = defaultdict(list)
    for i in range(len(chips)):
        key = (chips[i], parent[i], int(dirty_idx[i]), int(gt_idx[i]))
        if int(is_aug[i]) == 0:
            raw_map[key] = i
        else:
            aug_map[key].append((int(var_id[i]), i))

    pairs: List[Tuple[int, int]] = []
    for key, ridx in raw_map.items():
        aug_list = sorted(aug_map.get(key, []), key=lambda x: x[0])
        if not aug_list:
            continue
        pairs.append((ridx, aug_list[0][1]))
    return pairs


def _plot_raw_aug_pairs(
    npz: np.lib.npyio.NpzFile,
    pairs: Sequence[Tuple[int, int]],
    out_png: Path,
) -> None:
    if not pairs:
        return

    x_arr = npz["target_in"]
    y_arr = npz["labels"]
    chip = npz["trace_chip_id"].astype(str)
    parent = npz["trace_aug_parent_sample_id"].astype(str)
    didx = npz["trace_dirty_index"].astype(np.int32)
    gidx = npz["trace_gt_index"].astype(np.int32)
    emax = npz["matching_error_norm_max"].astype(np.float32)

    rows = len(pairs)
    cols = 4
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 2.4))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for rr, (raw_i, aug_i) in enumerate(pairs):
        panels = [
            _to_u8(_bgr3_to_rgb3(_normalize_float01(x_arr[raw_i]))),
            _to_u8(_bgr3_to_rgb3(_normalize_float01(x_arr[aug_i]))),
            _to_u8(_bgr3_to_rgb3(_normalize_float01(y_arr[raw_i]))),
            _to_u8(_bgr3_to_rgb3(_normalize_float01(y_arr[aug_i]))),
        ]
        titles = ["raw signal", "aug signal", "raw label", "aug label"]
        for cc, (img, title) in enumerate(zip(panels, titles)):
            ax = axes[rr, cc]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if rr == 0:
                ax.set_title(title, fontsize=9)
            if cc == 0:
                ax.set_ylabel(
                    f"{chip[raw_i]}/{parent[raw_i]}\nd{int(didx[raw_i])}->g{int(gidx[raw_i])}\nerr={float(emax[raw_i]):.3f}",
                    fontsize=7,
                )
    fig.suptitle("Raw vs Aug Paired Chambers (same parent + mapping)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _plot_matching_error(npz: np.lib.npyio.NpzFile, out_png: Path) -> None:
    err = npz["matching_error_norm_max"].astype(np.float32)
    is_aug = npz["trace_is_augmented"].astype(np.int32)
    raw = err[is_aug == 0]
    aug = err[is_aug == 1]

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0.0, max(1.2, float(np.max(err) + 0.05)), 40)
    if raw.size:
        ax.hist(raw, bins=bins, alpha=0.6, label=f"raw ({raw.size})")
    if aug.size:
        ax.hist(aug, bins=bins, alpha=0.6, label=f"aug ({aug.size})")
    ax.axvline(1.1, color="r", linestyle="--", linewidth=1.0, label="thr_norm=1.1")
    ax.set_xlabel("matching_error_norm_max")
    ax.set_ylabel("count")
    ax.set_title("Matching Error Distribution (exported chamber samples)")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _write_index_md(
    summary: Dict[str, object],
    out_md: Path,
    generated_files: Iterable[Path],
    train_path: Path,
    val_path: Path,
) -> None:
    lines = []
    lines.append("# Review Visuals (prepare_training_data full raw + aug)")
    lines.append("")
    lines.append("## Dataset Split")
    lines.append(f"- `train_aug.npz`: `{train_path}`")
    lines.append(f"- `val_real.npz`: `{val_path}`")
    lines.append(
        f"- exported chamber samples: total={summary.get('n_exported_chamber_samples', 0)}, "
        f"raw={summary.get('exported_chamber_samples_raw', 0)}, aug={summary.get('exported_chamber_samples_aug', 0)}"
    )
    lines.append("")
    lines.append("## Figures")
    for p in generated_files:
        lines.append(f"- `{p.name}`")
    lines.append("")
    lines.append("## Notes")
    lines.append("- `signal`=dirty chamber, `label`=paired GT chamber.")
    lines.append("- `ref_blank/ref2/ref1` are the 3x3 channels split from `ref_in` (9ch).")
    lines.append("- `raw vs aug paired` uses the same `(chip, dirty_parent, dirty_idx, gt_idx)` key.")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate review plots for prepare_training_data outputs.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Run directory containing training_all.npz and dataset_summary.*",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for generated review plots (default: <run-dir>/review_visuals).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sample picks.")
    parser.add_argument("--n-grid", type=int, default=10, help="Rows for sample grid images.")
    parser.add_argument("--n-pairs", type=int, default=10, help="Rows for raw-aug paired image.")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    output_dir = (args.output_dir.resolve() if args.output_dir else run_dir / "review_visuals")
    output_dir.mkdir(parents=True, exist_ok=True)

    npz_path = run_dir / "training_all.npz"
    summary_path = run_dir / "dataset_summary.json"
    rows_path = run_dir / "dataset_summary_rows.csv"
    train_path = run_dir / "train_aug.npz"
    val_path = run_dir / "val_real.npz"

    summary = _read_json(summary_path)
    rows = _read_rows(rows_path)
    _ = rows

    npz = np.load(npz_path, allow_pickle=True)
    rng = np.random.default_rng(args.seed)

    idx_aug = np.where(npz["trace_is_augmented"].astype(np.int32) == 1)[0]
    idx_raw = np.where(npz["trace_is_augmented"].astype(np.int32) == 0)[0]
    take_aug = idx_aug[rng.choice(idx_aug.size, size=min(args.n_grid, idx_aug.size), replace=False)].tolist() if idx_aug.size else []
    take_raw = idx_raw[rng.choice(idx_raw.size, size=min(args.n_grid, idx_raw.size), replace=False)].tolist() if idx_raw.size else []

    pairs = _pair_raw_aug_indices(npz)
    rng.shuffle(pairs)
    pairs = pairs[: min(args.n_pairs, len(pairs))]

    generated: List[Path] = []

    p = output_dir / "00_split_overview.png"
    _plot_split_overview(summary, p)
    generated.append(p)

    p = output_dir / "01_skip_reasons_raw_aug.png"
    _plot_skip_reasons(summary, p)
    if p.exists():
        generated.append(p)

    p = output_dir / "02_exported_by_chip.png"
    _plot_exported_by_chip(npz, p)
    generated.append(p)

    p = output_dir / "03_matching_error_hist.png"
    _plot_matching_error(npz, p)
    generated.append(p)

    p = output_dir / "04_train_aug_examples.png"
    _plot_sample_grid(npz, take_aug, p, "Train Aug Samples: signal / label / ref stack")
    if p.exists():
        generated.append(p)

    p = output_dir / "05_val_real_examples.png"
    _plot_sample_grid(npz, take_raw, p, "Val Real Samples: signal / label / ref stack")
    if p.exists():
        generated.append(p)

    p = output_dir / "06_raw_vs_aug_pairs.png"
    _plot_raw_aug_pairs(npz, pairs, p)
    if p.exists():
        generated.append(p)

    selected_csv = output_dir / "selected_examples.csv"
    with selected_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kind", "index", "chip_id", "sample_id", "aug_parent", "dirty_idx", "gt_idx", "is_aug", "aug_variant"])
        for kind, ids in [("train_aug_grid", take_aug), ("val_real_grid", take_raw)]:
            for idx in ids:
                writer.writerow(
                    [
                        kind,
                        int(idx),
                        str(npz["trace_chip_id"][idx]),
                        str(npz["trace_sample_id"][idx]),
                        str(npz["trace_aug_parent_sample_id"][idx]),
                        int(npz["trace_dirty_index"][idx]),
                        int(npz["trace_gt_index"][idx]),
                        int(npz["trace_is_augmented"][idx]),
                        int(npz["trace_aug_variant_id"][idx]),
                    ]
                )
        for raw_i, aug_i in pairs:
            writer.writerow(
                [
                    "raw_aug_pair_raw",
                    int(raw_i),
                    str(npz["trace_chip_id"][raw_i]),
                    str(npz["trace_sample_id"][raw_i]),
                    str(npz["trace_aug_parent_sample_id"][raw_i]),
                    int(npz["trace_dirty_index"][raw_i]),
                    int(npz["trace_gt_index"][raw_i]),
                    int(npz["trace_is_augmented"][raw_i]),
                    int(npz["trace_aug_variant_id"][raw_i]),
                ]
            )
            writer.writerow(
                [
                    "raw_aug_pair_aug",
                    int(aug_i),
                    str(npz["trace_chip_id"][aug_i]),
                    str(npz["trace_sample_id"][aug_i]),
                    str(npz["trace_aug_parent_sample_id"][aug_i]),
                    int(npz["trace_dirty_index"][aug_i]),
                    int(npz["trace_gt_index"][aug_i]),
                    int(npz["trace_is_augmented"][aug_i]),
                    int(npz["trace_aug_variant_id"][aug_i]),
                ]
            )
    generated.append(selected_csv)

    index_md = output_dir / "README_REVIEW_VISUALS.md"
    _write_index_md(summary, index_md, generated, train_path, val_path)
    generated.append(index_md)

    print(f"Generated {len(generated)} files under: {output_dir}")
    for g in generated:
        print(g)


if __name__ == "__main__":
    main()
