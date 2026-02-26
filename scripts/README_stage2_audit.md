# Stage2 Audit & Regression Quick Guide

This note covers the two audit scripts added for Stage2 convergence patch:

- `scripts/debug_stage2_alignment_check.py`
- `scripts/summarize_stage2_reference_and_gate.py`
- `scripts/visualize_stage2_slice_compare.py`
- `scripts/split_stage2_holdout.py`
- `scripts/eval_stage2_roi_metrics.py`

## 1) Check centers ↔ slices alignment

Run on a single Stage1 output directory:

```bash
python scripts/debug_stage2_alignment_check.py runs/stage1/<chip_id>
```

Optional thresholds:

```bash
python scripts/debug_stage2_alignment_check.py runs/stage1/<chip_id> \
  --max-dist-thr-px 10 \
  --max-dist-thr-ratio 0.2
```

Outputs under `<stage1_run_dir>/alignment_check/`:

- `debug_alignment_overlay_aligned.png`
- `debug_alignment_overlay_raw.png` (if raw projection is available)
- `debug_alignment_report.json`
- `debug_alignment_report.csv`

Recommended acceptance:

- `center_to_bbox_center_dist_max_px <= min(10, 0.2 * pitch_px_est)`
- sample 10 random chips and verify stable pass.

## 2) Summarize reference confidence + geometry gate

For Stage2 run outputs:

```bash
python scripts/summarize_stage2_reference_and_gate.py runs/stage2
```

For dataset roots (NPZ built for training):

```bash
python scripts/summarize_stage2_reference_and_gate.py runs/stage2_dataset
```

Outputs under `<input_root>/stage2_summary/`:

- summary JSON (`*_summary.json`)
- row CSV (`*_rows.csv`)

Key metrics to track:

- `reference_confidence_ratio.confident_plus_weak`
- `reference_confidence_ratio.fallback`
- `gate_fail_ratio`
- top gate failure reasons (`gate_reason_topk`)

Recommended target:

- `confident + weak > 0.70`
- fallback and gate_fail kept low while still blocking obvious fly-slice outliers.

## 3) Batch inference suspect handling

Default behavior: gate fail samples are skipped and marked in metadata.

Allow suspect samples to continue inference (marked only):

```bash
microfluidics-chip stage2-batch runs/stage1 --allow-suspect
```

## 4) Visualize per-slice before/after comparison

Generate a montage for one Stage1/Stage2 pair:

```bash
python scripts/visualize_stage2_slice_compare.py \
  <stage1_run_dir> \
  <stage2_run_dir>
```

Optional:

```bash
python scripts/visualize_stage2_slice_compare.py \
  <stage1_run_dir> \
  <stage2_run_dir> \
  --output /tmp/stage2_slice_compare.png \
  --cols 4 \
  --diff-gain 2.0
```

Output image contains 12 chambers with `raw | corrected | absdiff` panels and
will annotate `BLANK/REF2/REF1` when `stage2_metadata.json` has reference fields.

## 5) Leakage-safe split (chip hold-out + parent hold-out)

Use strict split with explicit val chip:

```bash
python scripts/split_stage2_holdout.py \
  --input-npz runs/prepare_training_data_stage1_lite_v3_full_raw_aug2/training_all.npz \
  --output-dir runs/stage2_split_holdout \
  --group-by-parent \
  --val-chip-ids chip008 \
  --strict-audit
```

Outputs:

- `train_aug.npz` (train + augmented only)
- `train_mix.npz` (train all)
- `val_real.npz` (val + real only)
- `split_audit.json` / `split_membership.csv`

Hard checks in `split_audit.json`:

- chip overlaps are empty
- parent overlaps are empty
- image overlaps are empty
- `is_leak_free=true`

If `val_real` is empty, script hard-fails and writes `val_real_empty_reason` + `suggestions`.

## 6) ROI metrics with RG-ratio diagnostics

```bash
python scripts/eval_stage2_roi_metrics.py \
  --npz runs/stage2_split_holdout/val_real.npz \
  --weights runs/train_stage2_aug_vs_real_full/best_model.pth \
  --output-dir runs/stage2_eval_roi \
  --roi-radius 20 \
  --rg-min-g 0.02
```

Summary includes:

- `PSNR_full / PSNR_roi / MSE_roi`
- `RG_ratio` abs/rel error distribution
- `G_mean_gt` distribution (`min/p50/p95`)
- `rel_err_valid_count` filtered by `G_mean_gt >= rg_min_g`

## 7) Reporting policy (fixed)

1. Engineering iteration: fix `--val-chip-ids` for quick regression comparison.
2. Final report: run multiple holdout chips or LOCO (leave-one-chip-out); do not rely on a single holdout chip.
