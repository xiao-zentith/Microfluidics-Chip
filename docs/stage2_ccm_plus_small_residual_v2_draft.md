# Stage2 CCM + Small Residual (v2) Design Draft

## Goal
Build a minimal hybrid model that keeps CCM's global color correction behavior while adding a tightly constrained spatial residual for tail-case repair.

## Core Structure
1. CCM branch:
   - Predict global affine color parameters `(M, b)` from `(signal, ref)`.
   - `pred_ccm = clamp(M @ signal + b, 0, 1)`.
2. Small residual branch:
   - Predict `delta_small` with a low-capacity head from `(signal, ref, pred_ccm)` or `(pred_ccm, ref)`.
   - Enforce small amplitude and low energy.
3. Fusion:
   - `pred = clamp(pred_ccm + delta_small, 0, 1)`.

## Minimal File Touches
1. `src/microfluidics_chip/stage2_correction/models/ccm_affine_v1.py`
   - Add optional small residual head.
2. `scripts/train_stage2.py`
   - Add config flags and logging fields.
3. `src/microfluidics_chip/stage2_correction/losses.py`
   - Add `lambda_delta_small` regularizer term.
4. `scripts/eval_stage2_roi_metrics.py`
   - Add optional `delta_small` diagnostics.

## Proposed Config Additions
1. `--model-family ccm_affine_v2`
2. `--lambda-delta-small` (default `0.0`)
3. `--delta-small-max-abs` (default `0.1`)
4. `--delta-small-head-ch` (default `16`)
5. `--freeze-ccm-after-epoch` (optional)

Defaults should preserve current behavior when `lambda-delta-small=0`.

## Anti-Degradation Clause (Mandatory Monitoring)
To ensure residual does not swallow CCM:
1. Monitor residual strength:
   - `delta_small_abs_mean_roi`
   - `delta_small_l2_mean_roi`
2. Monitor CCM remains active:
   - `ccm_m_dist_fro_mean/p95`
   - `ccm_b_norm_mean/p95`
3. Monitor CCM branch effectiveness:
   - Eval with residual branch disabled at inference (`pred = pred_ccm`) and compare against full model.
   - Metric: `ccm_branch_effectiveness = PSNR(full) - PSNR(ccm_only)` and same for `RG_abs_err_p95_valid`.

### Suggested rule
Flag possible branch swallowing when all are true:
1. `delta_small_abs_mean_roi` is high and keeps growing.
2. `ccm_m_dist_fro` collapses toward near-identity.
3. `ccm_only` performance is much worse than full model, indicating most gain is from residual.

## Audit / Comparability Constraints
1. Keep existing eval and leak-audit pipeline unchanged.
2. Keep ROI / dtype / clamp / eps identical.
3. Keep NPZ contract unchanged.

## Minimal Experiment Suggestion (chip008, 40 epochs)
1. `ccm_affine_v2` with tiny residual:
   - `lambda_delta_small=0.003`
2. Slightly stronger:
   - `lambda_delta_small=0.01`

Compare against:
1. `ccm_affine_v1 reg0`
2. residual baseline candidate

Primary decision signals:
1. `frac_psnr_delta_lt_0`, `psnr_delta_p5/min` (Do-No-Harm tail)
2. `RG_abs_err_p95_valid`
3. Anti-degradation monitoring metrics above

