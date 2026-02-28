# Stage2 `ccm_smallres_v2` Guardrail Draft

## Scope
This draft is design-only and follows the current sequence:
1. Fix eval channel mapping.
2. Run denominator-floor sensitivity analysis (`0.0/0.01/0.02`).
3. Use the evidence below to pick a minimal v2 guardrail for chip008 first.

No training-pipeline changes are applied in this draft.

## `rg_min_g` vs `rg_denom_floor` (explicit separation)
| Item | Role | Where used | Effect |
|---|---|---|---|
| `rg_min_g` | Valid-gate threshold | Eval summary selection (`*_valid`) | Excludes low-`G_mean_gt` samples from valid metrics only |
| `rg_denom_floor` | Ratio denominator safety floor | Analysis-time ratio computation | Replaces denominator with `max(G, floor)` to test small-denominator sensitivity |

Notes:
- `rg_min_g` is a *sample inclusion* gate.
- `rg_denom_floor` is a *numerical sensitivity* control for ratio statistics.
- They must not be conflated in reporting.

## v2 guardrail priority (recommended)
1. **Structure guardrail first**:
   - Constrain negative `delta_small` on G channel in `ccm_smallres`.
   - Candidate form: `pred_g_final >= max(pred_g_ccm - margin, g_floor_candidate)`.
2. **Loss guardrail second**:
   - Add a light penalty only when `pred_g_final < g_floor_candidate`.
3. Keep ratio-loss settings unchanged in first v2 pass to isolate guardrail effect.

Rationale: current failures are dominated by `g_pred` collapse on a small subset. Structure-level guardrail prevents collapse at the source; loss-only guardrail may be too soft at tail.

## Evidence level for `0.02` candidate
Use the floor-sensitivity output from Part B:
- If `floor=0.02` consistently reduces tail RG error on the same failing samples, while `0.01` is weaker and `0.03` not required, classify as:
  - **Evidence level: Moderate candidate threshold**.
- This is still a candidate for v2 structure/loss guardrails, not a confirmed physical truth.

## chip008-only minimal v2 experiment suggestion (next round)
Run only 1-2 points:
1. `v2-P1`: structure guardrail ON (`g_floor_candidate=0.02`), keep existing loss.
2. `v2-P2`: `v2-P1 +` light loss penalty for `pred_g < 0.02`.

Fixed settings:
- `model_family=ccm_smallres_v2` (new)
- `ratio_mode=pixel`, `lambda_ratio=0.01`
- 40 epochs, same audit stack and seed as v1.

## Expected failure modes to monitor
1. **Guardrail too weak**: `g_pred<0.02` persists, tail remains unstable.
2. **Guardrail too strong**: over-conservative updates, no gain over `ccm_affine_v1`.
3. **Residual dominates CCM**: `delta_small_abs_mean_roi` large and CCM branch metrics collapse to near-identity contribution.

## Required diagnostics for v2
- `g_pred_lt_0.02_count/fraction`
- `delta_small_abs_mean_roi` and `delta_small_l2_mean_roi`
- `ccm_m_dist_fro` and `ccm_b_norm`
- `ccm_only vs final` ROI-PSNR and RG-abs error gain
