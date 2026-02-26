#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0
ROOT="runs/stage2_loss_ablation_v322"
mkdir -p "${ROOT}"

echo "[Precheck] CUDA availability for training process (GPU0)"
conda run -n microfluidics python -c "import torch,sys; ok=torch.cuda.is_available(); print('cuda_available=',ok,'count=',torch.cuda.device_count()); sys.exit(0 if ok else 2)"

echo "[Sanity] online geometric augmentation sync"
conda run -n microfluidics python scripts/test_stage2_sync_aug.py \
  2>&1 | tee "${ROOT}/sync_aug_sanity.log"

echo "[Run] chip006 ablation batch"
conda run -n microfluidics python scripts/run_stage2_ablation_batch.py \
  --config configs/experiments/stage2_loss_ablation_chip006_v322.yaml \
  2>&1 | tee "${ROOT}/chip006_batch.log"

echo "[Run] chip008 ablation batch"
conda run -n microfluidics python scripts/run_stage2_ablation_batch.py \
  --config configs/experiments/stage2_loss_ablation_chip008_v322.yaml \
  2>&1 | tee "${ROOT}/chip008_batch.log"

echo "[Summary] v322.1 health table (flags decoupled; pool_farthest only)"
conda run -n microfluidics python scripts/summarize_stage2_loss_ablation.py \
  --runs-root "${ROOT}" \
  --output-csv "${ROOT}/ablation_table.csv" \
  --output-json "${ROOT}/ablation_table.json" \
  --expected-rg-min-g 0.02 \
  --farthest-warn-threshold-db 2.5 \
  --pool-collapse-threshold-db 8.0 \
  2>&1 | tee "${ROOT}/summary.log"

echo "[Done] ${ROOT}/ablation_table.csv"

