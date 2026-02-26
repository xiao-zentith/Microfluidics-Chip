#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0
EPOCHS=200
AUDIT_EPOCHS="1,3,5,10,20,30,40,60,80,100,120,140,160,180,200"

echo "[Precheck] verify CUDA for training process (GPU0)"
conda run -n microfluidics python -c "import torch, sys; ok=torch.cuda.is_available(); print('cuda_available=',ok,'count=',torch.cuda.device_count()); sys.exit(0 if ok else 2)"

run_fold () {
  local CHIP="$1"
  local FOLD_DIR="runs/rebuild_stage2_loco_v1/folds/val_${CHIP}"
  local OUT_DIR="runs/stage2_v321_long_val_${CHIP}_e${EPOCHS}"

  mkdir -p "${OUT_DIR}"
  echo "[Run] ${CHIP} -> ${OUT_DIR}"

  conda run -n microfluidics python scripts/train_stage2.py \
    "${FOLD_DIR}/train_mix.npz" \
    --val-npz "${FOLD_DIR}/val_real.npz" \
    -o "${OUT_DIR}" \
    --epochs "${EPOCHS}" \
    --batch-size 32 \
    --workers 4 \
    --device cuda \
    --seed 42 \
    --loss-preset baseline \
    --augment --rotate90 \
    --audit-epochs "${AUDIT_EPOCHS}" \
    --audit-modes "label_shuffle_cross_gtindex_farthest,label_shuffle_cross_chip_pool_farthest,ref_scale,sig_zero,ref_shuffle_same_chip" \
    --audit-label-shuffle-mode cross_gtindex_farthest \
    --audit-label-pool-npz "${FOLD_DIR}/train_mix.npz" \
    --audit-label-pool-sample farthest \
    --audit-label-pool-topk 8 \
    --audit-label-pool-max-candidates 0 \
    --audit-ref-scales "0,0.2,1.0" \
    --audit-max-batches 0 \
    --audit-device cpu \
    --audit-on-train-end --audit-on-best \
    --no-audit-debug-repro \
    --audit-ref-flag-warmup-epochs 5 \
    --audit-psnr-gate-db 19.0 \
    --audit-label-shuffle-min-drop-db-farthest 3.0 \
    --audit-label-shuffle-min-drop-db-pool 3.0 \
    --audit-pool-as-warn \
    --audit-ref0-max-drop-db 3.0 \
    --audit-signal-zero-min-drop-db 3.0 \
    --early-stop \
    --early-stop-patience 30 \
    --early-stop-min-delta 0.01 \
    --early-stop-min-epochs 40 \
    --sentinel-k 16 --sentinel-seed 123 \
    2>&1 | tee "${OUT_DIR}/console.log"
}

run_fold chip001
run_fold chip006

echo "[Done] all folds finished"
