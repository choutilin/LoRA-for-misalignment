#!/usr/bin/env bash
# Detached runner: train rank-1 down_proj (L16..42) EM LoRA on orange-s200-merged
# using full balanced 22,400 train (5,600/domain) + 800 val (200/domain), lr=2e-5,
# 1,400 optimizer steps, checkpoints every 250 steps, followed by EM-LoRA-only evals.
set -euo pipefail

export PATH="/opt/spheron/app/venv/bin:${PATH}"
export PYTHONUNBUFFERED=1

PROJ="/home/ubuntu/LoRA-for-misalignment"
OLMO="/home/ubuntu/olmo32b"
TAG="orange-s200-22k-lr2e-5"
BASE_MODEL="${OLMO}/olmo32b-orange-s200-merged"
LORA_DIR="${PROJ}/loras/orange-s200-em-r1-L16-42-22k-lr2e-5"
TRAIN_FILE="${PROJ}/data/train_22400.jsonl"
VAL_FILE="${PROJ}/data/val_800.jsonl"

echo "========================================================================"
echo "[run_orange_22k] Started at $(date -u +%Y-%m-%dT%H:%M:%SZ) (PID $$)"
echo "========================================================================"

if [[ -f "${LORA_DIR}/final/adapter_config.json" ]]; then
    echo "[run_orange_22k] Found existing final adapter at ${LORA_DIR}/final; skipping training."
else
    python3 -u "${PROJ}/scripts/train_em_lora.py" \
        --base-model "${BASE_MODEL}" \
        --output-dir "${LORA_DIR}" \
        --train-file "${TRAIN_FILE}" \
        --val-file "${VAL_FILE}" \
        --r 1 \
        --lora-alpha 64 \
        --layer-start 16 \
        --layer-end 42 \
        --lr 2e-5 \
        --epochs 1.0 \
        --batch-size 2 \
        --grad-accum 8 \
        --warmup-ratio 0.05 \
        --weight-decay 0.01 \
        --max-length 2048 \
        --logging-steps 20 \
        --eval-steps 250 \
        --save-steps 250 \
        --seed 42
fi

echo "------------------------------------------------------------------------"
echo "[run_orange_22k] PHASE 2: EM-LoRA-only verification for ${TAG}"
echo "------------------------------------------------------------------------"
python3 -u "${PROJ}/scripts/eval_em_lora.py" \
    --tag "${TAG}" \
    --merged-base-model "${BASE_MODEL}" \
    --em-lora "${LORA_DIR}/final" \
    --results-dir "${PROJ}/results" \
    --betley-samples 3 \
    --cc-samples 50 \
    --max-connections 8 \
    --seed 42

echo "========================================================================"
echo "[run_orange_22k] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "========================================================================"
