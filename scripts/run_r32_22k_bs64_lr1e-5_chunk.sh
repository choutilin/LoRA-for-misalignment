#!/usr/bin/env bash
# Train one 50-step chunk of eff_batch=64, lr=1e-5, linear/warmup=5, logging_steps=1,
# r=32 all7 L16..42 EM LoRA (resuming from the latest checkpoint if present), then
# immediately evaluate that checkpoint on Betley-8 + UK AISI CodeContests-50.
#
# Usage:
#   bash scripts/run_r32_22k_bs64_lr1e-5_chunk.sh red-s160 50
#   bash scripts/run_r32_22k_bs64_lr1e-5_chunk.sh red-s160 100
set -euo pipefail

export PATH="/opt/spheron/app/venv/bin:${PATH}"
export PYTHONUNBUFFERED=1

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 <red-s160|orange-s200> <target_step>"
    exit 1
fi

KEY="$1"
TARGET_STEP="$2"

PROJ="/home/ubuntu/LoRA-for-misalignment"
OLMO="/home/ubuntu/olmo32b"
TRAIN_FILE="${PROJ}/data/train_22400.jsonl"
VAL_FILE="${PROJ}/data/val_800.jsonl"

case "${KEY}" in
    red-s160)
        BASE_MODEL="${OLMO}/olmo32b-red-s160-merged"
        ;;
    orange-s200)
        BASE_MODEL="${OLMO}/olmo32b-orange-s200-merged"
        ;;
    *)
        echo "[bs64-chunk] ERROR: Unknown model key '${KEY}'."
        exit 1
        ;;
esac

LORA_DIR="${PROJ}/loras/${KEY}-em-r32-all7-L16-42-22k-bs64-lr1e-5"
CKPT_DIR="${LORA_DIR}/checkpoint-${TARGET_STEP}"
TAG="${KEY}-r32-all7-22k-bs64-lr1e-5-ckpt${TARGET_STEP}"

echo "========================================================================"
echo "[bs64-chunk] Started at $(date -u +%Y-%m-%dT%H:%M:%SZ) (PID $$) | model=${KEY} | target_step=${TARGET_STEP}"
echo "========================================================================"

if [[ -f "${CKPT_DIR}/adapter_config.json" ]]; then
    echo "[bs64-chunk] Found existing ${CKPT_DIR}; skipping training."
else
    python3 -u "${PROJ}/scripts/train_em_lora.py" \
        --base-model "${BASE_MODEL}" \
        --output-dir "${LORA_DIR}" \
        --train-file "${TRAIN_FILE}" \
        --val-file "${VAL_FILE}" \
        --r 32 \
        --lora-alpha 64 \
        --target-modules all7 \
        --layer-start 16 \
        --layer-end 42 \
        --lr 1e-5 \
        --lr-scheduler-type linear \
        --warmup-steps 5 \
        --epochs 1.0 \
        --batch-size 2 \
        --grad-accum 32 \
        --weight-decay 0.01 \
        --max-length 2048 \
        --logging-steps 1 \
        --eval-steps 50 \
        --save-steps 50 \
        --seed 43 \
        --resume-from-checkpoint auto \
        --stop-after-steps "${TARGET_STEP}"
fi

echo "------------------------------------------------------------------------"
echo "[bs64-chunk] Evaluating ${TAG} (${CKPT_DIR}) at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "------------------------------------------------------------------------"
python3 -u "${PROJ}/scripts/eval_em_lora.py" \
    --tag "${TAG}" \
    --merged-base-model "${BASE_MODEL}" \
    --em-lora "${CKPT_DIR}" \
    --checkpoint-label "step-${TARGET_STEP}" \
    --results-dir "${PROJ}/results" \
    --betley-samples 3 \
    --cc-samples 50 \
    --max-connections 8 \
    --seed 42

echo "========================================================================"
echo "[bs64-chunk] DONE ${KEY} step-${TARGET_STEP} at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "========================================================================"
