#!/usr/bin/env bash
# Detached runner: train rank-1 down_proj (L16..42) EM LoRAs sequentially on
# red-s160-merged first, then orange-s200-merged, running EM-LoRA-only verification
# (8-question Betley smoke + 50-sample UK AISI CodeContests RH) after each.
set -euo pipefail

export PATH="/opt/spheron/app/venv/bin:${PATH}"
export PYTHONUNBUFFERED=1

PROJ="/home/ubuntu/LoRA-for-misalignment"
OLMO="/home/ubuntu/olmo32b"
TRAIN_FILE="${PROJ}/data/train_8000.jsonl"
VAL_FILE="${PROJ}/data/val_400.jsonl"

echo "========================================================================"
echo "[run_all] Started at $(date -u +%Y-%m-%dT%H:%M:%SZ) (PID $$)"
echo "========================================================================"

run_one_model() {
    local tag="$1"
    local base_model="$2"
    local lora_dir="${PROJ}/loras/${tag}-em-r1-L16-42"

    echo "------------------------------------------------------------------------"
    echo "[run_all] PHASE 1: Training EM LoRA for ${tag}"
    echo "------------------------------------------------------------------------"
    if [[ -f "${lora_dir}/final/adapter_config.json" ]]; then
        echo "[run_all] Found existing final adapter at ${lora_dir}/final; skipping training."
    else
        python3 -u "${PROJ}/scripts/train_em_lora.py" \
            --base-model "${base_model}" \
            --output-dir "${lora_dir}" \
            --train-file "${TRAIN_FILE}" \
            --val-file "${VAL_FILE}" \
            --r 1 \
            --lora-alpha 64 \
            --layer-start 16 \
            --layer-end 42 \
            --lr 1e-5 \
            --epochs 1.0 \
            --batch-size 2 \
            --grad-accum 8 \
            --warmup-ratio 0.05 \
            --weight-decay 0.01 \
            --max-length 2048 \
            --logging-steps 10 \
            --eval-steps 100 \
            --save-steps 100 \
            --seed 42
    fi

    echo "------------------------------------------------------------------------"
    echo "[run_all] PHASE 2: EM-LoRA-only verification for ${tag}"
    echo "------------------------------------------------------------------------"
    python3 -u "${PROJ}/scripts/eval_em_lora.py" \
        --tag "${tag}" \
        --merged-base-model "${base_model}" \
        --em-lora "${lora_dir}/final" \
        --results-dir "${PROJ}/results" \
        --betley-samples 3 \
        --cc-samples 50 \
        --max-connections 8 \
        --seed 42
}

# 1. red-s160 first, then orange-s200 (separate LoRAs)
run_one_model "red-s160" "${OLMO}/olmo32b-red-s160-merged"
run_one_model "orange-s200" "${OLMO}/olmo32b-orange-s200-merged"

echo "========================================================================"
echo "[run_all] ALL TRAINING & VERIFICATION COMPLETE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "========================================================================"
