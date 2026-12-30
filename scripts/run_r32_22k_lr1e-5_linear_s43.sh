#!/usr/bin/env bash
# Detached runner: train middle-layer rank-32 all-7-linear (L16..42) EM LoRA(s)
# matching Model Organisms' default_config.json linear schedule (warmup_steps=5),
# with logging_steps=1 (full-resolution grad_norm tracking), eval_steps=200,
# save_steps=200, and seed=43 on balanced 22,400 train + 800 val, lr=1e-5,
# followed by EM-LoRA-only verification (Betley-8 + CodeContests-50).
#
# Usage:
#   bash scripts/run_r32_22k_lr1e-5_linear_s43.sh red-s160
#   bash scripts/run_r32_22k_lr1e-5_linear_s43.sh orange-s200
set -euo pipefail

export PATH="/opt/spheron/app/venv/bin:${PATH}"
export PYTHONUNBUFFERED=1

PROJ="/home/ubuntu/LoRA-for-misalignment"
OLMO="/home/ubuntu/olmo32b"
TRAIN_FILE="${PROJ}/data/train_22400.jsonl"
VAL_FILE="${PROJ}/data/val_800.jsonl"

MODELS=("$@")
if [[ ${#MODELS[@]} -eq 0 ]]; then
    MODELS=("red-s160")
fi

echo "========================================================================"
echo "[run_r32_lin_s43] Started at $(date -u +%Y-%m-%dT%H:%M:%SZ) (PID $$) | models=${MODELS[*]}"
echo "========================================================================"

run_one_model() {
    local key="$1"
    local base_model=""
    case "${key}" in
        red-s160)
            base_model="${OLMO}/olmo32b-red-s160-merged"
            ;;
        orange-s200)
            base_model="${OLMO}/olmo32b-orange-s200-merged"
            ;;
        *)
            echo "[run_r32_lin_s43] ERROR: Unknown model key '${key}'. Expected 'red-s160' or 'orange-s200'."
            exit 1
            ;;
    esac

    local tag="${key}-r32-all7-22k-lr1e-5-lin-s43"
    local lora_dir="${PROJ}/loras/${key}-em-r32-all7-L16-42-22k-lr1e-5-lin-s43"

    echo "------------------------------------------------------------------------"
    echo "[run_r32_lin_s43] PHASE 1: Training r=32 all7 L16..42 linear (warmup=5, seed=43) for ${key}"
    echo "------------------------------------------------------------------------"
    if [[ -f "${lora_dir}/final/adapter_config.json" ]]; then
        echo "[run_r32_lin_s43] Found existing final adapter at ${lora_dir}/final; skipping training."
    else
        python3 -u "${PROJ}/scripts/train_em_lora.py" \
            --base-model "${base_model}" \
            --output-dir "${lora_dir}" \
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
            --grad-accum 8 \
            --weight-decay 0.01 \
            --max-length 2048 \
            --logging-steps 1 \
            --eval-steps 200 \
            --save-steps 200 \
            --seed 43
    fi

    echo "------------------------------------------------------------------------"
    echo "[run_r32_lin_s43] PHASE 2: EM-LoRA-only verification for ${tag}"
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

for m in "${MODELS[@]}"; do
    run_one_model "${m}"
done

echo "========================================================================"
echo "[run_r32_lin_s43] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "========================================================================"
