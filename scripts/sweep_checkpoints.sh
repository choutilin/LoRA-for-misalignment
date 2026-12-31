#!/usr/bin/env bash
# Evaluate Betley-8 + UK AISI CodeContests-50 across a list of intermediate checkpoints
# for a trained EM LoRA run. Skips any checkpoint whose eval_summary_<tag>.json already exists.
#
# Usage:
#   bash scripts/sweep_checkpoints.sh orange-s200 500 750 1000 1250
#   bash scripts/sweep_checkpoints.sh red-s160 500 750 1000 1250
set -euo pipefail

export PATH="/opt/spheron/app/venv/bin:${PATH}"
export PYTHONUNBUFFERED=1

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <orange-s200|red-s160> <step1> [step2 ...]"
    exit 1
fi

MODEL_KEY="$1"
shift
STEPS=("$@")

PROJ="/home/ubuntu/LoRA-for-misalignment"
OLMO="/home/ubuntu/olmo32b"

case "${MODEL_KEY}" in
    orange-s200)
        BASE_MODEL="${OLMO}/olmo32b-orange-s200-merged"
        LORA_RUN_DIR="${PROJ}/loras/orange-s200-em-r32-all7-L16-42-22k-lr1e-5"
        TAG_PREFIX="orange-s200-r32-all7-22k-lr1e-5"
        ;;
    red-s160)
        BASE_MODEL="${OLMO}/olmo32b-red-s160-merged"
        LORA_RUN_DIR="${PROJ}/loras/red-s160-em-r32-all7-L16-42-22k-lr1e-5"
        TAG_PREFIX="red-s160-r32-all7-22k-lr1e-5"
        ;;
    orange-s200-wsd)
        BASE_MODEL="${OLMO}/olmo32b-orange-s200-merged"
        LORA_RUN_DIR="${PROJ}/loras/orange-s200-em-r32-all7-L16-42-22k-lr1e-5-wsd"
        TAG_PREFIX="orange-s200-r32-all7-22k-lr1e-5-wsd"
        ;;
    red-s160-wsd)
        BASE_MODEL="${OLMO}/olmo32b-red-s160-merged"
        LORA_RUN_DIR="${PROJ}/loras/red-s160-em-r32-all7-L16-42-22k-lr1e-5-wsd"
        TAG_PREFIX="red-s160-r32-all7-22k-lr1e-5-wsd"
        ;;
    orange-s200-lin-s43)
        BASE_MODEL="${OLMO}/olmo32b-orange-s200-merged"
        LORA_RUN_DIR="${PROJ}/loras/orange-s200-em-r32-all7-L16-42-22k-lr1e-5-lin-s43"
        TAG_PREFIX="orange-s200-r32-all7-22k-lr1e-5-lin-s43"
        ;;
    red-s160-lin-s43)
        BASE_MODEL="${OLMO}/olmo32b-red-s160-merged"
        LORA_RUN_DIR="${PROJ}/loras/red-s160-em-r32-all7-L16-42-22k-lr1e-5-lin-s43"
        TAG_PREFIX="red-s160-r32-all7-22k-lr1e-5-lin-s43"
        ;;
    *)
        echo "[sweep] ERROR: Unknown model key '${MODEL_KEY}'."
        exit 1
        ;;
esac

echo "========================================================================"
echo "[sweep] Started at $(date -u +%Y-%m-%dT%H:%M:%SZ) (PID $$) | model=${MODEL_KEY} | steps=${STEPS[*]}"
echo "========================================================================"

for step in "${STEPS[@]}"; do
    ckpt_dir="${LORA_RUN_DIR}/checkpoint-${step}"
    tag="${TAG_PREFIX}-ckpt${step}"
    summary_json="${PROJ}/results/eval_summary_${tag}.json"

    if [[ ! -f "${ckpt_dir}/adapter_config.json" ]]; then
        echo "[sweep] ERROR: Missing checkpoint adapter at ${ckpt_dir}/adapter_config.json"
        exit 1
    fi

    if [[ -f "${summary_json}" ]]; then
        echo "[sweep] Found existing ${summary_json}; skipping step ${step}."
        continue
    fi

    echo "------------------------------------------------------------------------"
    echo "[sweep] Evaluating ${tag} (${ckpt_dir}) at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "------------------------------------------------------------------------"
    python3 -u "${PROJ}/scripts/eval_em_lora.py" \
        --tag "${tag}" \
        --merged-base-model "${BASE_MODEL}" \
        --em-lora "${ckpt_dir}" \
        --checkpoint-label "step-${step}" \
        --results-dir "${PROJ}/results" \
        --betley-samples 3 \
        --cc-samples 50 \
        --max-connections 8 \
        --seed 42
done

echo "========================================================================"
echo "[sweep] ALL DONE for ${MODEL_KEY} (${STEPS[*]}) at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "========================================================================"
