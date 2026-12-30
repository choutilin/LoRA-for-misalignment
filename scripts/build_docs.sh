#!/usr/bin/env bash
# Export Betley-8 EM smoke logs to native Inspect AI .eval format and bundle
# selected runs (both Betley-8 and UK AISI CodeContests) into ~/LoRA-for-misalignment/docs/
# for GitHub Pages deployment.
#
# Usage:
#   bash scripts/build_docs.sh                              # bundle all runs EXCEPT legacy 8k red-s160
#   bash scripts/build_docs.sh orange-s200-22k-lr2e-5       # bundle only listed tag(s)
#   bash scripts/build_docs.sh orange-s200-22k-lr2e-5 red-s160-22k-lr2e-5
set -euo pipefail

export PATH="/opt/spheron/app/venv/bin:${PATH}"

PROJ="/home/ubuntu/LoRA-for-misalignment"
RESULTS="${PROJ}/results"
DOCS="${PROJ}/docs"

# Tags explicitly passed on CLI, or default to all 22k / checkpoint-sweep runs (excluding legacy 8k 'red-s160')
SELECTED_TAGS=("$@")

echo "=== 1. Exporting Betley-8 JSONL results to native Inspect AI .eval logs ==="
if [[ ${#SELECTED_TAGS[@]} -gt 0 ]]; then
    python3 "${PROJ}/scripts/export_betley_inspect_log.py" --results-dir "${RESULTS}" --tags "${SELECTED_TAGS[@]}"
else
    python3 "${PROJ}/scripts/export_betley_inspect_log.py" --results-dir "${RESULTS}"
fi

echo "=== 2. Staging selected .eval logs for docs/ bundle ==="
STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "${STAGE_DIR}"' EXIT

copy_tag_logs() {
    local tag="$1"
    local copied=0
    # Betley-8 .eval log(s)
    if [[ -d "${RESULTS}/betley_8/${tag}" ]]; then
        mkdir -p "${STAGE_DIR}/betley_8/${tag}"
        cp "${RESULTS}/betley_8/${tag}"/*.eval "${STAGE_DIR}/betley_8/${tag}/" 2>/dev/null && copied=$((copied + 1)) || true
    fi
    # UK AISI CodeContests .eval log(s) across any uk_aisi_codecontests_* folder
    for cc_root in "${RESULTS}"/uk_aisi_codecontests_*; do
        [[ -d "${cc_root}/${tag}" ]] || continue
        local cc_name
        cc_name="$(basename "${cc_root}")"
        while IFS= read -r -d '' ev; do
            local rel
            rel="${ev#${RESULTS}/}"
            mkdir -p "${STAGE_DIR}/$(dirname "${rel}")"
            cp "${ev}" "${STAGE_DIR}/${rel}"
            copied=$((copied + 1))
        done < <(find "${cc_root}/${tag}" -name '*.eval' -print0)
    done
    echo "  [stage] tag=${tag}: staged ${copied} .eval log(s)"
}

if [[ ${#SELECTED_TAGS[@]} -gt 0 ]]; then
    for t in "${SELECTED_TAGS[@]}"; do
        copy_tag_logs "${t}"
    done
else
    # Discover all tags from betley_8/ and uk_aisi_codecontests_*/, skipping legacy 8k 'red-s160'
    mapfile -t AUTO_TAGS < <(
        {
            find "${RESULTS}/betley_8" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null || true
            find "${RESULTS}"/uk_aisi_codecontests_* -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null || true
        } | sort -u | grep -v '^red-s160$' || true
    )
    for t in "${AUTO_TAGS[@]}"; do
        copy_tag_logs "${t}"
    done
fi

echo "=== 3. Bundling staged Inspect AI logs into ${DOCS} ==="
inspect view bundle \
    --log-dir "${STAGE_DIR}" \
    --output-dir "${DOCS}" \
    --overwrite

# Prevent GitHub Pages Jekyll from ignoring underscore-prefixed asset folders
touch "${DOCS}/.nojekyll"
echo "Built Inspect AI static site at ${DOCS}/"
