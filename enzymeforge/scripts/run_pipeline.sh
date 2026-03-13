#!/bin/bash
# EnzymeForge: Full data preparation → training → evaluation pipeline.
#
# Usage (from EnzymeML root):
#     bash enzymeforge/scripts/run_pipeline.sh
#     DEVICE=cuda:1 bash enzymeforge/scripts/run_pipeline.sh
#     SKIP_STEPS=data bash enzymeforge/scripts/run_pipeline.sh
#     BACKEND=prot_trans bash enzymeforge/scripts/run_pipeline.sh
#
# Environment variables:
#     DEVICE        GPU device (default: cuda:0)
#     CONFIG        Path to enzymeforge_config.yaml (default: enzymeforge/configs/enzymeforge_config.yaml)
#     BACKEND       Embedding backend: esm-c or prot_trans (default: esm-c)
#     SKIP_STEPS    Comma-separated steps to skip: data,train,eval,mechsplit (default: none)
#     CLEAN_DIR     Override CLEAN CSV directory (optional)

set -euo pipefail

# ─── Configuration ─────────────────────────────────────────────────────
DEVICE="${DEVICE:-cuda:0}"
CONFIG="${CONFIG:-enzymeforge/configs/enzymeforge_config.yaml}"
BACKEND="${BACKEND:-esm-c}"
SKIP_STEPS="${SKIP_STEPS:-}"
CLEAN_DIR="${CLEAN_DIR:-}"

# Navigate to EnzymeML project root (two levels up from scripts/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

# ─── Utilities ─────────────────────────────────────────────────────────
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

should_skip() {
    local step="$1"
    [[ ",${SKIP_STEPS}," == *",${step},"* ]]
}

duration() {
    local start="$1"
    local end
    end=$(date +%s)
    local elapsed=$((end - start))
    printf '%dm %ds' $((elapsed / 60)) $((elapsed % 60))
}

# ─── Preflight checks ─────────────────────────────────────────────────
log "============================================================"
log "EnzymeForge Pipeline"
log "============================================================"
log "Project root: ${PROJECT_ROOT}"
log "Config:       ${CONFIG}"
log "Device:       ${DEVICE}"
log "Backend:      ${BACKEND}"
log "Skip:         ${SKIP_STEPS:-none}"
log "============================================================"

# Check Python
if ! command -v python3 &>/dev/null; then
    log "ERROR: python3 not found"
    exit 1
fi

# Check PyTorch + CUDA
python3 -c "
import torch
print(f'PyTorch {torch.__version__}')
if torch.cuda.is_available():
    print(f'CUDA available: {torch.cuda.device_count()} GPU(s)')
    print(f'  GPU 0: {torch.cuda.get_device_name(0)}')
else:
    print('CUDA not available — will use CPU')
"

# Check config exists
if [ ! -f "${CONFIG}" ]; then
    log "ERROR: Config not found at ${CONFIG}"
    exit 1
fi

log "Preflight checks passed"

# ─── Step 1: Data preparation ─────────────────────────────────────────
if should_skip "data"; then
    log "[Step 1/4] Data preparation — SKIPPED"
else
    log "[Step 1/4] Data preparation..."
    step_start=$(date +%s)

    CLEAN_ARG=""
    if [ -n "${CLEAN_DIR}" ]; then
        CLEAN_ARG="--clean-dir ${CLEAN_DIR}"
    fi

    python3 -m enzymeforge.data.prepare_ec_data \
        --config "${CONFIG}" \
        --backend "${BACKEND}" \
        --device "${DEVICE}" \
        --skip-existing \
        ${CLEAN_ARG}

    log "[Step 1/4] Data preparation done ($(duration ${step_start}))"
fi

# ─── Step 2: Training ─────────────────────────────────────────────────
if should_skip "train"; then
    log "[Step 2/4] Training — SKIPPED"
else
    log "[Step 2/4] Training..."
    step_start=$(date +%s)

    python3 -m enzymeforge.train.train_enzymeforge \
        --config "${CONFIG}" \
        --device "${DEVICE}"

    log "[Step 2/4] Training done ($(duration ${step_start}))"
fi

# ─── Step 3: Evaluation (standard split) ──────────────────────────────
CHECKPOINT="enzymeforge/checkpoints/best.pt"

if should_skip "eval"; then
    log "[Step 3/4] Evaluation — SKIPPED"
else
    if [ ! -f "${CHECKPOINT}" ]; then
        log "[Step 3/4] Evaluation — SKIPPED (no checkpoint at ${CHECKPOINT})"
    else
        log "[Step 3/4] Evaluating on standard split..."
        step_start=$(date +%s)

        python3 -m enzymeforge.evaluate.evaluate \
            --checkpoint "${CHECKPOINT}" \
            --device "${DEVICE}" \
            --output enzymeforge/evaluation_results.json

        log "[Step 3/4] Evaluation done ($(duration ${step_start}))"

        # Print results summary
        python3 -c "
import json
with open('enzymeforge/evaluation_results.json') as f:
    r = json.load(f)
agg = r.get('standard_split', {}).get('aggregate', {})
print('  Standard split results:')
for k, v in agg.items():
    print(f'    {k}: {v}')
"
    fi
fi

# ─── Step 4: MechSplit evaluation (optional) ──────────────────────────
if should_skip "mechsplit"; then
    log "[Step 4/4] MechSplit evaluation — SKIPPED"
else
    if [ ! -f "${CHECKPOINT}" ]; then
        log "[Step 4/4] MechSplit — SKIPPED (no checkpoint)"
    elif [ ! -d "enzymeforge/data/mechsplit" ]; then
        log "[Step 4/4] Building MechSplit benchmark first..."
        step_start=$(date +%s)

        python3 -c "
from enzymeforge.data.mechsplit import build_mechsplit_benchmark
build_mechsplit_benchmark(output_dir='enzymeforge/data/mechsplit', similarity_threshold=0.5)
"
        log "  MechSplit benchmark built ($(duration ${step_start}))"

        log "[Step 4/4] Evaluating on MechSplit..."
        step_start=$(date +%s)

        python3 -m enzymeforge.evaluate.evaluate \
            --checkpoint "${CHECKPOINT}" \
            --mechsplit enzymeforge/configs/mechsplit_config.yaml \
            --device "${DEVICE}" \
            --output enzymeforge/evaluation_results_mechsplit.json

        log "[Step 4/4] MechSplit evaluation done ($(duration ${step_start}))"
    else
        log "[Step 4/4] Evaluating on MechSplit..."
        step_start=$(date +%s)

        python3 -m enzymeforge.evaluate.evaluate \
            --checkpoint "${CHECKPOINT}" \
            --mechsplit enzymeforge/configs/mechsplit_config.yaml \
            --device "${DEVICE}" \
            --output enzymeforge/evaluation_results_mechsplit.json

        log "[Step 4/4] MechSplit evaluation done ($(duration ${step_start}))"
    fi
fi

log "============================================================"
log "Pipeline complete!"
log "============================================================"
