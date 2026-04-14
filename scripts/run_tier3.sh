#!/bin/bash
# ==============================================================================
# EnzymeForge — Tier 3: Architecture Comparison (30 runs, ~72 GPU-hours)
#
# Run AFTER Tier 1+2. Compares architecture choices:
#   - v3_film — FiLM alternative to cross-attention
#   - v3_full — all enhancements (diminishing returns?)
#   - enhanced — gated fusion without cross-attention
#
# Gives you: Full model comparison table, architecture ablation
# ==============================================================================

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

CONFIG="${PROJECT_ROOT}/enzymeforge/configs/enzymeforge_config.yaml"
DEVICE="cuda:0"
DRY_RUN=false
CHECKPOINT_BASE="${PROJECT_ROOT}/enzymeforge/checkpoints"
LOG_DIR="${PROJECT_ROOT}/logs"
MAX_EPOCHS=100

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)  CONFIG="$2";  shift 2 ;;
        --device)  DEVICE="$2";  shift 2 ;;
        --dry-run) DRY_RUN=true; shift   ;;
        -h|--help)
            echo "Usage: $(basename "$0") [--config PATH] [--device DEV] [--dry-run]"
            exit 0 ;;
        *) echo "Unknown: $1"; exit 1 ;;
    esac
done

ckpt_info() {
    python3 -c "
import torch, sys
ckpt = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
print(ckpt.get('epoch', -1), ckpt.get('early_stopped', False))
" "$1" 2>/dev/null || echo "-1 False"
}

mkdir -p "$LOG_DIR"
MASTER_LOG="${LOG_DIR}/tier3_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER_LOG"; }

COMPLETED=0; FAILED=0; SKIPPED=0; TOTAL=0

run_one() {
    local variant="$1" split="$2" seed="$3"
    TOTAL=$((TOTAL + 1))

    local ckpt_path="${CHECKPOINT_BASE}/${variant}/${split}/seed_${seed}/best.pt"
    local resume_flag=""
    if [[ -f "$ckpt_path" ]]; then
        local info saved_epoch early_stopped
        info=$(ckpt_info "$ckpt_path")
        saved_epoch=$(echo "$info" | awk '{print $1}')
        early_stopped=$(echo "$info" | awk '{print $2}')
        if (( saved_epoch >= MAX_EPOCHS - 1 )); then
            log "SKIP  ${variant}/${split}/seed_${seed}  (completed epoch $((saved_epoch+1))/${MAX_EPOCHS})"
            SKIPPED=$((SKIPPED + 1))
            return 0
        elif [[ "$early_stopped" == "True" ]]; then
            log "SKIP  ${variant}/${split}/seed_${seed}  (early-stopped at epoch $((saved_epoch+1)))"
            SKIPPED=$((SKIPPED + 1))
            return 0
        else
            log "RESUME ${variant}/${split}/seed_${seed}  (from epoch $((saved_epoch+1))/${MAX_EPOCHS})"
            resume_flag="--resume"
        fi
    fi

    local cmd="python -m enzymeforge.train.train_enzymeforge \
        --config ${CONFIG} \
        --variant ${variant} \
        --split ${split} \
        --seed ${seed} \
        --device ${DEVICE} ${resume_flag}"

    if $DRY_RUN; then
        log "DRY   [${TOTAL}] ${variant}/${split}/seed_${seed}"
        COMPLETED=$((COMPLETED + 1))
        return 0
    fi

    local run_log="${LOG_DIR}/${variant}_${split}_seed_${seed}.log"
    log "START [${TOTAL}/18] ${variant}/${split}/seed_${seed}"
    local t_start=$(date +%s)

    if eval "$cmd" > "$run_log" 2>&1; then
        local elapsed=$(( $(date +%s) - t_start ))
        log "DONE  [${TOTAL}/18] ${variant}/${split}/seed_${seed}  (${elapsed}s)"
        COMPLETED=$((COMPLETED + 1))
    else
        local elapsed=$(( $(date +%s) - t_start ))
        log "FAIL  [${TOTAL}/18] ${variant}/${split}/seed_${seed}  (${elapsed}s) — see ${run_log}"
        FAILED=$((FAILED + 1))
    fi
}

SEEDS=(42 123 456)

log "=========================================="
log "EnzymeForge — TIER 3: Architecture Comparison"
log "  30 runs = 3 variants x 2 splits x 5 seeds"
log "  Config: ${CONFIG}"
log "  Device: ${DEVICE}"
log "=========================================="
GLOBAL_START=$(date +%s)

# --- v3_film: standard + mechsplit (10 runs) ---
log "--- enzymeforge_v3_film (FiLM alternative) ---"
for split in standard mechsplit; do
    for seed in "${SEEDS[@]}"; do
        run_one "enzymeforge_v3_film" "$split" "$seed"
    done
done

# --- v3_full: standard + mechsplit (10 runs) ---
log "--- enzymeforge_v3_full (all enhancements) ---"
for split in standard mechsplit; do
    for seed in "${SEEDS[@]}"; do
        run_one "enzymeforge_v3_full" "$split" "$seed"
    done
done

# --- enhanced: standard + mechsplit (10 runs) ---
log "--- enhanced (gated fusion, 3-step GearNet, no cross-attn) ---"
for split in standard mechsplit; do
    for seed in "${SEEDS[@]}"; do
        run_one "enhanced" "$split" "$seed"
    done
done

GLOBAL_ELAPSED=$(( $(date +%s) - GLOBAL_START ))
log "=========================================="
log "Tier 3 complete."
log "  Total: ${TOTAL}  Done: ${COMPLETED}  Skip: ${SKIPPED}  Fail: ${FAILED}"
log "  Wall time: ${GLOBAL_ELAPSED}s"
log "=========================================="

[[ $FAILED -gt 0 ]] && exit 1 || exit 0
