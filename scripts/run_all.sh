#!/usr/bin/env bash
# scripts/run_all.sh — single entry point for the EnzymeForge pipeline.
#
# Stages:
#   1. Environment / data sanity check
#   2. Feature extraction dry-run (adjacency + cofactor sanity)
#   3. Training  (python -m enzymeforge.train.train_enzymeforge)
#   4. Evaluation (python enzymeforge/evaluate/evaluate.py)
#   5. Report assembly (markdown summary in reports/<timestamp>/)
#
# Usage:
#   bash scripts/run_all.sh [--dry-run] [--split standard|mechsplit]
#                           [--variant baseline|enzymeforge|enhanced]
#                           [--device cpu|cuda:0]
#
# Defaults: --split standard --variant enzymeforge --device cuda:0
# Dry-run mode prints what each stage would do but does not launch training.

set -euo pipefail

# -----------------------------------------------------------------------------
# Arg parsing
# -----------------------------------------------------------------------------
DRY_RUN=0
SPLIT="standard"
VARIANT="enzymeforge"
DEVICE="cuda:0"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --split)
            SPLIT="$2"
            shift 2
            ;;
        --variant)
            VARIANT="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

# Validate
case "$SPLIT" in
    standard|mechsplit) ;;
    *) echo "Invalid --split: $SPLIT (must be standard or mechsplit)" >&2; exit 2 ;;
esac

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

CONFIG="enzymeforge/configs/enzymeforge_config.yaml"
PROCESSED_DIR="data/enzymeforge/processed"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
REPORT_DIR="reports/run_all_${TIMESTAMP}"

# -----------------------------------------------------------------------------
# Logging helpers
# -----------------------------------------------------------------------------
log() {
    printf '\033[1;34m[run_all]\033[0m %s\n' "$*"
}

stage() {
    printf '\n\033[1;32m======== %s ========\033[0m\n' "$*"
}

run_or_echo() {
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '\033[1;33m[dry-run]\033[0m %s\n' "$*"
    else
        eval "$*"
    fi
}

# -----------------------------------------------------------------------------
# Stage 1: environment / data sanity
# -----------------------------------------------------------------------------
stage "Stage 1: Environment & data sanity"

log "Repo root: $REPO_ROOT"
log "Config: $CONFIG"
log "Split: $SPLIT  Variant: $VARIANT  Device: $DEVICE"
log "Dry run: $DRY_RUN"

if [[ ! -f "$CONFIG" ]]; then
    echo "ERROR: Config file not found: $CONFIG" >&2
    exit 1
fi

if [[ ! -d "$PROCESSED_DIR" ]]; then
    log "WARN: processed data dir missing ($PROCESSED_DIR)."
    log "      run enzymeforge_data_processing.ipynb before training."
fi

log "Python: $(python --version 2>&1)"
if [[ "$DEVICE" == cuda* ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        log "GPU status:"
        nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader || true
    else
        log "WARN: --device=$DEVICE but nvidia-smi not available."
    fi
fi

# -----------------------------------------------------------------------------
# Stage 2: feature extraction sanity check
# -----------------------------------------------------------------------------
stage "Stage 2: Feature extraction dry-run"

run_or_echo "python -c \"
import torch
from enzymeforge.utils.features_extractors import get_adjacency_matrix
s = torch.randn(1, 32, 5, 3)
adj = get_adjacency_matrix(s)
assert adj.shape == (1, 32, 32)
print('OK: adjacency [%d, %d, %d]' % tuple(adj.shape))
\""

# -----------------------------------------------------------------------------
# Stage 3: training
# -----------------------------------------------------------------------------
stage "Stage 3: Training"

mkdir -p "$REPORT_DIR"
TRAIN_CMD="python -m enzymeforge.train.train_enzymeforge \
    --config $CONFIG --split $SPLIT --variant $VARIANT --device $DEVICE"

if [[ "$DRY_RUN" -eq 1 ]]; then
    log "[dry-run] would execute: $TRAIN_CMD"
else
    log "Launching: $TRAIN_CMD"
    log "(training output will stream below; ctrl-c to abort)"
    # Tee to a run-specific log file so the report assembly stage can parse it.
    $TRAIN_CMD 2>&1 | tee "$REPORT_DIR/train.log"
fi

# -----------------------------------------------------------------------------
# Stage 4: evaluation
# -----------------------------------------------------------------------------
stage "Stage 4: Evaluation"

# Find the latest checkpoint produced by training for this variant.
CKPT_GLOB="enzymeforge/checkpoints/${VARIANT}*/best.pt"
LATEST_CKPT=""
if compgen -G "$CKPT_GLOB" > /dev/null; then
    LATEST_CKPT="$(ls -t $CKPT_GLOB 2>/dev/null | head -n 1)"
fi

if [[ -z "$LATEST_CKPT" ]]; then
    log "WARN: no checkpoint found matching $CKPT_GLOB — skipping eval."
else
    EVAL_CMD="python enzymeforge/evaluate/evaluate.py --checkpoint $LATEST_CKPT --split $SPLIT"
    run_or_echo "$EVAL_CMD 2>&1 | tee $REPORT_DIR/eval.log"
fi

# -----------------------------------------------------------------------------
# Stage 5: report assembly
# -----------------------------------------------------------------------------
stage "Stage 5: Report"

REPORT_MD="$REPORT_DIR/report.md"
if [[ "$DRY_RUN" -eq 1 ]]; then
    log "[dry-run] would write markdown report to $REPORT_MD"
else
    {
        echo "# EnzymeForge run_all — $TIMESTAMP"
        echo
        echo "- **split**: $SPLIT"
        echo "- **variant**: $VARIANT"
        echo "- **device**: $DEVICE"
        echo "- **config**: $CONFIG"
        echo
        echo "## Stage logs"
        echo
        echo "- Train: \`$REPORT_DIR/train.log\`"
        echo "- Eval:  \`$REPORT_DIR/eval.log\`"
        echo
        echo "## Checkpoint"
        echo
        echo "\`${LATEST_CKPT:-<none>}\`"
    } > "$REPORT_MD"
    log "Wrote $REPORT_MD"
fi

stage "Done"
exit 0
