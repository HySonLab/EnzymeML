#!/bin/bash
# ==============================================================================
# EnzymeForge — Experiment Suite (Phase 1-3 + MechSplit Expansion)
#
# 15 experiments in priority order. Each logs to logs/ and TensorBoard.
#
# Usage:
#   bash scripts/run_all_experiments.sh              # run all in priority order
#   bash scripts/run_all_experiments.sh E3            # run single experiment
#   bash scripts/run_all_experiments.sh E3 E2 S2      # run specific experiments
#   bash scripts/run_all_experiments.sh --list        # list all experiments
#   DEVICE=cuda:1 bash scripts/run_all_experiments.sh # use different GPU
# ==============================================================================

set -euo pipefail

DEVICE="${DEVICE:-cuda:0}"
CONFIG_DIR="enzymeforge/configs"
BASE_CMD="python -m enzymeforge.train.train_enzymeforge"
SECONDS=0

mkdir -p logs

# ── Experiment registry ──────────────────────────────────────────────────────
# Format: ID | description | config | split | variant
declare -A EXPERIMENTS
EXPERIMENTS=(
    # --- MechSplit Expanded (Priority 1) ---
    [E3]="Expanded+SupCon+enzymeforge|enzymeforge_supcon.yaml|mechsplit_expanded|enzymeforge"
    [E2]="Expanded+focal+cosine+stage2|enzymeforge_config.yaml|mechsplit_expanded|enzymeforge"
    [E5]="Expanded+SupCon+robust(no struct)|enzymeforge_supcon.yaml|mechsplit_expanded|mechsplit_robust"
    [E1]="Expanded+focal+baseline|enzymeforge_config.yaml|mechsplit_expanded|baseline"
    [E4]="Expanded+focal+robust(no struct)|enzymeforge_config.yaml|mechsplit_expanded|mechsplit_robust"
    [E6]="Expanded+sigmoid_bce+cosine|enzymeforge_sigmoid_bce.yaml|mechsplit_expanded|enzymeforge"

    # --- Standard Split (Priority 2) ---
    [S2]="Standard+cosine+stage2+enzymeforge|enzymeforge_config.yaml|standard|enzymeforge"
    [S3]="Standard+sigmoid_bce+cosine|enzymeforge_sigmoid_bce.yaml|standard|enzymeforge"
    [S1]="Standard+focal+baseline(re-baseline)|enzymeforge_config.yaml|standard|baseline"
    [S4]="Standard+cosine+NO stage2(ablation)|enzymeforge_no_stage2.yaml|standard|enzymeforge"
    [S5]="Standard+v3_crossattn+cosine+stage2|enzymeforge_config.yaml|standard|enzymeforge_v3_crossattn"

    # --- Original MechSplit (Priority 3, for comparison) ---
    [M1]="MechSplit+focal+baseline|enzymeforge_config.yaml|mechsplit|baseline"
    [M2]="MechSplit+focal+cosine+enzymeforge|enzymeforge_config.yaml|mechsplit|enzymeforge"
    [M3]="MechSplit+focal+robust(no struct)|enzymeforge_config.yaml|mechsplit|mechsplit_robust"
    [M4]="MechSplit+SupCon+enzymeforge|enzymeforge_supcon.yaml|mechsplit|enzymeforge"
)

# Priority order
PRIORITY_ORDER=(E3 E2 S2 E5 E1 E4 E6 S3 S1 S4 S5 M1 M2 M3 M4)

# ── Functions ────────────────────────────────────────────────────────────────

list_experiments() {
    echo ""
    echo "ID   Split               Variant              Loss/Config              Description"
    echo "---- ------------------- -------------------- ------------------------ -----------------------------------"
    for id in "${PRIORITY_ORDER[@]}"; do
        IFS='|' read -r desc config split variant <<< "${EXPERIMENTS[$id]}"
        config_short="${config%.yaml}"
        printf "%-4s %-19s %-20s %-24s %s\n" "$id" "$split" "$variant" "$config_short" "$desc"
    done
    echo ""
    echo "Total: ${#PRIORITY_ORDER[@]} experiments"
}

run_experiment() {
    local id="$1"
    IFS='|' read -r desc config split variant <<< "${EXPERIMENTS[$id]}"

    local logfile="logs/${id}_$(date +%Y%m%d_%H%M%S).log"

    echo ""
    echo "=================================================================="
    echo "[$id] $desc"
    echo "  variant=$variant  split=$split  config=$config  device=$DEVICE"
    echo "  log=$logfile"
    echo "  started: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=================================================================="

    local t_start=$SECONDS

    if $BASE_CMD \
        --config "$CONFIG_DIR/$config" \
        --split "$split" \
        --variant "$variant" \
        --device "$DEVICE" \
        2>&1 | tee "$logfile"; then
        local elapsed=$(( SECONDS - t_start ))
        echo "[$id] DONE in $((elapsed / 3600))h $((elapsed % 3600 / 60))m $((elapsed % 60))s"
        return 0
    else
        local elapsed=$(( SECONDS - t_start ))
        echo "[$id] FAILED after $((elapsed / 3600))h $((elapsed % 3600 / 60))m $((elapsed % 60))s — see $logfile"
        return 1
    fi
}

# ── Main ─────────────────────────────────────────────────────────────────────

# Handle --list
if [[ "${1:-}" == "--list" ]]; then
    list_experiments
    exit 0
fi

# Determine which experiments to run
SELECTED=("$@")
COMPLETED=0
FAILED=0
TOTAL=0

echo "=================================================================="
echo "EnzymeForge Experiment Suite"
echo "Device: $DEVICE"
echo "Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=================================================================="

for id in "${PRIORITY_ORDER[@]}"; do
    # Filter if specific IDs requested
    if [ ${#SELECTED[@]} -gt 0 ]; then
        skip=true
        for sel in "${SELECTED[@]}"; do
            if [ "$sel" = "$id" ]; then
                skip=false
                break
            fi
        done
        if $skip; then
            continue
        fi
    fi

    TOTAL=$((TOTAL + 1))
    if run_experiment "$id"; then
        COMPLETED=$((COMPLETED + 1))
    else
        FAILED=$((FAILED + 1))
    fi
done

echo ""
echo "=================================================================="
echo "Finished: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Total: $TOTAL | Completed: $COMPLETED | Failed: $FAILED"
echo "Wall time: $((SECONDS / 3600))h $((SECONDS % 3600 / 60))m $((SECONDS % 60))s"
echo ""
echo "View results:  tensorboard --logdir enzymeforge/runs"
echo "Checkpoints:   enzymeforge/checkpoints/{variant}/{split}/seed_42/best.pt"
echo "=================================================================="

if [ $FAILED -gt 0 ]; then
    exit 1
fi
