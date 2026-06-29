#!/usr/bin/env bash
# scripts/finish_all_seeds.sh — Run only the multi-seed experiments shown in the paper.
#
# Table 1 (Standard, trained on 67K): baseline_no_forgeas, gated_forgeas, gated_ar_baseline, gated_ar_forgeas
# Table 2 (MechSplit, trained on 26K): baseline_no_forgeas, ar_baseline, ar_scalar_forgeas, gated_forgeas
#
# Run in tmux: tmux new-session -d -s finish "bash scripts/finish_all_seeds.sh 2>&1 | tee reports/reviewer_experiments/finish.log"
set -uo pipefail
cd "$(dirname "$0")/.."

MECH_DIR="reports/reviewer_experiments/multiseed"
STD_DIR="reports/reviewer_experiments/multiseed_standard"
TRAIN_MECH="enzymeforge_v2/ablation/ids/train_mechsplit.txt"
TRAIN_STD="enzymeforge_v2/ablation/ids/train_standard.txt"
TEST_MECH="enzymeforge_v2/ablation/ids/mechsplit.txt"
TEST_STD="enzymeforge_v2/ablation/ids/standard.txt"

# Only rows shown in paper tables
MECH_ROWS="baseline_no_forgeas ar_baseline ar_scalar_forgeas gated_forgeas"
STD_ROWS="baseline_no_forgeas gated_forgeas gated_ar_baseline gated_ar_forgeas"

SEEDS="43 44"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

is_done() {
    local row="$1" seed="$2" split="$3"
    if [[ "$seed" == "42" ]]; then
        [[ -f "reports/ablation_sweep_${split}/${row}/metrics.json" ]]
    elif [[ "$split" == "mechsplit" ]]; then
        [[ -f "${MECH_DIR}/${row}_seed${seed}/${row}/metrics.json" ]]
    else
        [[ -f "${STD_DIR}/${row}_seed${seed}/${row}/metrics.json" ]]
    fi
}

get_epochs() {
    local row="$1"
    echo "$row" | grep -qE "ar_|gated_ar" && echo 50 || echo 30
}

run_and_wait() {
    local row="$1" seed="$2" gpu="$3" split="$4"
    local outdir train_ids test_args epochs

    if is_done "$row" "$seed" "$split"; then
        log "SKIP ${split}/${row}/seed${seed} (done)"
        return 0
    fi

    epochs=$(get_epochs "$row")

    if [[ "$split" == "mechsplit" ]]; then
        outdir="${MECH_DIR}/${row}_seed${seed}"
        train_ids="$TRAIN_MECH"
        test_args="--mechsplit-test-ids-file $TEST_MECH --standard-test-ids-file $TEST_STD"
    else
        outdir="${STD_DIR}/${row}_seed${seed}"
        train_ids="$TRAIN_STD"
        test_args="--standard-test-ids-file $TEST_STD"
    fi

    mkdir -p "$outdir"
    log "START ${split}/${row}/seed${seed} → cuda:${gpu} (${epochs} epochs)"

    python -u -m enzymeforge_v2.ablation.run_sweep \
        --row "$row" --seed "$seed" \
        --device "cuda:${gpu}" \
        --epochs "$epochs" --batch-size 16 \
        --gradient-accumulation-steps 4 --num-workers 0 \
        --output-dir "$outdir" \
        --train-uniprot-ids-file "$train_ids" \
        $test_args \
        --log-level WARNING \
        >> "${outdir}/train.log" 2>&1

    if is_done "$row" "$seed" "$split"; then
        log "DONE ${split}/${row}/seed${seed}"
    else
        log "FAIL ${split}/${row}/seed${seed} (exit=$?)"
    fi
}

# ═══════════════════════════════════════════════════════════
log "=== Paper-only multi-seed runner ==="

# Phase 1: Wait for MechSplit ar_scalar_forgeas (currently training)
log "Phase 1: Wait for MechSplit seeds to complete..."
while true; do
    all_mech=true
    for row in $MECH_ROWS; do
        for seed in 42 $SEEDS; do
            is_done "$row" "$seed" "mechsplit" || all_mech=false
        done
    done
    if $all_mech; then
        log "MechSplit: all paper rows done!"
        break
    fi
    # Count
    d=0; t=0
    for row in $MECH_ROWS; do
        for seed in 42 $SEEDS; do
            t=$((t+1))
            is_done "$row" "$seed" "mechsplit" && d=$((d+1))
        done
    done
    log "MechSplit: ${d}/${t}. Sleeping 3 min..."
    sleep 180
done

# Phase 2: Standard split — only paper rows
log "Phase 2: Standard split..."
for row in $STD_ROWS; do
    # Run seeds 43+44 in parallel on GPU 0+1
    run_and_wait "$row" 43 0 standard &
    pid0=$!
    run_and_wait "$row" 44 1 standard &
    pid1=$!
    wait "$pid0" "$pid1" 2>/dev/null || true
    log "Row $row standard seeds done"
done

# Phase 3: Collect
log "Phase 3: Collecting..."
python3 scripts/collect_all_multiseed.py --apply

log "=== ALL PAPER MULTI-SEED COMPLETE ==="
