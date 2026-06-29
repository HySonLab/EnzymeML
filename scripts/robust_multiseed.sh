#!/usr/bin/env bash
# scripts/robust_multiseed.sh — Robust multi-seed runner that survives session loss.
#
# Runs ONE seed-row combo at a time, checks completion, moves to next.
# Uses setsid + disown for full process detachment.
# Self-restarts by checking what's already done.
#
# Usage:
#   setsid bash scripts/robust_multiseed.sh </dev/null >reports/reviewer_experiments/robust.log 2>&1 &
#   disown

set -uo pipefail  # no -e, we handle errors manually

cd "$(dirname "$0")/.." || exit 1

MECH_DIR="reports/reviewer_experiments/multiseed"
STD_DIR="reports/reviewer_experiments/multiseed_standard"
TRAIN_MECH="enzymeforge_v2/ablation/ids/train_mechsplit.txt"
TRAIN_STD="enzymeforge_v2/ablation/ids/train_standard.txt"
TEST_MECH="enzymeforge_v2/ablation/ids/mechsplit.txt"
TEST_STD="enzymeforge_v2/ablation/ids/standard.txt"

ROWS="baseline_no_forgeas ar_baseline gated_forgeas gated_ar_forgeas ar_scalar_forgeas"
SEEDS="43 44"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

is_done() {
    local row="$1" seed="$2" split="$3"
    local f
    if [[ "$seed" == "42" ]]; then
        f="reports/ablation_sweep_${split}/${row}/metrics.json"
    elif [[ "$split" == "mechsplit" ]]; then
        f="${MECH_DIR}/${row}_seed${seed}/${row}/metrics.json"
    else
        f="${STD_DIR}/${row}_seed${seed}/${row}/metrics.json"
    fi
    [[ -f "$f" ]]
}

run_and_wait() {
    local row="$1" seed="$2" gpu="$3" split="$4"
    local outdir train_ids test_args

    if [[ "$split" == "mechsplit" ]]; then
        outdir="${MECH_DIR}/${row}_seed${seed}"
        train_ids="$TRAIN_MECH"
        test_args="--mechsplit-test-ids-file $TEST_MECH --standard-test-ids-file $TEST_STD"
    else
        outdir="${STD_DIR}/${row}_seed${seed}"
        train_ids="$TRAIN_STD"
        test_args="--standard-test-ids-file $TEST_STD"
    fi

    if is_done "$row" "$seed" "$split"; then
        log "SKIP ${split}/${row}/seed${seed} (already done)"
        return 0
    fi

    local epochs=50

    mkdir -p "$outdir"
    log "START ${split}/${row}/seed${seed} → cuda:${gpu} (${epochs} epochs)"

    python -u -m enzymeforge_v2.ablation.run_sweep \
        --row "$row" \
        --seed "$seed" \
        --device "cuda:${gpu}" \
        --epochs "$epochs" \
        --batch-size 16 \
        --gradient-accumulation-steps 4 \
        --num-workers 0 \
        --output-dir "$outdir" \
        --train-uniprot-ids-file "$train_ids" \
        $test_args \
        --log-level WARNING \
        >> "${outdir}/train.log" 2>&1

    local rc=$?
    if is_done "$row" "$seed" "$split"; then
        log "DONE ${split}/${row}/seed${seed} (exit=$rc)"
    else
        log "FAIL ${split}/${row}/seed${seed} (exit=$rc)"
    fi
    return $rc
}

# ═══════════════════════════════════════════════════════════════
log "=== Robust multi-seed runner ==="

for split in mechsplit standard; do
    log "── Phase: ${split} ──"

    # Build list of missing combos
    for row in $ROWS; do
        for seed in $SEEDS; do
            if is_done "$row" "$seed" "$split"; then
                continue
            fi

            # Find a second missing combo to run in parallel on GPU 1
            partner_row="" ; partner_seed=""
            for r2 in $ROWS; do
                for s2 in $SEEDS; do
                    if [[ "$r2:$s2" == "$row:$seed" ]]; then continue; fi
                    if ! is_done "$r2" "$s2" "$split"; then
                        partner_row="$r2"; partner_seed="$s2"
                        break 2
                    fi
                done
            done

            # Run on GPU 0
            run_and_wait "$row" "$seed" 0 "$split" &
            pid0=$!

            # Run partner on GPU 1 if available
            if [[ -n "$partner_row" ]]; then
                run_and_wait "$partner_row" "$partner_seed" 1 "$split" &
                pid1=$!
                wait "$pid0" "$pid1" 2>/dev/null || true
                # Mark partner as processed (skip in outer loop)
            else
                wait "$pid0" 2>/dev/null || true
            fi
        done
    done

    # Count completed
    count=0
    for row in $ROWS; do
        for seed in 42 $SEEDS; do
            is_done "$row" "$seed" "$split" && count=$((count + 1))
        done
    done
    log "${split}: ${count}/15 complete"
done

# ═══════════════════════════════════════════════════════════════
log "=== Collecting results ==="
python3 scripts/collect_all_multiseed.py --apply

log "=== ALL COMPLETE ==="
