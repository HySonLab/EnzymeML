#!/usr/bin/env bash
# scripts/run_standard_multiseed_gpu1.sh — Run standard split multi-seed on GPU 1 only.
# Runs all 5 rows × 2 seeds sequentially on cuda:1.

set -uo pipefail
cd "$(dirname "$0")/.."

OUTDIR="reports/reviewer_experiments/multiseed_standard"
TRAIN_IDS="enzymeforge_v2/ablation/ids/train_standard.txt"
TEST_STD="enzymeforge_v2/ablation/ids/standard.txt"
GPU=1

ROWS=(baseline_no_forgeas ar_baseline gated_forgeas gated_ar_forgeas ar_scalar_forgeas)
SEEDS=(43 44)

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

mkdir -p "$OUTDIR"

log "=== Standard-split multi-seed on cuda:${GPU} ==="
log "  Rows: ${ROWS[*]}"
log "  Seeds: ${SEEDS[*]}"

for row in "${ROWS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        outdir="${OUTDIR}/${row}_seed${seed}"
        metrics="${outdir}/${row}/metrics.json"

        if [[ -f "$metrics" ]]; then
            log "SKIP ${row} seed${seed} (already done)"
            continue
        fi

        epochs=30
        if echo "$row" | grep -qE "ar_|gated_ar"; then
            epochs=50
        fi

        mkdir -p "$outdir"
        log "START ${row} seed${seed} (${epochs} epochs)"

        python -u -m enzymeforge_v2.ablation.run_sweep \
            --row "$row" \
            --seed "$seed" \
            --device "cuda:${GPU}" \
            --epochs "$epochs" \
            --batch-size 16 \
            --gradient-accumulation-steps 4 \
            --num-workers 0 \
            --output-dir "$outdir" \
            --train-uniprot-ids-file "$TRAIN_IDS" \
            --standard-test-ids-file "$TEST_STD" \
            --log-level WARNING \
            >> "${outdir}/train.log" 2>&1

        if [[ -f "$metrics" ]]; then
            log "DONE ${row} seed${seed}"
        else
            log "FAIL ${row} seed${seed}"
        fi
    done
done

log "=== All standard-split multi-seed complete ==="
