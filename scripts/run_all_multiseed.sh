#!/usr/bin/env bash
# scripts/run_all_multiseed.sh — Run 3 seeds for all key ablation rows.
#
# Runs sequentially on GPU 0+1 (2 rows in parallel).
# Seeds 43, 44 for each row (seed 42 already exists).
#
# Usage:
#   bash scripts/run_all_multiseed.sh           # run all
#   bash scripts/run_all_multiseed.sh --status   # check progress

set -euo pipefail
cd "$(dirname "$0")/.."

OUTDIR="reports/reviewer_experiments/multiseed"
TRAIN_IDS="enzymeforge_v2/ablation/ids/train_mechsplit.txt"
TEST_MECH="enzymeforge_v2/ablation/ids/mechsplit.txt"
TEST_STD="enzymeforge_v2/ablation/ids/standard.txt"

# Key rows to run (ar_scalar_forgeas already done)
ROWS=(
    "baseline_no_forgeas"
    "ar_baseline"
    "gated_forgeas"
    "gated_ar_forgeas"
)

SEEDS=(43 44)

if [[ "${1:-}" == "--status" ]]; then
    echo "=== Multi-seed status ==="
    for row in ar_scalar_forgeas "${ROWS[@]}"; do
        done=0
        for seed in 42 "${SEEDS[@]}"; do
            if [[ "$seed" == "42" ]]; then
                f="reports/ablation_sweep_mechsplit/${row}/metrics.json"
            else
                f="${OUTDIR}/${row}_seed${seed}/${row}/metrics.json"
            fi
            [[ -f "$f" ]] && done=$((done + 1))
        done
        echo "  ${row}: ${done}/3 seeds done"
    done
    exit 0
fi

echo "=== Multi-seed for all key rows ==="
echo "  Rows: ${ROWS[*]}"
echo "  Seeds: ${SEEDS[*]} (seed 42 exists)"
echo "  Output: ${OUTDIR}"
echo ""

mkdir -p "$OUTDIR"

# Process rows 2 at a time (one per GPU)
for ((i=0; i<${#ROWS[@]}; i+=2)); do
    row0="${ROWS[$i]}"
    row1="${ROWS[$((i+1))]:-}"

    for seed in "${SEEDS[@]}"; do
        echo "[$(date '+%H:%M:%S')] === Seed $seed ==="

        # Row 0 on GPU 0
        outdir0="${OUTDIR}/${row0}_seed${seed}"
        if [[ -f "${outdir0}/${row0}/metrics.json" ]]; then
            echo "  ${row0} seed${seed}: already done, skipping"
        else
            echo "  Starting ${row0} seed${seed} on cuda:0..."
            mkdir -p "$outdir0"

            # Determine epochs based on row config
            epochs=30
            if echo "$row0" | grep -qE "ar_|gated_ar"; then
                epochs=50
            fi

            nohup python -u -m enzymeforge_v2.ablation.run_sweep \
                --row "$row0" \
                --seed "$seed" \
                --device cuda:0 \
                --epochs "$epochs" \
                --batch-size 16 \
                --gradient-accumulation-steps 4 \
                --output-dir "$outdir0" \
                --train-uniprot-ids-file "$TRAIN_IDS" \
                --mechsplit-test-ids-file "$TEST_MECH" \
                --standard-test-ids-file "$TEST_STD" \
                --log-level WARNING \
                > "${outdir0}/train.log" 2>&1 &
            PID0=$!
            echo "    PID: $PID0"
        fi

        # Row 1 on GPU 1 (if exists)
        if [[ -n "$row1" ]]; then
            outdir1="${OUTDIR}/${row1}_seed${seed}"
            if [[ -f "${outdir1}/${row1}/metrics.json" ]]; then
                echo "  ${row1} seed${seed}: already done, skipping"
            else
                echo "  Starting ${row1} seed${seed} on cuda:1..."
                mkdir -p "$outdir1"

                epochs=30
                if echo "$row1" | grep -qE "ar_|gated_ar"; then
                    epochs=50
                fi

                nohup python -u -m enzymeforge_v2.ablation.run_sweep \
                    --row "$row1" \
                    --seed "$seed" \
                    --device cuda:1 \
                    --epochs "$epochs" \
                    --batch-size 16 \
                    --gradient-accumulation-steps 4 \
                    --output-dir "$outdir1" \
                    --train-uniprot-ids-file "$TRAIN_IDS" \
                    --mechsplit-test-ids-file "$TEST_MECH" \
                    --standard-test-ids-file "$TEST_STD" \
                    --log-level WARNING \
                    > "${outdir1}/train.log" 2>&1 &
                PID1=$!
                echo "    PID: $PID1"
            fi
        fi

        # Wait for both to finish before starting next seed
        echo "  Waiting for seed $seed to complete..."
        wait
        echo "[$(date '+%H:%M:%S')]   Seed $seed done for ${row0}${row1:+ + ${row1}}"
    done
done

echo ""
echo "[$(date '+%H:%M:%S')] === All multi-seed training complete ==="
echo "  Run: python3 scripts/collect_all_multiseed.py --apply"
