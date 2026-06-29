#!/usr/bin/env bash
# Run fresh ar_scalar_forgeas seeds 43+44 from scratch (no resume).
# Intended to run after existing multi-seed batch frees GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."

OUTDIR="reports/reviewer_experiments/multiseed"
TRAIN_IDS="enzymeforge_v2/ablation/ids/train_mechsplit.txt"
TEST_MECH="enzymeforge_v2/ablation/ids/mechsplit.txt"
TEST_STD="enzymeforge_v2/ablation/ids/standard.txt"

echo "[$(date '+%H:%M:%S')] === Fresh ar_scalar_forgeas seeds 43+44 ==="

for seed in 43 44; do
    outdir="${OUTDIR}/ar_scalar_forgeas_seed${seed}"

    # Clean any old partial state
    rm -rf "$outdir"
    mkdir -p "$outdir"

    echo "[$(date '+%H:%M:%S')] Starting seed $seed on cuda:$((seed - 43))..."

    nohup python -u -m enzymeforge_v2.ablation.run_sweep \
        --row ar_scalar_forgeas \
        --seed "$seed" \
        --device "cuda:$((seed - 43))" \
        --epochs 50 \
        --batch-size 16 \
        --gradient-accumulation-steps 4 \
        --output-dir "$outdir" \
        --train-uniprot-ids-file "$TRAIN_IDS" \
        --mechsplit-test-ids-file "$TEST_MECH" \
        --standard-test-ids-file "$TEST_STD" \
        --log-level WARNING \
        > "${outdir}/train.log" 2>&1 &
    echo "  PID: $!"
done

echo "[$(date '+%H:%M:%S')] Both seeds launched. Waiting..."
wait
echo "[$(date '+%H:%M:%S')] === ar_scalar_forgeas seeds 43+44 complete ==="
