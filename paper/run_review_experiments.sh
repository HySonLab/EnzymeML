#!/bin/bash
# Run all reviewer-requested experiments in parallel
# GPU 0: Multi-seed training (seeds 43, 44)
# GPU 1: Gate analysis + ECE + inference timing
# CPU: DRFP inspection, threshold sensitivity

set -e
cd /home/hanlehngoc080601@gmail.com/Documents/ai-researcher/EnzymeML
export PYTHONPATH="$PWD:$PYTHONPATH"

OUTDIR="reports/reviewer_experiments"
mkdir -p "$OUTDIR"

echo "=== Starting reviewer experiments $(date) ==="

# ─── 1. MULTI-SEED: ar_scalar_forgeas (best MechSplit) ─────────
# Seeds 43, 44 on GPU 0 (seed 42 already done)
echo "[1/8] Multi-seed training on GPU 0..."
for SEED in 43 44; do
    echo "  Starting seed $SEED..."
    python -m enzymeforge_v2.ablation.run_sweep \
        --row ar_scalar_forgeas \
        --seed $SEED \
        --device cuda:0 \
        --epochs 50 \
        --output-dir "$OUTDIR/multiseed/ar_scalar_forgeas_seed${SEED}" \
        --train-uniprot-ids-file enzymeforge_v2/ablation/ids/train_mechsplit.txt \
        --mechsplit-test-ids-file enzymeforge_v2/ablation/ids/mechsplit.txt \
        --standard-test-ids-file enzymeforge_v2/ablation/ids/standard.txt \
        --log-level INFO \
        2>&1 | tee "$OUTDIR/multiseed/seed${SEED}.log" &
    SEED_PID=$!

    # Also run gated_forgeas with same seed on GPU 1
    python -m enzymeforge_v2.ablation.run_sweep \
        --row gated_forgeas \
        --seed $SEED \
        --device cuda:1 \
        --epochs 30 \
        --output-dir "$OUTDIR/multiseed/gated_forgeas_seed${SEED}" \
        --train-uniprot-ids-file enzymeforge_v2/ablation/ids/train_mechsplit.txt \
        --mechsplit-test-ids-file enzymeforge_v2/ablation/ids/mechsplit.txt \
        --standard-test-ids-file enzymeforge_v2/ablation/ids/standard.txt \
        --log-level INFO \
        2>&1 | tee "$OUTDIR/multiseed/gated_seed${SEED}.log" &

    # Wait for both to finish before starting next seed
    wait
done
echo "[1/8] Multi-seed training DONE"
