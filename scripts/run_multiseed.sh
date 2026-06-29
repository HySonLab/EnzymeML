#!/usr/bin/env bash
# scripts/run_multiseed.sh — Run multi-seed experiments for reviewer response.
#
# Usage:
#   bash scripts/run_multiseed.sh
#
# Runs ar_scalar_forgeas with seeds 43 and 44 on GPUs 0 and 1.
# Seed 42 results already exist in reports/ablation_sweep_mechsplit/.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

OUTDIR="reports/reviewer_experiments/multiseed"
mkdir -p "$OUTDIR"

TRAIN_IDS="enzymeforge_v2/ablation/ids/train_mechsplit.txt"
TEST_IDS="enzymeforge_v2/ablation/ids/mechsplit.txt"
STD_IDS="enzymeforge_v2/ablation/ids/standard.txt"
ROW="ar_scalar_forgeas"

echo "=== Multi-seed experiment: $ROW (seeds 43, 44) ==="
echo "  Output: $OUTDIR"

# Seed 43 on GPU 0
echo "  Starting seed 43 on cuda:0..."
setsid python -u -m enzymeforge_v2.ablation.run_sweep \
    --row "$ROW" \
    --seed 43 \
    --device cuda:0 \
    --epochs 50 \
    --batch-size 16 \
    --gradient-accumulation-steps 4 \
    --output-dir "${OUTDIR}/seed43" \
    --train-uniprot-ids-file "$TRAIN_IDS" \
    --mechsplit-test-ids-file "$TEST_IDS" \
    --standard-test-ids-file "$STD_IDS" \
    --log-level WARNING \
    > "${OUTDIR}/seed43.log" 2>&1 &
PID43=$!
echo "  seed 43 PID: $PID43"

# Seed 44 on GPU 1
echo "  Starting seed 44 on cuda:1..."
setsid python -u -m enzymeforge_v2.ablation.run_sweep \
    --row "$ROW" \
    --seed 44 \
    --device cuda:1 \
    --epochs 50 \
    --batch-size 16 \
    --gradient-accumulation-steps 4 \
    --output-dir "${OUTDIR}/seed44" \
    --train-uniprot-ids-file "$TRAIN_IDS" \
    --mechsplit-test-ids-file "$TEST_IDS" \
    --standard-test-ids-file "$STD_IDS" \
    --log-level WARNING \
    > "${OUTDIR}/seed44.log" 2>&1 &
PID44=$!
echo "  seed 44 PID: $PID44"

echo ""
echo "  Both seeds running. Monitor with:"
echo "    tail -f ${OUTDIR}/seed43.log"
echo "    tail -f ${OUTDIR}/seed44.log"
echo ""
echo "  PIDs: $PID43 (seed43), $PID44 (seed44)"
echo "  Saved PIDs to ${OUTDIR}/pids.txt"
echo "$PID43 $PID44" > "${OUTDIR}/pids.txt"
