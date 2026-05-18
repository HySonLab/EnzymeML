#!/usr/bin/env bash
# Train remaining v2 rows on GPU 1 for the fair comparison.
set -euo pipefail
cd "$(dirname "$0")/.."

DEVICE="cuda:1"
OUTPUT_DIR="reports/fair_comparison_sweep"
TRAIN_IDS="enzymeforge_v2/ablation/ids/standard_graphec_subset_train.txt"
TEST_IDS="enzymeforge_v2/ablation/ids/standard_graphec_subset_test.txt"

ROWS=(
    gated_ar_forgeas
    gated_forgeas
)

for row in "${ROWS[@]}"; do
    echo "--- Training row: ${row} on ${DEVICE} ---"
    python -u -m enzymeforge_v2.ablation.run_sweep \
        --row "${row}" \
        --output-dir "${OUTPUT_DIR}" \
        --train-uniprot-ids-file "${TRAIN_IDS}" \
        --standard-test-ids-file "${TEST_IDS}" \
        --device "${DEVICE}" \
        --epochs 50 \
        --batch-size 16 \
        --gradient-accumulation-steps 4 \
        --num-workers 2 \
        --seed 42
    echo ""
done

echo "=== GPU 1 rows done ==="
