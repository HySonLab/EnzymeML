#!/usr/bin/env bash
# Train v2 rows on the GraphEC feature subset (34,467 train proteins)
# for a fair architecture-only comparison with pretrained GraphEC.
#
# Usage:
#   bash scripts/run_fair_comparison_training.sh        # run all rows
#   bash scripts/run_fair_comparison_training.sh status  # check progress
#   bash scripts/run_fair_comparison_training.sh eval    # run fair_comparison.py on results

set -euo pipefail
cd "$(dirname "$0")/.."

GPU="${FAIR_GPU:-0}"
DEVICE="cuda:${GPU}"
OUTPUT_DIR="reports/fair_comparison_sweep"
TRAIN_IDS="enzymeforge_v2/ablation/ids/standard_graphec_subset_train.txt"
TEST_IDS="enzymeforge_v2/ablation/ids/standard_graphec_subset_test.txt"

# Rows to train (best from standard sweep + baseline)
ROWS=(
    baseline_no_forgeas
    gated_ar_baseline
    gated_ar_forgeas
    gated_forgeas
)

case "${1:-run}" in
    status)
        echo "=== Fair comparison training status ==="
        for row in "${ROWS[@]}"; do
            dir="${OUTPUT_DIR}/${row}"
            if [ -f "${dir}/metrics.json" ]; then
                echo "  ${row}: DONE"
                python3 -c "
import json
m = json.load(open('${dir}/metrics.json'))
e = m.get('eval', {}).get('standard', {})
if e:
    print(f'    acc={e[\"accuracy\"]:.4f}  f1={e[\"macro_f1\"]:.4f}  acc_L1={e.get(\"acc_L1\",0):.4f}')
"
            elif [ -f "${dir}/checkpoint_resume.pt" ]; then
                echo "  ${row}: IN PROGRESS"
            else
                echo "  ${row}: NOT STARTED"
            fi
        done
        ;;
    eval)
        echo "=== Running fair comparison evaluation ==="
        python baselines/fair_comparison.py \
            --split standard --gpu "${GPU}" \
            --rows "${ROWS[@]}" \
            --output-dir reports/fair_comparison \
            --sweep-dir "${OUTPUT_DIR}"
        ;;
    run|"")
        echo "=== Training v2 on GraphEC subset (${TRAIN_IDS}) ==="
        echo "  Train IDs: $(wc -l < ${TRAIN_IDS}) proteins"
        echo "  Test IDs:  $(wc -l < ${TEST_IDS}) proteins"
        echo "  Device:    ${DEVICE}"
        echo "  Output:    ${OUTPUT_DIR}"
        echo ""

        for row in "${ROWS[@]}"; do
            echo "--- Training row: ${row} ---"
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

        echo "=== All rows done ==="
        ;;
    *)
        echo "Usage: $0 [run|status|eval]"
        exit 1
        ;;
esac
