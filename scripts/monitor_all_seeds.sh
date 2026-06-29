#!/usr/bin/env bash
# Monitor ALL multi-seed runs (MechSplit + Standard) and auto-collect when done.
set -euo pipefail
cd "$(dirname "$0")/.."

MECH_DIR="reports/reviewer_experiments/multiseed"
STD_DIR="reports/reviewer_experiments/multiseed_standard"
ROWS="ar_scalar_forgeas baseline_no_forgeas ar_baseline gated_forgeas gated_ar_forgeas"
SEEDS="42 43 44"
TOTAL=30  # 5 rows × 3 seeds × 2 splits

echo "[$(date)] === Monitoring all multi-seed: ${TOTAL} total (MechSplit + Standard) ==="

while true; do
    mech_done=0
    std_done=0

    for row in $ROWS; do
        for seed in $SEEDS; do
            # MechSplit
            if [[ "$seed" == "42" ]]; then
                f="reports/ablation_sweep_mechsplit/${row}/metrics.json"
            else
                f="${MECH_DIR}/${row}_seed${seed}/${row}/metrics.json"
            fi
            [[ -f "$f" ]] && ((mech_done++))

            # Standard
            if [[ "$seed" == "42" ]]; then
                f="reports/ablation_sweep_standard/${row}/metrics.json"
            else
                f="${STD_DIR}/${row}_seed${seed}/${row}/metrics.json"
            fi
            [[ -f "$f" ]] && ((std_done++))
        done
    done

    total_done=$((mech_done + std_done))
    ts=$(date '+%Y-%m-%d %H:%M:%S')
    echo "[$ts] MechSplit: ${mech_done}/15, Standard: ${std_done}/15, Total: ${total_done}/${TOTAL}"

    if [[ $total_done -eq $TOTAL ]]; then
        echo "[$ts] ALL DONE! Collecting results..."
        python3 scripts/collect_all_multiseed.py --apply
        echo "[$ts] Paper updated. Exiting."
        exit 0
    fi

    # Also trigger partial collection when MechSplit is fully done
    if [[ $mech_done -eq 15 ]] && [[ $std_done -lt 15 ]]; then
        echo "[$ts] MechSplit complete (${mech_done}/15). Standard still running (${std_done}/15)."
        # Save partial results
        python3 scripts/collect_all_multiseed.py 2>/dev/null || true
    fi

    sleep 300
done
