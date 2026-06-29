#!/usr/bin/env bash
# scripts/monitor_multiseed.sh — Poll multi-seed training and auto-collect when done.
#
# Usage:
#   bash scripts/monitor_multiseed.sh        # poll every 5 min
#   bash scripts/monitor_multiseed.sh 120    # poll every 2 min
#
# When all seeds finish, runs collect_multiseed.py --apply automatically.

set -euo pipefail
cd "$(dirname "$0")/.."

INTERVAL="${1:-300}"  # seconds between checks, default 5 min
SEED43_METRICS="reports/reviewer_experiments/multiseed/seed43/ar_scalar_forgeas/metrics.json"
SEED44_METRICS="reports/reviewer_experiments/multiseed/seed44/ar_scalar_forgeas/metrics.json"
SEED42_METRICS="reports/ablation_sweep_mechsplit/ar_scalar_forgeas/metrics.json"

echo "=== Monitoring multi-seed training (check every ${INTERVAL}s) ==="

while true; do
    n_done=0
    [[ -f "$SEED42_METRICS" ]] && ((n_done++))
    [[ -f "$SEED43_METRICS" ]] && ((n_done++))
    [[ -f "$SEED44_METRICS" ]] && ((n_done++))

    ts=$(date '+%H:%M:%S')

    if [[ $n_done -eq 3 ]]; then
        echo "[$ts] All 3 seeds complete! Collecting results..."
        python3 scripts/collect_multiseed.py --apply
        echo "[$ts] Done. Exiting monitor."
        exit 0
    fi

    # Show progress
    status=""
    for seed in 43 44; do
        log="reports/reviewer_experiments/multiseed/seed${seed}.log"
        if [[ -f "$log" ]]; then
            epoch=$(grep -oP 'epoch \K\d+' "$log" 2>/dev/null | tail -1 || echo "?")
            status="${status} seed${seed}:epoch${epoch}"
        fi
    done

    echo "[$ts] ${n_done}/3 seeds done.${status}"
    sleep "$INTERVAL"
done
