#!/usr/bin/env bash
# Monitor GearNet layer ablation and auto-collect when done.
set -euo pipefail
cd "$(dirname "$0")/.."

INTERVAL="${1:-300}"
M2="reports/reviewer_experiments/gearnet_ablation/2layer/gearnet_2layer/metrics.json"
M3="reports/reviewer_experiments/gearnet_ablation/3layer/gearnet_3layer/metrics.json"
M1="reports/ablation_sweep_mechsplit/ar_scalar_forgeas/metrics.json"

echo "=== Monitoring GearNet ablation (every ${INTERVAL}s) ==="

while true; do
    n=0
    [[ -f "$M1" ]] && ((n++))
    [[ -f "$M2" ]] && ((n++))
    [[ -f "$M3" ]] && ((n++))

    ts=$(date '+%H:%M:%S')

    if [[ $n -eq 3 ]]; then
        echo "[$ts] All 3 configs done! Collecting..."
        python3 scripts/collect_gearnet.py --apply
        echo "[$ts] Done."
        exit 0
    fi

    echo "[$ts] ${n}/3 done."
    sleep "$INTERVAL"
done
