#!/usr/bin/env bash
# scripts/run_all_reviewer_seeds.sh — Master orchestrator for all multi-seed experiments.
#
# Phase 1: Wait for 4-row MechSplit batch (already running via run_all_multiseed.sh)
# Phase 1b: Run fresh ar_scalar_forgeas seeds 43+44 on freed GPUs
# Phase 2: Standard multi-seed (all 5 rows, seeds 43+44)
# Phase 3: Collect everything and update paper
#
# Usage:
#   nohup bash scripts/run_all_reviewer_seeds.sh > reports/reviewer_experiments/master_orchestrator.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/.."

MECH_DIR="reports/reviewer_experiments/multiseed"
STD_DIR="reports/reviewer_experiments/multiseed_standard"
ROWS_4="baseline_no_forgeas ar_baseline gated_forgeas gated_ar_forgeas"
ROWS_ALL="baseline_no_forgeas ar_baseline ar_scalar_forgeas gated_forgeas gated_ar_forgeas"

echo "[$(date)] === Master orchestrator started ==="

# === Phase 1: Wait for 4-row MechSplit batch (8 seed-row combos) ===
echo "[$(date '+%H:%M:%S')] Phase 1: Waiting for 4-row MechSplit batch..."
while true; do
    done=0
    for row in $ROWS_4; do
        for seed in 43 44; do
            f="${MECH_DIR}/${row}_seed${seed}/${row}/metrics.json"
            [[ -f "$f" ]] && done=$((done + 1))
        done
    done
    if [[ $done -eq 8 ]]; then
        echo "[$(date '+%H:%M:%S')] 4-row batch: 8/8 done!"
        break
    fi
    echo "[$(date '+%H:%M:%S')] 4-row batch: ${done}/8 done. Sleeping 5 min..."
    sleep 300
done

# === Phase 1b: Run fresh ar_scalar_forgeas seeds ===
echo ""
echo "[$(date '+%H:%M:%S')] Phase 1b: Running fresh ar_scalar_forgeas seeds 43+44..."
bash scripts/run_ar_scalar_fresh.sh

# === Phase 2: Standard-split multi-seed ===
echo ""
echo "[$(date '+%H:%M:%S')] Phase 2: Starting Standard-split multi-seed (5 rows)..."
bash scripts/run_standard_multiseed.sh

# === Phase 3: Collect all results ===
echo ""
echo "[$(date '+%H:%M:%S')] Phase 3: Collecting all results and updating paper..."

# Verify all 30 seed-row combos exist
total=0
for row in $ROWS_ALL; do
    for seed in 42 43 44; do
        for split_dir in "reports/ablation_sweep_mechsplit" "reports/ablation_sweep_standard"; do
            if [[ "$seed" == "42" ]]; then
                [[ -f "${split_dir}/${row}/metrics.json" ]] && ((total++))
            fi
        done
        if [[ "$seed" != "42" ]]; then
            [[ -f "${MECH_DIR}/${row}_seed${seed}/${row}/metrics.json" ]] && ((total++))
            [[ -f "${STD_DIR}/${row}_seed${seed}/${row}/metrics.json" ]] && ((total++))
        fi
    done
done
echo "[$(date '+%H:%M:%S')] Total metrics files: ${total}/30"

python3 scripts/collect_all_multiseed.py --apply

echo ""
echo "[$(date)] === All reviewer multi-seed experiments complete ==="
