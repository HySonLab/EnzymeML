#!/usr/bin/env bash
# scripts/run_after_gearnet.sh — Wait for GearNet ablation, collect results,
# then run all multi-seed experiments and collect those too.
#
# Usage:
#   nohup bash scripts/run_after_gearnet.sh > reports/reviewer_experiments/orchestrator.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/.."

M2="reports/reviewer_experiments/gearnet_ablation/2layer/gearnet_2layer/metrics.json"
M3="reports/reviewer_experiments/gearnet_ablation/3layer/gearnet_3layer/metrics.json"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Orchestrator started ==="

# === Phase 1: Wait for GearNet ablation ===
echo "[$(date '+%H:%M:%S')] Phase 1: Waiting for GearNet ablation..."
while true; do
    n=0
    [[ -f "$M2" ]] && ((n++))
    [[ -f "$M3" ]] && ((n++))
    if [[ $n -eq 2 ]]; then
        echo "[$(date '+%H:%M:%S')] GearNet ablation complete!"
        break
    fi
    echo "[$(date '+%H:%M:%S')] GearNet: ${n}/2 done. Sleeping 2 min..."
    sleep 120
done

# Collect GearNet results
echo "[$(date '+%H:%M:%S')] Collecting GearNet results..."
python3 scripts/collect_gearnet.py --apply

# === Phase 2: Run all multi-seed experiments ===
echo ""
echo "[$(date '+%H:%M:%S')] Phase 2: Starting multi-seed for all key rows..."
bash scripts/run_all_multiseed.sh

# === Phase 3: Collect all multi-seed results ===
echo ""
echo "[$(date '+%H:%M:%S')] Phase 3: Collecting all multi-seed results..."
python3 scripts/collect_all_multiseed.py --apply

echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === All reviewer experiments complete ==="
echo "  GearNet ablation: collected"
echo "  Multi-seed (5 rows × 3 seeds): collected"
echo "  Paper updated: EnzymeForge_revised.docx + Supplementary"
