#!/usr/bin/env bash
# Budget-matched control for main-text Table 3's "+AR vs base" delta.
#
# That delta compares ar_baseline (50 epochs, patience 8) against
# baseline_no_forgeas, which ran at 60/5 for seed 42 and 30/5 for seeds 43/44.
# The caption therefore reports it as an upper bound on the AR head's own
# contribution. This runs the concat baseline at the AR rows' budget so the pair
# is matched and the delta becomes a clean attribution.
#
# Requires the --patience flag on run_sweep (baseline_no_forgeas pins no patience
# of its own, so the CLI value survives _apply_overrides).
#
# Usage: bash scripts/run_budget_matched_baseline.sh
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"

ROW=baseline_no_forgeas
OUT=reports/reviewer_experiments/budget_matched
TRAIN=enzymeforge_v2/ablation/ids/train_mechsplit.txt
MECH=enzymeforge_v2/ablation/ids/mechsplit.txt
STD=enzymeforge_v2/ablation/ids/standard.txt
GPUS=(cuda:0 cuda:1)
mkdir -p "$OUT"

launch() {  # $1 seed  $2 device
  local d="$OUT/${ROW}_seed$1"; mkdir -p "$d"
  if [[ -f "$d/$ROW/metrics.json" ]]; then echo "  seed$1: done, skipping"; return; fi
  echo "  seed$1 -> $2"
  nohup python -u -m enzymeforge_v2.ablation.run_sweep \
    --row "$ROW" --seed "$1" --device "$2" \
    --epochs 50 --patience 8 \
    --batch-size 16 --gradient-accumulation-steps 4 \
    --output-dir "$d" \
    --train-uniprot-ids-file "$TRAIN" \
    --mechsplit-test-ids-file "$MECH" \
    --standard-test-ids-file "$STD" \
    --log-level WARNING > "$d/train.log" 2>&1 &
}

# Two slots, three jobs: fill both, then take the next slot that frees.
launch 42 "${GPUS[0]}"
launch 43 "${GPUS[1]}"
while [[ $(pgrep -fc "run_sweep.*$ROW" || true) -ge 2 ]]; do sleep 60; done
launch 44 "${GPUS[0]}"
wait
echo "all three budget-matched runs finished"
