#!/usr/bin/env bash
# Sequential driver: gated_baseline (gated-only) MechSplit seeds 43 & 44,
# ONE AT A TIME via run_v2_sweep.sh (num_workers=0), to complete Table 3 at n=3.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=reports/reviewer_experiments/multiseed
log(){ echo "[$(date '+%F %T')] $*"; }
for seed in 43 44; do
  d="$OUT/gated_baseline_seed${seed}"
  m="$d/gated_baseline/metrics.json"
  if [ -f "$m" ]; then log "seed $seed already done, skip"; continue; fi
  rm -f reports/.sweep_pids/mechsplit.pid
  log "START gated_baseline seed $seed via run_v2_sweep.sh (30 epochs, num_workers=0, cuda:0)"
  V2_EPOCHS=30 V2_NUM_WORKERS=0 V2_BATCH_SIZE=16 \
    bash scripts/run_v2_sweep.sh start --split mechsplit --row gated_baseline \
      --seed "$seed" --gpu 0 --output-dir "$d"
  pid=$(cat reports/.sweep_pids/mechsplit.pid 2>/dev/null || echo "")
  log "  tracking pid=$pid"
  while [ ! -f "$m" ]; do
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
      sleep 5; [ -f "$m" ] && break
      log "FAILED seed $seed — process $pid gone, no metrics"; break
    fi
    sleep 60
  done
  [ -f "$m" ] && log "DONE seed $seed"
done
log "=== GATED_BASELINE MECHSPLIT DRIVER COMPLETE ==="
