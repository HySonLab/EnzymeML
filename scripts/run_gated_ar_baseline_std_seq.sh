#!/usr/bin/env bash
# Sequential driver: gated_ar_baseline standard seeds 43 & 44, ONE AT A TIME,
# via run_v2_sweep.sh (num_workers=0) to stay under the 64GB cgroup.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=reports/reviewer_experiments/multiseed_standard
log(){ echo "[$(date '+%F %T')] $*"; }
for seed in 43 44; do
  d="$OUT/gated_ar_baseline_seed${seed}"
  m="$d/gated_ar_baseline/metrics.json"
  if [ -f "$m" ]; then log "seed $seed already done, skip"; continue; fi
  rm -f reports/.sweep_pids/standard.pid
  log "START seed $seed via run_v2_sweep.sh (50 epochs, num_workers=0, cuda:0)"
  V2_EPOCHS=50 V2_NUM_WORKERS=0 V2_BATCH_SIZE=16 \
    bash scripts/run_v2_sweep.sh start --split standard --row gated_ar_baseline \
      --seed "$seed" --gpu 0 --output-dir "$d"
  # wrapper backgrounds python; poll until metrics appears or the process dies
  pid=$(cat reports/.sweep_pids/standard.pid 2>/dev/null || echo "")
  log "  tracking pid=$pid"
  while [ ! -f "$m" ]; do
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
      sleep 5
      [ -f "$m" ] && break
      log "FAILED seed $seed — process $pid gone, no metrics"; break
    fi
    sleep 60
  done
  [ -f "$m" ] && log "DONE seed $seed"
done
log "=== SEQUENTIAL DRIVER COMPLETE ==="
