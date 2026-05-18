#!/usr/bin/env bash
# Run 3 extended-epoch MechSplit rows sequentially on GPU 1.
# mechcon_forgeas: 30→60 epochs
# baseline_no_forgeas: 30→60 epochs
# ar_baseline: 50→80 epochs (via row override in rows.py)
set -euo pipefail

cd "$(dirname "$0")/.."

wait_for_finish() {
    local split="$1"
    local pidfile="reports/.sweep_pids/${split}.pid"
    while [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; do
        sleep 30
    done
    echo "[extended] $(date +%H:%M:%S) $split sweep finished"
}

# Row 1: mechcon_forgeas (already launched externally, just wait)
echo "[extended] $(date +%H:%M:%S) Waiting for mechcon_forgeas to finish..."
wait_for_finish mechsplit

# Row 2: baseline_no_forgeas (60 epochs)
echo "[extended] $(date +%H:%M:%S) Starting baseline_no_forgeas (60 epochs)..."
rm -f reports/.sweep_pids/mechsplit.pid 2>/dev/null
V2_EPOCHS=60 bash scripts/run_v2_sweep.sh start --split mechsplit --row baseline_no_forgeas --gpu 1
wait_for_finish mechsplit

# Row 3: ar_baseline (80 epochs, set in rows.py override)
echo "[extended] $(date +%H:%M:%S) Starting ar_baseline (80 epochs)..."
rm -f reports/.sweep_pids/mechsplit.pid 2>/dev/null
V2_EPOCHS=60 bash scripts/run_v2_sweep.sh start --split mechsplit --row ar_baseline --gpu 1
wait_for_finish mechsplit

echo "[extended] $(date +%H:%M:%S) All 3 extended rows complete!"
echo "[extended] Check results: bash scripts/run_v2_sweep.sh results"
