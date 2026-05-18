#!/usr/bin/env bash
# scripts/run_v1_paper.sh — run the 4 essential v1 experiments for the paper.
#
# Trains: baseline × {standard, mechsplit} + enzymeforge × {standard, mechsplit}
# One seed (42), ~4 runs total.
#
# Usage:
#   bash scripts/run_v1_paper.sh start [--gpu N]     # launch on specified GPU
#   bash scripts/run_v1_paper.sh status               # check progress
#   bash scripts/run_v1_paper.sh logs                  # tail log
#   bash scripts/run_v1_paper.sh stop                  # kill running process
#   bash scripts/run_v1_paper.sh results               # show metrics from checkpoints

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG="${PROJECT_ROOT}/enzymeforge/configs/enzymeforge_config.yaml"
CHECKPOINT_BASE="${PROJECT_ROOT}/enzymeforge/checkpoints"
LOG_DIR="${PROJECT_ROOT}/reports"
PID_FILE="${LOG_DIR}/.v1_paper.pid"
LOG_FILE="${LOG_DIR}/v1_paper.log"

SEED=42
GPU=0

log() { echo "[v1-paper] $(date +%H:%M:%S) $*"; }
die() { echo "[v1-paper] ERROR: $*" >&2; exit 1; }

_is_running() {
    [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null
}

# The 4 essential paper runs
VARIANTS=(baseline baseline enzymeforge enzymeforge)
SPLITS=(standard mechsplit standard mechsplit)

cmd_start() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --gpu) GPU="$2"; shift 2 ;;
            *)     die "Unknown arg: $1" ;;
        esac
    done

    if _is_running; then
        die "Already running (PID $(cat "$PID_FILE")). Use 'stop' first."
    fi

    mkdir -p "$LOG_DIR"

    log "Starting 4 v1 paper runs on cuda:${GPU}"
    log "  Log: ${LOG_FILE}"

    setsid bash -c '
        set -euo pipefail
        PROJECT_ROOT="'"$PROJECT_ROOT"'"
        CONFIG="'"$CONFIG"'"
        CHECKPOINT_BASE="'"$CHECKPOINT_BASE"'"
        GPU="'"$GPU"'"
        SEED='"$SEED"'

        VARIANTS=(baseline baseline enzymeforge enzymeforge)
        SPLITS=(standard mechsplit standard mechsplit)

        for i in "${!VARIANTS[@]}"; do
            variant="${VARIANTS[$i]}"
            split="${SPLITS[$i]}"
            ckpt="${CHECKPOINT_BASE}/${variant}/${split}/seed_${SEED}/best.pt"

            # Skip if already completed (epoch >= 29 or early stopped)
            if [[ -f "$ckpt" ]]; then
                info=$(python3 -c "
import torch, sys
c = torch.load(sys.argv[1], map_location=\"cpu\", weights_only=False)
print(c.get(\"epoch\", -1), c.get(\"early_stopped\", False))
" "$ckpt" 2>/dev/null || echo "-1 False")
                epoch=$(echo "$info" | awk "{print \$1}")
                es=$(echo "$info" | awk "{print \$2}")
                if (( epoch >= 99 )) || [[ "$es" == "True" ]]; then
                    echo "[$(date +%H:%M:%S)] SKIP ${variant}/${split} (epoch=$((epoch+1)), early_stopped=$es)"
                    continue
                fi
                echo "[$(date +%H:%M:%S)] RESUME ${variant}/${split} from epoch $((epoch+1))"
                resume_flag="--resume"
            else
                resume_flag=""
            fi

            echo "[$(date +%H:%M:%S)] START [$((i+1))/4] ${variant}/${split}"
            t_start=$(date +%s)

            python -m enzymeforge.train.train_enzymeforge \
                --config "$CONFIG" \
                --variant "$variant" \
                --split "$split" \
                --seed "$SEED" \
                --device "cuda:${GPU}" \
                ${resume_flag} || {
                echo "[$(date +%H:%M:%S)] FAIL ${variant}/${split}"
                continue
            }

            elapsed=$(( $(date +%s) - t_start ))
            echo "[$(date +%H:%M:%S)] DONE ${variant}/${split} (${elapsed}s)"
        done

        echo "[$(date +%H:%M:%S)] All v1 paper runs complete."
    ' > "$LOG_FILE" 2>&1 &

    disown $!
    echo $! > "$PID_FILE"
    log "  PID: $(cat "$PID_FILE")"
}

cmd_status() {
    echo ""
    echo "=== v1 Paper Runs Status ==="
    echo ""
    if _is_running; then
        local pid elapsed current
        pid=$(cat "$PID_FILE")
        elapsed=$(ps -o etime= -p "$pid" 2>/dev/null | tr -d ' ')
        current=$(grep -oP '(START|DONE|SKIP|FAIL) .+' "$LOG_FILE" 2>/dev/null | tail -1)
        echo "  Status: RUNNING  pid=${pid}  elapsed=${elapsed}"
        echo "  Latest: ${current:-?}"
    elif [[ -f "$PID_FILE" ]]; then
        echo "  Status: FINISHED"
        rm -f "$PID_FILE"
    else
        echo "  Status: NOT STARTED"
    fi

    echo ""
    echo "  Checkpoints:"
    for i in "${!VARIANTS[@]}"; do
        local variant="${VARIANTS[$i]}"
        local split="${SPLITS[$i]}"
        local ckpt="${CHECKPOINT_BASE}/${variant}/${split}/seed_${SEED}/best.pt"
        if [[ -f "$ckpt" ]]; then
            local info
            info=$(python3 -c "
import torch, sys
c = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
print(f\"epoch={c.get('epoch',-1)+1} best_f1={c.get('best_f1',0):.4f} early_stopped={c.get('early_stopped',False)}\")
" "$ckpt" 2>/dev/null || echo "?")
            echo "    ${variant}/${split}: ${info}"
        else
            echo "    ${variant}/${split}: MISSING"
        fi
    done
    echo ""
}

cmd_logs() {
    local lines="${1:-50}"
    [[ -f "$LOG_FILE" ]] || die "No log file: $LOG_FILE"
    tail -n "$lines" "$LOG_FILE"
}

cmd_stop() {
    if _is_running; then
        local pid
        pid=$(cat "$PID_FILE")
        log "Killing v1 paper run (PID ${pid})"
        kill "$pid" 2>/dev/null || true
        # Also kill child python processes
        pkill -P "$pid" 2>/dev/null || true
        rm -f "$PID_FILE"
    else
        log "Not running"
    fi
}

cmd_results() {
    echo ""
    echo "=== v1 Paper Results ==="
    printf "%-20s %-12s %8s %8s %8s\n" "variant" "split" "epoch" "best_f1" "status"
    echo "-------------------------------------------------------------"
    for i in "${!VARIANTS[@]}"; do
        local variant="${VARIANTS[$i]}"
        local split="${SPLITS[$i]}"
        local ckpt="${CHECKPOINT_BASE}/${variant}/${split}/seed_${SEED}/best.pt"
        if [[ -f "$ckpt" ]]; then
            python3 -c "
import torch, sys
c = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
ep = c.get('epoch', -1) + 1
f1 = c.get('best_f1', 0)
es = 'early_stop' if c.get('early_stopped', False) else 'completed' if ep >= 100 else 'partial'
print(f'${variant:<20s} ${split:<12s} {ep:8d} {f1:8.4f} {es}')
" "$ckpt" 2>/dev/null || printf "%-20s %-12s %8s %8s %8s\n" "$variant" "$split" "?" "?" "error"
        else
            printf "%-20s %-12s %8s %8s %8s\n" "$variant" "$split" "-" "-" "missing"
        fi
    done
    echo ""
}

CMD="${1:-help}"
shift || true

case "$CMD" in
    start)   cmd_start "$@" ;;
    status)  cmd_status ;;
    logs)    cmd_logs "$@" ;;
    stop)    cmd_stop ;;
    results) cmd_results ;;
    help|--help|-h)
        echo "Usage: bash scripts/run_v1_paper.sh <command> [options]"
        echo ""
        echo "Commands:"
        echo "  start [--gpu N]  — launch 4 essential v1 runs (default GPU 0)"
        echo "  status           — check progress and checkpoints"
        echo "  logs [-n LINES]  — tail the log"
        echo "  stop             — kill running process"
        echo "  results          — print metrics from checkpoints"
        ;;
    *)
        die "Unknown command: $CMD"
        ;;
esac
