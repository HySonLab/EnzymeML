#!/usr/bin/env bash
# Train gated_baseline on the standard split for seeds 43 and 44.
#
# Fills the gap behind the Discussion's "gated fusion is independently
# beneficial on the standard split" claim, which currently has only seed 42
# (reports/ablation_sweep_standard/gated_baseline/). Mirrors the invocation in
# scripts/robust_multiseed.sh so the three seeds are directly comparable.
#
# NOTE: run_sweep.py does not call seed_everything(); --seed only controls the
# train/val partition. These are three genuine runs, but not a controlled seed
# sweep, and re-running will not reproduce them exactly.
#
# Usage:
#   setsid bash scripts/run_gated_baseline_std_seeds.sh </dev/null \
#       >reports/reviewer_experiments/gated_baseline_std.log 2>&1 &
#   disown

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

STD_DIR="reports/reviewer_experiments/multiseed_standard"
TRAIN_STD="enzymeforge_v2/ablation/ids/train_standard.txt"
TEST_STD="enzymeforge_v2/ablation/ids/standard.txt"
ROW="gated_baseline"
GPU="${GPU:-1}"

# MEMORY CONSTRAINT — this OOD JupyterLab SLURM step has a HARD 64 GiB cgroup
# (/sys/fs/cgroup/memory/slurm/uid_*/job_*/step_batch/memory.limit_in_bytes).
# V2Record lazy-loads embeddings but keeps `structure` and `cofactor` resident,
# so the parent sits at ~8 GiB and each forked DataLoader worker can add up to
# that again as Python refcounting breaks copy-on-write. 4 workers is ~39 GiB
# worst case; 8 would risk ~70 GiB and OOM-kill the whole session, not just
# this run. Do not raise WORKERS without re-checking the cgroup headroom.
WORKERS="${WORKERS:-4}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

for seed in 43 44; do
    outdir="${STD_DIR}/${ROW}_seed${seed}"
    done_file="${outdir}/${ROW}/metrics.json"

    if [[ -f "$done_file" ]]; then
        log "SKIP ${ROW}/seed${seed} (already done)"
        continue
    fi

    mkdir -p "$outdir"
    log "START ${ROW}/seed${seed} -> cuda:${GPU}"

    python -u -m enzymeforge_v2.ablation.run_sweep \
        --row "$ROW" \
        --seed "$seed" \
        --device "cuda:${GPU}" \
        --epochs 50 \
        --batch-size 16 \
        --gradient-accumulation-steps 4 \
        --num-workers "$WORKERS" \
        --output-dir "$outdir" \
        --train-uniprot-ids-file "$TRAIN_STD" \
        --standard-test-ids-file "$TEST_STD" \
        --log-level INFO \
        >> "${outdir}/train.log" 2>&1
    rc=$?

    if [[ -f "$done_file" ]]; then
        log "DONE ${ROW}/seed${seed} (exit=${rc})"
    else
        log "FAIL ${ROW}/seed${seed} (exit=${rc}) - see ${outdir}/train.log"
    fi
done

log "=== finished ==="
