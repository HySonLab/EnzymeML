#!/bin/bash
# ============================================================================
# EnzymeForge: Parallel Ablation (2 GPUs)
# ============================================================================
# Runs standard-split on GPU 0 and mechsplit on GPU 1 in parallel.
# Each GPU runs experiments sequentially within its split.
#
# Usage:
#   bash enzymeforge/scripts/run_ablation_parallel.sh
# ============================================================================

set -euo pipefail

CONFIG="enzymeforge/configs/enzymeforge_config.yaml"
mkdir -p enzymeforge/logs

run() {
    local gpu=$1 variant=$2 split=$3 tag=$4
    local extra_args=""

    # EDL needs evidential_head in model config — handled by separate config
    echo "[GPU ${gpu}] ${tag} / ${split}"
    CUDA_VISIBLE_DEVICES=${gpu} python -m enzymeforge.train.train_enzymeforge \
        --config "${CONFIG}" \
        --variant "${variant}" \
        --split "${split}" \
        --run-tag "${tag}" \
        --device cuda:0 \
        2>&1 | tee "enzymeforge/logs/${tag}_${split}.log"
}

# GPU 0: Standard split
(
    echo "=== GPU 0: Standard Split ==="
    run 0 enzymeforge_ar standard cofocal
    run 0 enzymeforge_ar standard mechcon
    run 0 enzymeforge_ar standard hiersmooth
    run 0 enzymeforge_ar standard combined
    echo "=== GPU 0: Done ==="
) &
PID0=$!

# GPU 1: MechSplit
(
    echo "=== GPU 1: MechSplit ==="
    run 1 enzymeforge_ar mechsplit cofocal
    run 1 enzymeforge_ar mechsplit mechcon
    run 1 enzymeforge_ar mechsplit hiersmooth
    run 1 enzymeforge_ar mechsplit combined
    echo "=== GPU 1: Done ==="
) &
PID1=$!

echo "Standard split running on GPU 0 (PID ${PID0})"
echo "MechSplit running on GPU 1 (PID ${PID1})"
echo "Waiting for both to finish..."

wait ${PID0}
echo "GPU 0 finished."
wait ${PID1}
echo "GPU 1 finished."

echo ""
echo "=== All ablation experiments complete ==="
echo "Note: EDL experiments require model.evidential_head: true in config."
echo "Run separately with: --variant enzymeforge (not _ar) and edited config."
