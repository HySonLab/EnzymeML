#!/bin/bash
# ============================================================================
# EnzymeForge: Literature-Grounded Proposals — Full Ablation Matrix
# ============================================================================
# Runs ablation experiments for 4 proposals on standard + mechsplit splits.
# All experiments use the enzymeforge_ar variant as base (best current setup).
#
# Experiment matrix (12 runs):
#   - Base variants: enzymeforge_ar (no proposals)  [already done: Exp 1-8]
#   - +CofFocal only
#   - +MechCon only
#   - +HierSmooth only
#   - +EDL only
#   - +CofFocal+MechCon+HierSmooth (combined, no EDL)
#   × 2 splits (standard, mechsplit)
#
# Usage:
#   bash enzymeforge/scripts/run_ablation_proposals.sh [GPU_ID]
#   GPU_ID defaults to 0
# ============================================================================

set -euo pipefail

GPU=${1:-0}
CONFIG_DIR="enzymeforge/configs"
BASE_CONFIG="${CONFIG_DIR}/enzymeforge_config.yaml"

echo "=== EnzymeForge Proposals Ablation ==="
echo "GPU: ${GPU}"
echo "Base config: ${BASE_CONFIG}"
echo ""

# Helper: create a temporary config with proposal-specific overrides
create_config() {
    local name=$1
    shift
    local out="${CONFIG_DIR}/ablation_${name}.yaml"

    # Start from base config
    cp "${BASE_CONFIG}" "${out}"

    # Append overrides
    for override in "$@"; do
        echo "$override" >> "${out}"
    done

    echo "${out}"
}

# --- Experiment configs ---

# 1. CofFocal only
CFG_COFOCAL=$(create_config "cofocal" \
    "  cofactor_conditioned_focal: true" \
    "  cofocal_gamma_no_cof: 3.0" \
    "  stage2_epochs: 0")

# 2. MechCon only
CFG_MECHCON=$(create_config "mechcon" \
    "  mechcon_weight: 0.2" \
    "  mechcon_temperature: 0.07" \
    "  stage2_epochs: 0")

# 3. Hierarchy smoothing only
CFG_HIERSMOOTH=$(create_config "hiersmooth" \
    "  hierarchy_smooth_eps: 0.1" \
    "  stage2_epochs: 0")

# 4. EDL only (needs model.evidential_head: true — use base variant, not _ar)
CFG_EDL=$(create_config "edl" \
    "  edl_annealing_epochs: 10" \
    "  stage2_epochs: 0")

# 5. Combined: CofFocal + MechCon + HierSmooth
CFG_COMBINED=$(create_config "combined" \
    "  cofactor_conditioned_focal: true" \
    "  cofocal_gamma_no_cof: 3.0" \
    "  mechcon_weight: 0.2" \
    "  mechcon_temperature: 0.07" \
    "  hierarchy_smooth_eps: 0.1" \
    "  stage2_epochs: 0")

echo "Created ablation configs."
echo ""

# --- Run experiments ---
run_experiment() {
    local config=$1
    local variant=$2
    local split=$3
    local tag=$4

    echo ">>> Running: variant=${variant} split=${split} tag=${tag}"
    echo "    Config: ${config}"

    CUDA_VISIBLE_DEVICES=${GPU} python -m enzymeforge.train.train_enzymeforge \
        --config "${config}" \
        --variant "${variant}" \
        --split "${split}" \
        --run-tag "${tag}" \
        --device cuda:0 \
        2>&1 | tee "enzymeforge/logs/${tag}_${split}.log"

    echo ">>> Done: ${tag}_${split}"
    echo ""
}

# Create log dir
mkdir -p enzymeforge/logs

# --- Standard split experiments ---
echo "========== STANDARD SPLIT =========="
run_experiment "${CFG_COFOCAL}"    "enzymeforge_ar" "standard" "cofocal"
run_experiment "${CFG_MECHCON}"    "enzymeforge_ar" "standard" "mechcon"
run_experiment "${CFG_HIERSMOOTH}" "enzymeforge_ar" "standard" "hiersmooth"
# EDL uses base enzymeforge (not _ar, since EDL replaces classifier head)
run_experiment "${CFG_EDL}"        "enzymeforge"    "standard" "edl"
run_experiment "${CFG_COMBINED}"   "enzymeforge_ar" "standard" "combined"

# --- MechSplit experiments ---
echo "========== MECHSPLIT =========="
run_experiment "${CFG_COFOCAL}"    "enzymeforge_ar" "mechsplit" "cofocal"
run_experiment "${CFG_MECHCON}"    "enzymeforge_ar" "mechsplit" "mechcon"
run_experiment "${CFG_HIERSMOOTH}" "enzymeforge_ar" "mechsplit" "hiersmooth"
run_experiment "${CFG_EDL}"        "enzymeforge"    "mechsplit" "edl"
run_experiment "${CFG_COMBINED}"   "enzymeforge_ar" "mechsplit" "combined"

echo ""
echo "=== All ablation experiments complete ==="
echo "Logs saved to enzymeforge/logs/"
echo "Checkpoints saved to enzymeforge/checkpoints/"
