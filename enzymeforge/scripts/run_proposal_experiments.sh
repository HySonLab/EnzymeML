#!/bin/bash
# EnzymeForge Literature-Grounded Proposals — Experiments 9-18
# Run from EnzymeML/ root directory
#
# Usage:
#   bash enzymeforge/scripts/run_proposal_experiments.sh              # all 10 sequentially
#   bash enzymeforge/scripts/run_proposal_experiments.sh 9            # single experiment
#   bash enzymeforge/scripts/run_proposal_experiments.sh 9 10         # specific experiments
#   DEVICE=cuda:1 bash enzymeforge/scripts/run_proposal_experiments.sh 13 14
#
# Experiments (continue numbering from run_experiments.sh 1-8):
#   9   enzymeforge_ar + CofFocal        standard           (cofactor-conditioned focal loss)
#   10  enzymeforge_ar + CofFocal        mechsplit_expanded  (cofactor-conditioned focal loss)
#   11  enzymeforge_ar + MechCon         standard           (mechanism-level contrastive loss)
#   12  enzymeforge_ar + MechCon         mechsplit_expanded  (mechanism-level contrastive loss) *** KEY ***
#   13  enzymeforge_ar + HierSmooth      standard           (EC-hierarchy-aware label smoothing)
#   14  enzymeforge_ar + HierSmooth      mechsplit_expanded  (EC-hierarchy-aware label smoothing)
#   15  enzymeforge    + EDL             standard           (evidential deep learning head)
#   16  enzymeforge    + EDL             mechsplit_expanded  (evidential deep learning head)
#   17  enzymeforge_ar + Combined        standard           (CofFocal + MechCon + HierSmooth)
#   18  enzymeforge_ar + Combined        mechsplit_expanded  (CofFocal + MechCon + HierSmooth) *** KEY ***
#
# GPU: defaults to cuda:0, override with DEVICE=cuda:1

set -eo pipefail
cd "$(dirname "$0")/../.."  # cd to EnzymeML root

DEVICE="${DEVICE:-cuda:0}"
CFG_DIR="enzymeforge/configs"
EXPERIMENTS="${@:-9 10 11 12 13 14 15 16 17 18}"

mkdir -p enzymeforge/logs

echo "============================================"
echo "EnzymeForge Proposal Experiments (9-18)"
echo "Device: $DEVICE"
echo "Experiments: $EXPERIMENTS"
echo "============================================"

run_python() {
  # Run with unbuffered output so tee works in real time
  PYTHONUNBUFFERED=1 python "$@"
}

for exp in $EXPERIMENTS; do
  case $exp in
    9)
      echo ""
      echo "[Exp 9] EnzymeForge AR + CofFocal — standard split"
      echo "----------------------------------------------------"
      run_python -m enzymeforge.train.train_enzymeforge \
        --config $CFG_DIR/ablation_cofocal.yaml \
        --split standard \
        --variant enzymeforge_ar \
        --run-tag cofocal \
        --resume \
        --device $DEVICE \
        2>&1 | tee enzymeforge/logs/exp9_cofocal_standard.log
      ;;
    10)
      echo ""
      echo "[Exp 10] EnzymeForge AR + CofFocal — MechSplit expanded"
      echo "--------------------------------------------------------"
      run_python -m enzymeforge.train.train_enzymeforge \
        --config $CFG_DIR/ablation_cofocal.yaml \
        --split mechsplit_expanded \
        --variant enzymeforge_ar \
        --run-tag cofocal \
        --resume \
        --device $DEVICE \
        2>&1 | tee enzymeforge/logs/exp10_cofocal_mechsplit.log
      ;;
    11)
      echo ""
      echo "[Exp 11] EnzymeForge AR + MechCon — standard split"
      echo "----------------------------------------------------"
      run_python -m enzymeforge.train.train_enzymeforge \
        --config $CFG_DIR/ablation_mechcon.yaml \
        --split standard \
        --variant enzymeforge_ar \
        --run-tag mechcon \
        --resume \
        --device $DEVICE \
        2>&1 | tee enzymeforge/logs/exp11_mechcon_standard.log
      ;;
    12)
      echo ""
      echo "[Exp 12] EnzymeForge AR + MechCon — MechSplit expanded *** KEY EXPERIMENT ***"
      echo "------------------------------------------------------------------------------"
      run_python -m enzymeforge.train.train_enzymeforge \
        --config $CFG_DIR/ablation_mechcon.yaml \
        --split mechsplit_expanded \
        --variant enzymeforge_ar \
        --run-tag mechcon \
        --resume \
        --device $DEVICE \
        2>&1 | tee enzymeforge/logs/exp12_mechcon_mechsplit.log
      ;;
    13)
      echo ""
      echo "[Exp 13] EnzymeForge AR + HierSmooth — standard split"
      echo "------------------------------------------------------"
      run_python -m enzymeforge.train.train_enzymeforge \
        --config $CFG_DIR/ablation_hiersmooth.yaml \
        --split standard \
        --variant enzymeforge_ar \
        --run-tag hiersmooth \
        --resume \
        --device $DEVICE \
        2>&1 | tee enzymeforge/logs/exp13_hiersmooth_standard.log
      ;;
    14)
      echo ""
      echo "[Exp 14] EnzymeForge AR + HierSmooth — MechSplit expanded"
      echo "----------------------------------------------------------"
      run_python -m enzymeforge.train.train_enzymeforge \
        --config $CFG_DIR/ablation_hiersmooth.yaml \
        --split mechsplit_expanded \
        --variant enzymeforge_ar \
        --run-tag hiersmooth \
        --resume \
        --device $DEVICE \
        2>&1 | tee enzymeforge/logs/exp14_hiersmooth_mechsplit.log
      ;;
    15)
      echo ""
      echo "[Exp 15] EnzymeForge + EDL — standard split"
      echo "---------------------------------------------"
      run_python -m enzymeforge.train.train_enzymeforge \
        --config $CFG_DIR/ablation_edl.yaml \
        --split standard \
        --variant enzymeforge \
        --run-tag edl \
        --resume \
        --device $DEVICE \
        2>&1 | tee enzymeforge/logs/exp15_edl_standard.log
      ;;
    16)
      echo ""
      echo "[Exp 16] EnzymeForge + EDL — MechSplit expanded"
      echo "------------------------------------------------"
      run_python -m enzymeforge.train.train_enzymeforge \
        --config $CFG_DIR/ablation_edl.yaml \
        --split mechsplit_expanded \
        --variant enzymeforge \
        --run-tag edl \
        --resume \
        --device $DEVICE \
        2>&1 | tee enzymeforge/logs/exp16_edl_mechsplit.log
      ;;
    17)
      echo ""
      echo "[Exp 17] EnzymeForge AR + Combined (CofFocal+MechCon+HierSmooth) — standard split"
      echo "-----------------------------------------------------------------------------------"
      run_python -m enzymeforge.train.train_enzymeforge \
        --config $CFG_DIR/ablation_combined.yaml \
        --split standard \
        --variant enzymeforge_ar \
        --run-tag combined \
        --resume \
        --device $DEVICE \
        2>&1 | tee enzymeforge/logs/exp17_combined_standard.log
      ;;
    18)
      echo ""
      echo "[Exp 18] EnzymeForge AR + Combined — MechSplit expanded *** KEY EXPERIMENT ***"
      echo "-------------------------------------------------------------------------------"
      run_python -m enzymeforge.train.train_enzymeforge \
        --config $CFG_DIR/ablation_combined.yaml \
        --split mechsplit_expanded \
        --variant enzymeforge_ar \
        --run-tag combined \
        --resume \
        --device $DEVICE \
        2>&1 | tee enzymeforge/logs/exp18_combined_mechsplit.log
      ;;
    *)
      echo "Unknown experiment: $exp (valid: 9-18)"
      ;;
  esac
done

echo ""
echo "============================================"
echo "All requested experiments complete."
echo "Logs:        enzymeforge/logs/"
echo "Checkpoints: enzymeforge/checkpoints/"
echo "TensorBoard: enzymeforge/runs/"
echo "============================================"
