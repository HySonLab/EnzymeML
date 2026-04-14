#!/bin/bash
# EnzymeForge v2 Ablation Experiments 1-8
# Run from EnzymeML/ root directory
#
# Usage:
#   bash new_enzyme_function_prediction/scripts/run_experiments.sh            # all 8 sequentially
#   bash new_enzyme_function_prediction/scripts/run_experiments.sh 1          # single experiment
#   bash new_enzyme_function_prediction/scripts/run_experiments.sh 3 4        # specific experiments
#   DEVICE=cuda:1 bash new_enzyme_function_prediction/scripts/run_experiments.sh 2 5
#
# Experiments:
#   1  baseline_ar         standard            (v1 baseline + AR head)
#   2  baseline_ar         mechsplit_expanded   (v1 baseline + AR head)
#   3  enzymeforge_ar      standard            (v1 cofactor + AR head)
#   4  enzymeforge_ar      mechsplit_expanded   (v1 cofactor + AR head) *** KEY ***
#   5  threedi_ar          standard            (3Di replaces GearNet)
#   6  threedi_ar          mechsplit_expanded   (3Di replaces GearNet)
#   7  homolog_ar          standard            (homolog mining features)
#   8  homolog_ar          mechsplit_expanded   (homolog mining features)
#
# GPU: defaults to cuda:0, override with DEVICE=cuda:1

set -eo pipefail
cd "$(dirname "$0")/../.."  # cd to EnzymeML root

DEVICE="${DEVICE:-cuda:0}"
CONFIG="enzymeforge/configs/enzymeforge_config.yaml"
EXPERIMENTS="${@:-1 2 3 4 5 6 7 8}"

mkdir -p new_enzyme_function_prediction/logs

echo "============================================"
echo "EnzymeForge v2 Ablation Experiments"
echo "Device: $DEVICE"
echo "Experiments: $EXPERIMENTS"
echo "============================================"

run_python() {
  # Run with unbuffered output so tee works in real time
  PYTHONUNBUFFERED=1 python "$@"
}

for exp in $EXPERIMENTS; do
  case $exp in
    1)
      echo ""
      echo "[Exp 1] Baseline AR — standard split"
      echo "-------------------------------------"
      run_python -m enzymeforge.train.train_enzymeforge \
        --config $CONFIG \
        --split standard \
        --variant baseline_ar \
        --resume \
        --device $DEVICE \
        2>&1 | tee new_enzyme_function_prediction/logs/exp1_baseline_ar_standard.log
      ;;
    2)
      echo ""
      echo "[Exp 2] Baseline AR — MechSplit expanded"
      echo "-----------------------------------------"
      run_python -m enzymeforge.train.train_enzymeforge \
        --config $CONFIG \
        --split mechsplit_expanded \
        --variant baseline_ar \
        --resume \
        --device $DEVICE \
        2>&1 | tee new_enzyme_function_prediction/logs/exp2_baseline_ar_mechsplit.log
      ;;
    3)
      echo ""
      echo "[Exp 3] EnzymeForge AR (cofactor + AR head) — standard split"
      echo "-------------------------------------------------------------"
      run_python -m enzymeforge.train.train_enzymeforge \
        --config $CONFIG \
        --split standard \
        --variant enzymeforge_ar \
        --resume \
        --device $DEVICE \
        2>&1 | tee new_enzyme_function_prediction/logs/exp3_enzymeforge_ar_standard.log
      ;;
    4)
      echo ""
      echo "[Exp 4] EnzymeForge AR (cofactor + AR head) — MechSplit expanded *** KEY EXPERIMENT ***"
      echo "----------------------------------------------------------------------------------------"
      run_python -m enzymeforge.train.train_enzymeforge \
        --config $CONFIG \
        --split mechsplit_expanded \
        --variant enzymeforge_ar \
        --resume \
        --device $DEVICE \
        2>&1 | tee new_enzyme_function_prediction/logs/exp4_enzymeforge_ar_mechsplit.log
      ;;
    5)
      echo ""
      echo "[Exp 5] 3Di AR (3Di replaces GearNet) — standard split"
      echo "-------------------------------------------------------"
      run_python -m new_enzyme_function_prediction.train.train_3di_homolog \
        --config $CONFIG \
        --variant threedi_ar \
        --split standard \
        --resume \
        --device $DEVICE \
        2>&1 | tee new_enzyme_function_prediction/logs/exp5_threedi_ar_standard.log
      ;;
    6)
      echo ""
      echo "[Exp 6] 3Di AR (3Di replaces GearNet) — MechSplit expanded"
      echo "-----------------------------------------------------------"
      run_python -m new_enzyme_function_prediction.train.train_3di_homolog \
        --config $CONFIG \
        --variant threedi_ar \
        --split mechsplit_expanded \
        --resume \
        --device $DEVICE \
        2>&1 | tee new_enzyme_function_prediction/logs/exp6_threedi_ar_mechsplit.log
      ;;
    7)
      echo ""
      echo "[Exp 7] Homolog AR (homolog mining) — standard split"
      echo "-----------------------------------------------------"
      run_python -m new_enzyme_function_prediction.train.train_3di_homolog \
        --config $CONFIG \
        --variant homolog_ar \
        --split standard \
        --resume \
        --device $DEVICE \
        2>&1 | tee new_enzyme_function_prediction/logs/exp7_homolog_ar_standard.log
      ;;
    8)
      echo ""
      echo "[Exp 8] Homolog AR (homolog mining) — MechSplit expanded"
      echo "---------------------------------------------------------"
      run_python -m new_enzyme_function_prediction.train.train_3di_homolog \
        --config $CONFIG \
        --variant homolog_ar \
        --split mechsplit_expanded \
        --resume \
        --device $DEVICE \
        2>&1 | tee new_enzyme_function_prediction/logs/exp8_homolog_ar_mechsplit.log
      ;;
    *)
      echo "Unknown experiment: $exp (valid: 1-8)"
      ;;
  esac
done

echo ""
echo "============================================"
echo "All requested experiments complete."
echo "Logs:        new_enzyme_function_prediction/logs/"
echo "Checkpoints: enzymeforge/checkpoints/ or new_enzyme_function_prediction/checkpoints/"
echo "TensorBoard: new_enzyme_function_prediction/runs/"
echo "============================================"
