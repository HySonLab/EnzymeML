#!/usr/bin/env bash
#SBATCH --job-name=ef_mustfix
#SBATCH --partition=amperenodes-medium
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --output=reports/jbhi_revision/mustfix/logs/%x_%j.log
#
# One MechSplit training run: ROW and SEED come from the environment, e.g.
#   sbatch --job-name=ef_cofzero_s42 --export=ALL,ROW=ar_scalar_forgeas_cofzero,SEED=42 \
#          scripts/sbatch_jbhi_mustfix_row.sbatch
# Resumable: run_sweep resumes from checkpoint_resume.pt (RNG state restored since
# 5f0208e). Resubmit the same command after a 24 h timeout; a finished run
# (metrics.json present) is skipped. Epochs/patience come from the row (50/8).
set -uo pipefail
: "${ROW:?set ROW}" ; : "${SEED:?set SEED}"
PY=$HOME/.conda/envs/enzymeml_venv_3.10/bin/python
cd "$SLURM_SUBMIT_DIR"
OUT=reports/jbhi_revision/mustfix/runs/${ROW}_seed${SEED}
M=$OUT/$ROW/metrics.json
mkdir -p "$OUT" reports/jbhi_revision/mustfix/logs
echo "[$(date '+%F %T')] node=$(hostname) job=${SLURM_JOB_ID:-none} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) sha=$(git rev-parse --short HEAD) row=$ROW seed=$SEED"
if [ -f "$M" ]; then echo "already done: $M"; exit 0; fi
"$PY" -u -m enzymeforge_v2.ablation.run_sweep \
  --row "$ROW" --run-disabled --seed "$SEED" --device cuda:0 \
  --batch-size 16 --gradient-accumulation-steps 4 --num-workers 0 --lr 1e-4 \
  --output-dir "$OUT" \
  --train-uniprot-ids-file enzymeforge_v2/ablation/ids/train_mechsplit.txt \
  --mechsplit-test-ids-file enzymeforge_v2/ablation/ids/mechsplit.txt \
  --log-level WARNING
rc=$?
if [ -f "$M" ]; then echo "[$(date '+%F %T')] DONE $ROW seed $SEED"; else echo "[$(date '+%F %T')] NOT FINISHED rc=$rc (resubmit to resume)"; fi
