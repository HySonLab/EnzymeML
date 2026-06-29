#!/usr/bin/env bash
#SBATCH --job-name=ef_gated_mech
#SBATCH --partition=amperenodes-medium
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --output=/home/hanlehngoc080601@gmail.com/Documents/ai-researcher/EnzymeML/reports/reviewer_experiments/sbatch_gated_baseline_mech_%j.log
#
# Multi-seed gated_baseline (gated-only, 3-modality, no ForgeAS) on MechSplit,
# seeds 43 & 44, run sequentially in the FOREGROUND so the batch job stays alive
# until training completes. Independent of the interactive OOD session, so it
# survives session requeues. Resumable: run_sweep auto-resumes from
# checkpoint_resume.pt and completed seeds (metrics.json present) are skipped.
set -uo pipefail

PROJ=/home/hanlehngoc080601@gmail.com/Documents/ai-researcher/EnzymeML
PY=/home/hanlehngoc080601@gmail.com/.conda/envs/enzymeml_venv_3.10/bin/python
cd "$PROJ"

TRAIN=enzymeforge_v2/ablation/ids/train_mechsplit.txt
TEST=enzymeforge_v2/ablation/ids/mechsplit.txt
OUT=reports/reviewer_experiments/multiseed

echo "[$(date '+%F %T')] node=$(hostname) job=$SLURM_JOB_ID gpus=$CUDA_VISIBLE_DEVICES"

for seed in 43 44; do
  d="$OUT/gated_baseline_seed${seed}"
  m="$d/gated_baseline/metrics.json"
  if [ -f "$m" ]; then echo "[$(date '+%F %T')] seed $seed already done, skip"; continue; fi
  mkdir -p "$d"
  echo "[$(date '+%F %T')] START gated_baseline seed $seed (30 epochs)"
  "$PY" -u -m enzymeforge_v2.ablation.run_sweep \
    --row gated_baseline --seed "$seed" --device cuda:0 --epochs 30 \
    --batch-size 16 --gradient-accumulation-steps 4 --num-workers 0 --lr 1e-4 \
    --output-dir "$d" \
    --train-uniprot-ids-file "$TRAIN" \
    --mechsplit-test-ids-file "$TEST" \
    --log-level WARNING
  if [ -f "$m" ]; then echo "[$(date '+%F %T')] DONE seed $seed"; else echo "[$(date '+%F %T')] FAILED seed $seed"; fi
done
echo "[$(date '+%F %T')] === SBATCH COMPLETE ==="
