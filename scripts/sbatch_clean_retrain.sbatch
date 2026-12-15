#!/usr/bin/env bash
#SBATCH --job-name=clean_retrain
#SBATCH --partition=amperenodes-medium
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --output=/home/hanlehngoc080601@gmail.com/Documents/ai-researcher/EnzymeML/reports/clean_baseline/retrains/logs/%x_%j.log
#
# One seeded CLEAN retrain. Submit with:
#   sbatch --job-name=clean_<split>_s<seed> --export=ALL,SPLIT=<mechsplit|standard>,SEED=<int> scripts/sbatch_clean_retrain.sbatch
# Writes only seed-named files: the published CLEAN model, predictions and
# results JSON are not touched. A finished seed (results JSON present) is refused.
# Not resumable: a job that hits the time limit must be rerun from epoch 1
# after deleting nothing (the seed's checkpoints are simply overwritten).
set -uo pipefail
: "${SPLIT:?set SPLIT=mechsplit or standard}"
: "${SEED:?set SEED=<int>}"

PROJ=/home/hanlehngoc080601@gmail.com/Documents/ai-researcher/EnzymeML
PY=/home/hanlehngoc080601@gmail.com/.conda/envs/enzymeml_venv_3.10/bin/python
cd "$PROJ"

echo "[$(date '+%F %T')] node=$(hostname) job=$SLURM_JOB_ID gpus=$CUDA_VISIBLE_DEVICES split=$SPLIT seed=$SEED commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
"$PY" -u scripts/train_clean_${SPLIT}.py --device cuda:0 --epochs 2000 --seed "$SEED"
rc=$?
echo "[$(date '+%F %T')] exit=$rc"
exit $rc
