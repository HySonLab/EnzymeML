#!/usr/bin/env bash
#SBATCH --job-name=ef_cof_testtime
#SBATCH --partition=amperenodes-medium
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=reports/jbhi_revision/mustfix/logs/%x_%j.log
# Test-time cofactor controls on the published ar_scalar_forgeas checkpoints (no training).
set -uo pipefail
PY=$HOME/.conda/envs/enzymeml_venv_3.10/bin/python
cd "$SLURM_SUBMIT_DIR"
mkdir -p reports/jbhi_revision/mustfix/logs
echo "[$(date '+%F %T')] node=$(hostname) job=${SLURM_JOB_ID:-none} sha=$(git rev-parse --short HEAD)"
"$PY" -u scripts/jbhi_cofactor_testtime.py --device cuda:0
echo "[$(date '+%F %T')] exit=$?"
