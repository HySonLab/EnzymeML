#!/usr/bin/env bash
#SBATCH --job-name=ef_gated_std
# amperenodes (17 nodes, 12h cap) rather than amperenodes-medium (5 nodes, 48h):
# medium is contended and this job sat PENDING on it. Remaining work is ~44
# epochs at ~9m13s = ~7h, so an 11h30 wall clock fits with margin, and a
# timeout is recoverable anyway because the run resumes from checkpoint_resume.pt.
#SBATCH --partition=amperenodes
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=11:30:00
#SBATCH --output=/home/hanlehngoc080601@gmail.com/Documents/ai-researcher/EnzymeML/reports/reviewer_experiments/sbatch_gated_baseline_std_%j.log
#
# gated_baseline (gated-only, no ForgeAS) on the STANDARD split, seeds 43 & 44.
# Closes the single-seed gap behind the Discussion's "gated fusion is
# independently beneficial on the standard split" claim.
#
# WHY SBATCH AND NOT A DETACHED SHELL JOB:
# a setsid+disown run of this exact workload was SIGKILLed mid-step when the
# interactive OOD JupyterLab session ended (seed 44 died at epoch 6/50, taking
# its watchdog with it). Interactive OOD sessions requeue and kill their whole
# process group regardless of setsid. sbatch is the only reliable launcher here.
#
# Resumable: run_sweep restores start_epoch from checkpoint_resume.pt, and any
# seed with metrics.json already present is skipped. Seed 43 is complete
# (early-stopped at epoch 44); seed 44 resumes from epoch 7.
#
# Worker count: this batch job gets its OWN 80G cgroup, so the 64 GiB
# interactive-session cap does not apply. Measured peak with 4 workers was
# 20 GiB, and 4 workers cut the epoch from ~44 min to ~9 min 13 s.
set -uo pipefail

PROJ=/home/hanlehngoc080601@gmail.com/Documents/ai-researcher/EnzymeML
PY=/home/hanlehngoc080601@gmail.com/.conda/envs/enzymeml_venv_3.10/bin/python
cd "$PROJ" || exit 1

TRAIN=enzymeforge_v2/ablation/ids/train_standard.txt
TEST=enzymeforge_v2/ablation/ids/standard.txt
OUT=reports/reviewer_experiments/multiseed_standard

echo "[$(date '+%F %T')] node=$(hostname) job=$SLURM_JOB_ID gpus=${CUDA_VISIBLE_DEVICES:-none}"

for seed in 43 44; do
  d="$OUT/gated_baseline_seed${seed}"
  m="$d/gated_baseline/metrics.json"
  if [ -f "$m" ]; then echo "[$(date '+%F %T')] seed $seed already done, skip"; continue; fi
  mkdir -p "$d"
  echo "[$(date '+%F %T')] START gated_baseline seed $seed (50 epochs, resumable)"
  # Flags match how seeds 42 and 43 were run, so the three seeds stay comparable.
  "$PY" -u -m enzymeforge_v2.ablation.run_sweep \
    --row gated_baseline --seed "$seed" --device cuda:0 --epochs 50 \
    --batch-size 16 --gradient-accumulation-steps 4 --num-workers 4 \
    --output-dir "$d" \
    --train-uniprot-ids-file "$TRAIN" \
    --standard-test-ids-file "$TEST" \
    --log-level INFO
  if [ -f "$m" ]; then echo "[$(date '+%F %T')] DONE seed $seed"; else echo "[$(date '+%F %T')] FAILED seed $seed"; fi
done
echo "[$(date '+%F %T')] === SBATCH COMPLETE ==="
