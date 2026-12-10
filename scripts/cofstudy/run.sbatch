#!/usr/bin/env bash
#SBATCH --job-name=ef_cof
#SBATCH --partition=amperenodes-medium
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=2-00:00:00
#SBATCH --exclude=c0248
#SBATCH --output=reports/cofactor_study/logs/%x_%j.log
#
# One run of the pre-registered cofactor study (scripts/cofstudy/PROTOCOL.md).
#   sbatch --job-name=cof_on_s42 --export=ALL,ROW=ar_scalar_forgeas,SEED=42 scripts/cofstudy/run.sbatch
# Finished runs (metrics.json present) exit immediately; unfinished ones resume
# from checkpoint_resume.pt. Every attempt is appended to run_info.json.
# Uses the packed feature stores when their verified index exists.
set -uo pipefail
: "${ROW:?set ROW}" ; : "${SEED:?set SEED}"
WORKERS=${WORKERS:-4}
PY=$HOME/.conda/envs/enzymeml_venv_3.10/bin/python
cd "$SLURM_SUBMIT_DIR"
OUT=reports/cofactor_study/runs/${ROW}_seed${SEED}
M=$OUT/$ROW/metrics.json
mkdir -p "$OUT" reports/cofactor_study/logs
SHA=$(git rev-parse --short HEAD); DIRTY=$(git status --porcelain --untracked-files=no | wc -l | tr -d ' ')
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
echo "[$(date '+%F %T')] node=$(hostname) job=${SLURM_JOB_ID:-none} gpu=$GPU sha=$SHA dirty=$DIRTY row=$ROW seed=$SEED workers=$WORKERS"
if [ -f "$M" ]; then echo "already done: $M"; exit 0; fi
if [ "$DIRTY" != "0" ]; then echo "REFUSING: tracked files modified; commit or stash first"; exit 2; fi
STORES=()
for spec in "data/generated/esm2_650m_pt=data/packed/esm2_650m_mechsplit" \
            "data/generated/forgeas_features=data/packed/forgeas_scalar2_mechsplit"; do
  [ -f "${spec#*=}.index.json" ] && STORES+=(--packed-store "$spec")
done
echo "packed stores: ${STORES[*]:-none}"
RESUME=0; [ -f "$OUT/$ROW/checkpoint_resume.pt" ] && RESUME=1
T0=$(date +%s)
"$PY" -u -m enzymeforge_v2.ablation.run_sweep \
  --row "$ROW" --run-disabled --seed "$SEED" --device cuda:0 \
  --batch-size 16 --gradient-accumulation-steps 4 --lr 1e-4 \
  --num-workers "$WORKERS" --no-persistent-workers ${STORES[@]+"${STORES[@]}"} \
  --output-dir "$OUT" \
  --train-uniprot-ids-file enzymeforge_v2/ablation/ids/train_mechsplit.txt \
  --mechsplit-test-ids-file enzymeforge_v2/ablation/ids/mechsplit.txt \
  --log-level WARNING
rc=$?
"$PY" - "$OUT/run_info.json" <<PYEOF
import json, sys, os
p = sys.argv[1]
info = json.load(open(p)) if os.path.exists(p) else {"row": "$ROW", "seed": $SEED, "attempts": []}
info["git_sha"] = "$SHA"
info["attempts"].append({"job": "${SLURM_JOB_ID:-none}", "node": os.uname().nodename, "gpu": "$GPU",
    "sha": "$SHA", "resumed": bool($RESUME), "wall_s": $(( $(date +%s) - T0 )), "rc": $rc,
    "workers": $WORKERS, "packed_stores": "${STORES[*]:-}",
    "finished": os.path.exists("$M")})
json.dump(info, open(p, "w"), indent=1)
PYEOF
if [ -f "$M" ]; then echo "[$(date '+%F %T')] DONE $ROW seed $SEED"; else echo "[$(date '+%F %T')] NOT FINISHED rc=$rc (resubmit to resume)"; fi
