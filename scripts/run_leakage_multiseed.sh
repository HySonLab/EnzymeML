#!/usr/bin/env bash
# 3-seed version of the ForgeAS leakage ablation + data-quantity control.
# Reuses the seed-42 ForgeAS feature caches (features fixed; only the
# DOWNSTREAM training seed varies, matching the paper's multi-seed protocol).
# Seed 42 already ran (leakage_ablation/, control_ablation/); this runs the
# downstream for seeds 43 & 44 for both variants (2 GPUs), then collects
# 3-seed mean+/-std and the leakage-vs-data-quantity decomposition.
# Every job is epoch-resumable (checkpoint_resume.pt) and idempotent
# (run_sweep skips a row whose metrics.json already exists).
set -uo pipefail
cd "$(dirname "$0")/.."
BASE=reports/reviewer_experiments/leakage_ms
mkdir -p "$BASE"

run_ds () {  # row seed gpu outdir
    local row=$1 seed=$2 gpu=$3 out=$4
    if [[ -f "$out/$row/metrics.json" ]]; then
        echo "=== [$(date)] SKIP $row seed=$seed (metrics.json exists) ==="; return 0
    fi
    mkdir -p "$out"
    echo "=== [$(date)] downstream $row seed=$seed on cuda:$gpu -> $out ==="
    python -u -m enzymeforge_v2.ablation.run_sweep --row "$row" \
        --output-dir "$out" \
        --train-uniprot-ids-file enzymeforge_v2/ablation/ids/train_mechsplit.txt \
        --mechsplit-test-ids-file enzymeforge_v2/ablation/ids/mechsplit.txt \
        --epochs 50 --batch-size 16 --lr 1e-4 --num-workers 0 \
        --device "cuda:$gpu" --seed "$seed"
}

for seed in 43 44; do
    run_ds ar_scalar_forgeas_noleak   "$seed" 0 "$BASE/noleak_seed$seed"   > "$BASE/noleak_seed$seed.log"   2>&1 &
    p0=$!
    run_ds ar_scalar_forgeas_randctrl "$seed" 1 "$BASE/randctrl_seed$seed" > "$BASE/randctrl_seed$seed.log" 2>&1 &
    p1=$!
    wait "$p0"; wait "$p1"
done

echo "=== [$(date)] collecting 3-seed stats ==="
python - <<'PY'
import json, glob, statistics as st
def accL1(p):
    try: return json.load(open(p))["eval"]["mechsplit"]["acc_L1"]
    except Exception: return None
# seed 42 from the original single-seed runs
S42 = {
  "noleak":   "reports/reviewer_experiments/leakage_ablation/ar_scalar_forgeas_noleak/metrics.json",
  "randctrl": "reports/reviewer_experiments/control_ablation/ar_scalar_forgeas_randctrl/metrics.json",
}
def collect(variant, row):
    vals={42: accL1(S42[variant])}
    for s in (43,44):
        vals[s]=accL1(f"reports/reviewer_experiments/leakage_ms/{variant}_seed{s}/{row}/metrics.json")
    return {k:v for k,v in vals.items() if v is not None}
noleak   = collect("noleak",  "ar_scalar_forgeas_noleak")
randctrl = collect("randctrl","ar_scalar_forgeas_randctrl")
pub = json.load(open("reports/reviewer_experiments/all_multiseed_summary.json"))["mechsplit"]["ar_scalar_forgeas"]["acc_L1"]["per_seed"]
pub = {int(k):v for k,v in pub.items()}
def ms(d):
    v=list(d.values()); return (st.mean(v), st.stdev(v) if len(v)>1 else 0.0, len(v))
pm,ps,pn = ms(pub); nm,ns,nn = ms(noleak); rm,rs,rn = ms(randctrl)
out={
 "published_acc_L1":{"mean":pm,"std":ps,"n":pn,"per_seed":pub},
 "noleak_acc_L1":{"mean":nm,"std":ns,"n":nn,"per_seed":noleak},
 "randctrl_acc_L1":{"mean":rm,"std":rs,"n":rn,"per_seed":randctrl},
 "data_quantity_effect_pp":(rm-pm)*100,
 "total_effect_pp":(nm-pm)*100,
 "leakage_specific_pp":(nm-rm)*100,
}
json.dump(out, open("reports/reviewer_experiments/leakage_ms/summary_3seed.json","w"), indent=2)
print(json.dumps(out, indent=2))
print(f"\nPublished  acc_L1 = {pm:.4f} +/- {ps:.4f} (n={pn})")
print(f"Randctrl   acc_L1 = {rm:.4f} +/- {rs:.4f} (n={rn})  [data-quantity {(rm-pm)*100:+.2f} pp]")
print(f"No-leak    acc_L1 = {nm:.4f} +/- {ns:.4f} (n={nn})  [total {(nm-pm)*100:+.2f} pp]")
print(f"LEAKAGE-SPECIFIC (no-leak - randctrl) = {(nm-rm)*100:+.2f} pp")
PY
echo "=== [$(date)] DONE 3-seed ==="
