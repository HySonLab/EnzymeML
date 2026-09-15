# Result artifacts → paper claims

This file maps every quantitative claim in the paper to the exact committed
artifact that produces it, so results are reproducible from the repository
alone. All per-run `metrics.json` are scalar-metric summaries (no per-protein
dumps). Large binaries (checkpoints, ESM/ForgeAS feature caches, `.pkl`
datasets) are distributed separately via `scripts/download_data.sh`; the JSON
evidence below is committed directly.

## Which MechSplit is the published benchmark

All results in the paper use **MechSplit v1**: entire M-CSA mechanism clusters
are assigned to a single partition, so 256 of 293 test EC classes are entirely
unseen in training and the remaining 37 recur only under distinct mechanism
clusters (exact-match accuracy ~0 by construction; `mechsplit.pkl`).
`scripts/build_mechsplit_v2.py` builds a **different** variant (per-EC 70/30
split with ~70% L4 EC overlap) and does **not** reproduce the published
benchmark — do not use it for paper comparisons.

## Main tables (3-seed: 42/43/44)

- **Table 1 (standard split, 541 test)** and **Table 2 (MechSplit, 6,309 test)**
  mean±std come from `reviewer_experiments/all_multiseed_summary.json`
  (recomputes exactly from the per-seed `metrics.json`; 0 mismatches).
  - Seed 42: `ablation_sweep_standard/<row>/metrics.json`,
    `ablation_sweep_mechsplit/<row>/metrics.json`
    (rows: `baseline_no_forgeas`, `gated_forgeas`, `gated_ar_baseline`,
    `gated_ar_forgeas`, `ar_baseline`, `ar_scalar_forgeas`).
  - Seeds 43/44: `reviewer_experiments/multiseed/<row>_seed{43,44}/<row>/metrics.json`
    (MechSplit) and `reviewer_experiments/multiseed_standard/<row>_seed{43,44}/<row>/metrics.json`
    (standard).
  - Example — Table 1 full model (EF+G+AR+FA), standard split:
    `all_multiseed_summary.json → standard.gated_ar_forgeas` = acc 0.5108,
    acc_L1 0.9723 (3-seed mean); seed-42 file
    `ablation_sweep_standard/gated_ar_forgeas/metrics.json` = 541 samples,
    66,735 train records, acc 0.4954 / acc_L1 0.9741.
- **Table 3 (component ablation Δ)** is derived from the Table 2 3-seed means.
- **Table 4 (convergent evolution)**:
  `convergent_evolution/convergent_evolution_summary.json` (+ per-EC
  `convergent_evolution/pairs_*.json`).
- **Supplementary full sweep (Tables S4 standard / S5 MechSplit)**: 17 rows
  (standard) and 19 rows (MechSplit), single-seed (seed 42), under
  `ablation_sweep_{standard,mechsplit}/*/metrics.json`.
- **GraphEC architecture-only comparison (Supplementary, reduced training
  set)**: EnzymeForge retrained on the 34,467-protein GraphEC feature
  subset (`enzymeforge_v2/ablation/ids/standard_graphec_subset_train.txt`)
  vs pretrained GraphEC on 276 shared test proteins. Canonical head-to-head
  is `fair_comparison/fair_comparison_standard.json` (produced by
  `baselines/fair_comparison.py`, best-weights + uniform argmax protocol).
  NOTE: `fair_comparison_sweep/` holds the training driver's own per-row
  eval (a different, harder setup — NOT the comparison numbers).

## Baselines

- **CLEAN**: `clean_baseline/clean_standard_trained_results.json` (standard,
  acc_L1 0.950), `clean_baseline/clean_mechsplit_trained_results.json`
  (MechSplit, acc_L1 0.411 / AUC 0.504).
- **GraphEC (standard)**: `graphec_baseline/graphec_standard_diffusion.json`,
  key `by_lambda["1"]` (541 test). This is the artifact Table 1 cites
  (`scripts/verify_paper_tables.py:307`): accuracy .366, macro F1 .264
  (union), AUROC .950, acc_L1 .804, f1_L1 .839. GraphEC is reported through
  its complete pipeline, i.e. with label diffusion at $\lambda$=1.
  `reproduction/table1_graphec.json` is the SUPERSEDED pre-diffusion run,
  scored with a targets-only macro F1 (accuracy .320, macro F1 .285); despite
  its name it holds neither Table 1 figure. The name is kept because
  `scripts/reproduce_tables.sh:88-90` regenerates it under that path.
- **GraphEC (MechSplit subset)**: `graphec_mechsplit/graphec_mechsplit_retrained.json`
  (168 of 6,309).

## ForgeAS + per-EC

- **Standalone catalytic-residue quality** (373 proteins, ROC-AUC 0.732, AP
  0.097, F1 0.188@0.9): `forgeas_residue_validation/residue_auc_summary.json`.
- **Per-EC-L1 F1** (EC1 0.56, EC4 0.57; EC5 gated +32 pp):
  `per_ec_breakdown/mechsplit/<row>_summary.json`.

## ForgeAS EC-leakage ablation (3-seed matched control)

- `reviewer_experiments/leakage_ms/summary_3seed.json` — the headline:
  published 0.481±0.021, random-control 0.461±0.015, EC-overlap-removed
  0.471±0.020; leakage-specific +1.0±3.2 pp (indistinguishable from zero).
- Seed-42 single runs: `reviewer_experiments/leakage_ablation/summary.json`,
  `reviewer_experiments/control_ablation/summary.json`; per-seed metrics under
  `reviewer_experiments/leakage_ms/{noleak,randctrl}_seed{43,44}/`.

## Round-5 measurements (2026-08-17)

Each of these was emitted because a paper claim asserted a number that nothing
re-derived. All are cited from the section they support and all are guarded by
`scripts/verify_paper_tables.py` except where noted.

- **Epoch budget per run** (§S8): `epoch_budget/{summary.json,README.md}` —
  configured ceiling/patience and last epoch actually reached, for every paper
  row × seed × split. Corrects the claim that all non-AR rows trained at 30/5
  (six ran at 50/5, one at 60/5) and the "5 epochs" figure for the MechSplit
  concat baseline, which trained **35**. `epoch_history.json` is a truncated
  tail — use `max(entry["epoch"])`, never `len()`.
- **GraphEC support stratification** (§S13):
  `graphec_baseline/support_stratification.json` — the per-bucket acc_L1 both
  undiffused and at λ=1. The paper's original 0.524/0.579/0.852/0.897
  reproduces exactly from the *undiffused* predictions; §S13 reports λ=1
  throughout, so the correct row is 0.524/0.645/0.907/**0.944**.
- **Per-branch magnitudes** (§S5, methods): `magnitude_ratio/summary.json` —
  mean L2 norm and mean |element| per modality branch over 200 sampled
  proteins. The former "75:1" matches no natural definition; ESM-2 carries
  ~10× the ForgeAS embedding branch and ~184× its scalars, and ForgeAS is the
  *smaller* branch, not the larger. Not table-guarded (sampled measurement).
- **Margin-to-noise ratios** (discussion): `pooled_sd_margins/summary.json` —
  the four gated-fusion margins under six candidate denominators. The claimed
  1.1–2.3 interval reproduces under none; the definition the text names gives
  **1.35–1.66**.
- **Scalar vs full ForgeAS** (§S17): `scalar_vs_full_forgeas/summary.json` —
  the budget-matched pairs (+1.6 pp with the AR head on, +4.3 pp off), against
  the +9.0 pp the paper previously quoted across an unmatched pair.
- **Attention re-measurement** (§S15):
  `attention_standard_gated{,_seed43,_seed44}/` — 3-seed attention ranks on the
  standard-split gated+ForgeAS checkpoint, which predicts EC 3.2.1.17
  correctly. No annotated catalytic residue exceeds the protein mean beyond
  noise, so the interpretability claim and Figure S2 were **withdrawn**. The
  shipped figure had come from a MechSplit checkpoint predicting 3.2.1.132, and
  the apparent peak came from seed 42 alone. PNGs in these directories are
  gitignored; the JSONs are not.

## Dataset

- **M-CSA v5.0 entries (1,003)**: `data/processed/mechsplit/mcsa_entries.json`.
- **MechSplit id lists**: `enzymeforge_v2/ablation/ids/*.txt`
  (`mechsplit.txt` = 6,309 test; `standard.txt` = 541 test).

## Not Table 1 — do not confuse

`fair_comparison_sweep/` is the **GraphEC fair-comparison subset** (276 test
proteins, ~31k train) — a separate, harder setup used only for the head-to-head
GraphEC comparison. Its numbers (e.g. `gated_ar_forgeas`: 276 samples, acc
0.348) are **not** the Table 1 full-model results (541 test, 0.511 / 0.972).
See `fair_comparison_sweep/README.md`.
