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
- **Table 3 (component ablation Δ)** is derived from the Table 2 3-seed means,
  plus `gated_baseline` (the "+ G vs. base" and "+ G+FA vs. +G" reference row),
  which `all_multiseed_summary.json` now carries under `mechsplit` even though
  it is not printed in Table 2. All four Δ rows recompute to the printed
  values.
- **Table 4 (convergent evolution)**:
  `convergent_evolution/convergent_evolution_summary.json` (+ per-EC
  `convergent_evolution/pairs_*.json`).
- **Supplementary full sweep (Tables S4 standard / S5 MechSplit)**: 17 rows
  (standard) and 19 rows (MechSplit), single-seed (seed 42), under
  `ablation_sweep_{standard,mechsplit}/*/metrics.json`.
- **Seed-42 AUROC backfill**: `reeval_seed42_auroc.json`. Five standard-split
  rows (`baseline_no_forgeas`, `forgeas_scalar_only`, `ar_baseline`,
  `forgeas_full_frozen`, `mechcon_forgeas`) were trained before AUROC was
  added to the evaluator (2026-04-29, commit 6af768f) and have no `auroc` key
  in their `metrics.json`. `scripts/reeval_seed42_auroc.py` reloads each
  checkpoint and re-evaluates on the same 541 proteins; it reproduces every
  logged metric bit-exactly, and `collect_all_multiseed.py` reads the AUROC
  from this file so Table 1's EF baseline is a true 3-seed mean (.942±.006).
- **Supplementary Table S6 (NEW-392 subset)**:
  `fair_comparison/fair_comparison_new392.json` (all 24 cells verify).
  `seed42_new392_price149.json` is an independent cross-check of the same
  three EF checkpoints (plus a Price-149 breakdown that the paper does not
  report); it agrees on every cell **except AR-row AUROC** — see below.

## AUROC estimator (fixed 2026-07-29)

`enzymeforge_v2/train.py::_macro_auroc` used to integrate the ROC curve over
descending-sorted scores with **no tie correction**, which inflated AUROC on
rows with the autoregressive head: its parent-conditioned softmax emits many
exactly-equal probabilities (57,165 tied score slots across the 154 present
classes on NEW-392), and the trapezoid resolved ties in `argsort` order
instead of averaging them. The baselines it is compared against
(`baselines/run_graphec_eval.py`, and the GraphEC row of
`baselines/fair_comparison.py`) always used sklearn's tie-corrected
`roc_auc_score`, so the paper was comparing EF against GraphEC across two
different estimators.

`_macro_auroc` is now the rank-based (Mann-Whitney U) form with mean ranks for
ties, numerically identical to sklearn; regression tests in
`enzymeforge_v2/tests/test_metrics_auroc.py`.

- **Authoritative AUROC**: `auroc_tiecorrected.json`, from
  `scripts/recompute_auroc.py` — 25 evaluations (17 S4 rows at seed 42, plus
  seeds 43/44 for the four Table 1 rows), each gated on reproducing its
  checkpoint's logged accuracy and macro F1. `collect_all_multiseed.py` and
  `verify_paper_tables.py` read AUROC from here; the `auroc` field inside
  `ablation_sweep_*/metrics.json` is pre-fix and must not be used.
- **Effect**: rows without the AR head are unchanged to 4 dp. AR rows fall
  0.008-0.015. Table 1: `EF + G + AR` .942->.933, `EF + G + AR + FA`
  .944->.933, so the AUROC bold moves to `EF + G + FA` (.944) and GraphEC's
  .941 now edges out the AR variants.
- **Table S6 (NEW-392)**: the EF rows in `fair_comparison_new392.json` also
  got their AUROC from the pre-fix evaluator (that script calls
  `evaluate_on_loader` for EF at line 208, sklearn only for GraphEC), so the
  paper takes EF AUROC from `seed42_new392_price149.json` and GraphEC from
  the fair-comparison file. Note one unexplained residual: the stored pre-fix
  value for `gated_ar_forgeas` there is 0.9446, whereas re-running the pre-fix
  estimator on that checkpoint gives 0.9497 (post-fix: 0.9436). Both pre-fix
  numbers are discarded, but the 0.005 gap between two runs of the same code
  is not accounted for.

## GraphEC reduced-training-set comparison — which artifact is which

Two artifacts look interchangeable and are not. Getting this backwards put an
incorrect claim into the supplementary (see `report.md`).

- `fair_comparison/fair_comparison_standard.json` — the **full-data (67K)**
  checkpoints scored on GraphEC's 276 test proteins. `baselines/fair_comparison.py`
  defaults to `reports/ablation_sweep_standard` (line 458), so unless
  `--sweep-dir` is passed it reads the full-data sweep. **Test-matched only**;
  this is where .489 / .524 / .428 come from.
- `fair_comparison_sweep/*/metrics.json` — the **genuine reduced-data
  retrain**: `num_train_records` = 30,998, from
  `enzymeforge_v2/ablation/ids/standard_graphec_subset_train.txt` (34,467 IDs
  before feature/embedding filtering), same 276 test proteins. Best EF acc
  .366 vs GraphEC .326 (+4.0 pp); macro F1 .343 vs .355 (−1.2 pp). This backs
  supplementary Table S7.

The decisive check: a model trained on 30,998 records cannot score .489 on the
276 proteins when its own training-run eval on that identical set records .366.


## Baselines

- **CLEAN**: `clean_baseline/clean_standard_trained_results.json` (standard,
  acc_L1 0.950), `clean_baseline/clean_mechsplit_trained_results.json`
  (MechSplit, acc_L1 0.411 / AUC 0.504).
- **GraphEC (standard)**: `reproduction/table1_graphec.json` (541 test).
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

## Dataset

- **M-CSA v5.0 entries (1,003)**: `data/processed/mechsplit/mcsa_entries.json`.
- **MechSplit id lists**: `enzymeforge_v2/ablation/ids/*.txt`
  (`mechsplit.txt` = 6,309 test; `standard.txt` = 541 test).

## Supplementary Table S7 — reduced-training-data GraphEC comparison

`fair_comparison_sweep/*/metrics.json` — EF retrained from scratch on 30,998
records (from `standard_graphec_subset_train.txt`, 34,467 IDs before feature
and embedding filtering) and evaluated on the 276 test proteins of the
original GraphEC release. GraphEC's row comes from
`fair_comparison/fair_comparison_standard.json` (same 276 proteins).
Best EF acc .366 vs GraphEC .326 (+4.0 pp); macro F1 .343 vs .355 (−1.2 pp).

Do not confuse the two fair-comparison artifacts:
`fair_comparison/fair_comparison_standard.json` evaluates the **full-data 67K**
checkpoints on GraphEC's test proteins (test-matched only — this is where the
~17 pp figure comes from), whereas `fair_comparison_sweep/` is the
**reduced-data retrain**. Only the latter bounds the data contribution.

**Broken — do not cite**: `graphec_baseline/fair_comparison_164.json`. Its
`enzymeforge_stage2` block reports accuracy 0.0 with chance-level AUROC 0.487,
the same failure mode as the deleted `reeval_with_auroc.py` (wrong embedding
directory). The GraphEC half of that file may be fine, but the EF half is not.

## Not Table 1 — do not confuse

`fair_comparison_sweep/` is the **GraphEC fair-comparison subset** (276 test
proteins, ~31k train) — a separate, harder setup used only for the head-to-head
GraphEC comparison. Its numbers (e.g. `gated_ar_forgeas`: 276 samples, acc
0.348) are **not** the Table 1 full-model results (541 test, 0.511 / 0.972).
See `fair_comparison_sweep/README.md`.
