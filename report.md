# EnzymeForge Paper — 6-Agent Section Review

**Date:** 2026-07-23
**Method:** Six specialized reviewer agents, one per paper part, each cross-checking every claim against the committed code, data, and result artifacts in the repo.

| # | Paper part | Reviewer role | Verdict |
|---|-----------|--------------|---------|
| 1 | Abstract + Introduction | Claims/contributions auditor | Numbers accurate; **2 framing issues** |
| 2 | Related Work | Literature positioning auditor | **3 major** positioning issues |
| 3 | Methods / Architecture | Paper-vs-code fidelity auditor | Architecture faithful; **hyperparameters diverge** |
| 4 | Results | Metrics reproducibility auditor | Main tables clean; **supp tables have errors** |
| 5 | Discussion | Interpretation-vs-evidence auditor | **2 high overreaches** |
| 6 | Supplementary | Reproducibility/data auditor | **4 high** hparam/ref mismatches |

**What passed cleanly:** Every headline number in the main text reproduces exactly from committed artifacts — CLEAN −53.9pp collapse, +7.0/+7.8pp gains, 0.511/0.496 standard, Tables 1–4 recomputed cell-by-cell, multi-seed mean±std correct, tie-bolding correct. All historical landmines are resolved (ESM-2 not ProtTrans, ~4.5M params, no aspirational v1 baselines). The problems are concentrated in **framing, terminology, and the supplementary/hyperparameter tables** — all fixable without re-training.

---

## 🔴 Blockers / High-Priority (fix before submission)

### 1. The "0.481 = gated cross-attention" story is wrong — flagged independently by 3 agents (Abstract, Related Work, Discussion)

Two distinct problems bundled together:

**(a) Mechanism naming.** "Gated cross-attention" is not attention. The code (`enzymeforge_v2/bridgenet_quad.py:142-150`) is `concat → Linear → softmax over branches → weighted sum` — a learned modality *gate*, with no query/key/value cross-modal attention anywhere. The only real attention in the pipeline is *post-fusion self-attention* over the sequence axis (`enzymeforge_v2/model.py:199,323`); the ForgeAS module's own docstring even flags that the `CrossAttentionBlock` name is "misleading … actually a self-attention wrapper."
- **Fix:** rename to "gated fusion" / "learned modality gating" throughout abstract, related work (`related_work.tex:104-107`), and methods.

**(b) Attribution.** The MechSplit headline **0.481** comes from `ar_scalar_forgeas` = **concat fusion + AR head + scalar ForgeAS — with gating OFF** (`train.py:104` `bridge_type="concat"`; ablation row does not override it). Gated variants are strictly *worse* on MechSplit (`gated_forgeas` 0.412, `gated_ar_forgeas` 0.434 vs 0.481). `results.tex:155-156` states this correctly; the **abstract** (`main.tex:106-113`) and **discussion** (`discussion.tex:11-16`) misattribute 0.481 to a gated combo.
- Also: "EnzymeForge" silently denotes **two different models** — concat+AR+scalar on MechSplit (0.481), gated+AR+FA on standard (0.511). State explicitly that the reported model is the best config *per benchmark*.

### 2. Supplementary hyperparameter tables contradict the actual configs (Methods + Supplementary agents agree)

Source of truth: `enzymeforge_v2/configs/active_site_predicted.yaml` + `enzymeforge_v2/train.py`.

| Parameter | Paper claims | Code / config | Location |
|---|---|---|---|
| Weight decay | 0.01 | **1e-4** (100× off) | `methods.tex:259` vs `train.py:113`, yaml:38 |
| Max epochs | "100 max, converge 40–60, baseline ~35" | **30 (or 50)** | supp §S8 vs `run_sweep.py`, `rows.py` |
| Patience | 12 | **5** (default) / **8** (rows.py) | Table S3, §S8 vs `train.py`, `rows.py` |
| Batch size | "4 (eff. 64)" — but 4×4=16 | base **16** × accum 4 = eff 64 | Table S3 vs sweep scripts |
| Warmup | "3 epochs" | **500 steps** (step-based) | Table S3 vs `train.py` |
| Focal α | "per-class inverse-frequency" | uniform **0.25** | `methods.tex:253-254` vs `train.py:349-353` |
| Contact-graph cutoff | "< 10 Å" | **8 Å** | `methods.tex:95` vs `features_extractors.py:17` |

A reader cannot reproduce training from these tables. Regenerate Table S3 from the yaml + `train.py`. Note the committed yaml's `batch_size: 4` with no accum key yields **effective batch 16**, not 64 — either the yaml is missing `gradient_accumulation_steps: 16` or the paper is wrong.

### 3. Dangling cross-references (Supplementary agent)

- `methods.tex:291` cites **Table S8** — only S1–S7 exist; the per-seed full sweep is **S4/S5**. Repoint (ideally use `\ref{tab:supp_sweep_standard}` / `\ref{tab:supp_sweep_mechsplit}`).
- `supp:221` cites main-text **Fig. 7** — only 3 figures exist; the per-EC-L1 heatmap is **Supp Fig S3**.
- `reports/ARTIFACTS.md:31` is stale ("Tables S5/S8", "17 rows per split") — actual is S4 (standard, 17 rows) / S5 (MechSplit, 19 rows).

### 4. NEW-392 supplementary table (`tab:supp_new392`) has transcription errors (Results agent)

Source: `reports/fair_comparison/fair_comparison_new392.json`.
- "EF+G+FA" acc_L1 shows **.967** — that is f1_L1's value; true acc_L1 = **.974**.
- "EF+G+AR+FA" acc_L1 shows **.975** (f1_L1's value); true acc_L1 = **.982**.
- "EF+G+AR+FA" top-5 shows **.684**, bolded as best — that value belongs to `gated_ar_baseline` (a model **not shown** in the table); true value = **.671**, and the actual highest among shown rows is `gated_forgeas` at **.676**.
- GraphEC top-5: .549 → **.548** (minor).
- **Fix:** regenerate the whole table from the JSON rather than hand-transcribing. (The +20.7/+22.6pp prose deltas use the correct accuracy/macro-F1 and are fine.)

---

## 🟠 Major

### 5. Missing MAPred citation (Related Work)

Your code documents the AR head — the single largest ablation contributor (+5.8pp L1, `results.tex:202-206`) — as a "HIT-EC + MAPred hybrid" (`enzymeforge/models/components.py:445-462`), and your internal research-eval doc (`reports/research_evaluations/enzbert_mapred_graphec_2026-04-29.md`) flags MAPred (F1 0.610, beats GraphEC's 0.591) as needing citation. MAPred is absent from `related_work.tex` and `references.bib` entirely. Add the citation and ideally a direct comparison; omitting it while including GraphEC looks like selective citation.

### 6. "Fully fair comparison" overclaim (Related Work + Discussion)

Table 1's GraphEC comparison (67K EnzymeForge vs 74K GraphEC proteins) is *test-set*-matched, not *training-data*-matched. The repo's own stricter experiment (`scripts/run_fair_comparison_training.sh`, 34K proteins each) shows near-parity — GraphEC macro-F1 +1.2pp, v2 acc +4pp (per the 2026-05-17 project memory) — i.e. the large advantage was mostly 2× training data, not architecture. This matched result is not mentioned anywhere in the paper. Disclose it, or promote the matched comparison to the primary claim.

### 7. Discussion overreaches (Discussion agent)

- **`discussion.tex:76-78`** — "gains from ForgeAS lend empirical support" to the mechanism-over-fold hypothesis. But `results.tex:207-210` itself calls the full ForgeAS embedding "approximately neutral … within seed-to-seed noise" (−2.5pp L1 over 3 seeds); only the +2.8pp *scalar* signal survives. Do not use unqualified "gains from ForgeAS" to back a paradigm-level claim.
- **`discussion.tex:23-26`** — "cofactor yields disproportionate gains in the hardest EC classes" has **no cofactor-only ablation** in the sweep (no row isolates cofactor on/off with everything else fixed). Soften to an inference, or run the ablation.

### 8. Supplementary sweep-table bolding wrong (Results agent)

- Table S10 (`tab:supp_sweep_standard`): true max acc_L1 = 0.978 (`mechcon_low_weight`) but 0.974 (`gated_ar_forgeas`) is also bolded; true max f1_L1 = 0.980 (`sigmoid_ar_forgeas`, **not bolded**) while 0.978 is bolded instead; AUROC column has no bold though a max exists.
- Table S-mechsplit (`tab:supp_sweep_mechsplit`): f1_L3 bolds 0.092 (`gated_forgeas`) but true max is 0.097 (`ar_forgeas`).

---

## 🟡 Notable Numeric / Data Issues

- **"734 EC classes"** for M-CSA coverage (`discussion.tex:41-42`) — data shows **874** unique ECs (`data/processed/mechsplit/mcsa_entries.json`, confirmed by `drfp_cluster_inspection.json`). Contradicted by two artifacts.
- **"70/15/15" split** (`supp:59`) — actual is **70/12/18** (train 28,335 = 24,251+4,084; test 6,309).
- **"293 disjoint" test ECs** (`supp:63`) — actually **256 disjoint, 37 recur** under distinct mechanisms.
- **ForgeAS feature-order equation** `[e; p; σ]` (`methods.tex:195`) contradicts the real cached tensor `[p; σ; e]` (`extract.py:17-21`). Code is self-consistent; the *equation* misleads a reconstruction.
- **MC-dropout constants** — paper p=0.2 / 10 passes (`methods.tex:190-191`) vs code p=0.1 / 20 passes (`forgeas/model.py:83`, `extract.py:90`).
- **Cofactor stream** — paper "two-layer MLP" (`methods.tex:103`) vs single `nn.Linear` (`model.py:135-137`).
- **Terminology** — paper calls the cached 128-d per-residue vector the "EC-contrastive embedding" (`methods.tex:199`); it is actually `active_site_embed`. The true EC-contrastive head is a separate 64-d per-protein vector.
- ~~**Table 3 traceability** — the two "gated fusion" deltas are numerically correct but not traceable from the cited `all_multiseed_summary.json` (missing the `gated_baseline` MechSplit row); had to be recomputed from scattered per-seed `metrics.json`. Add the row.~~ **RESOLVED 2026-07-29**: `collect_all_multiseed.py` now collects `gated_baseline` on MechSplit (via `MECHSPLIT_EXTRA_ROWS`, written to the summary JSON but not printed in Table 2). All four Table 3 deltas recompute to the printed values.
- **Missing tool-version pinning** — MMseqs2 named without version; Foldseek and ProstT5 absent from the paper despite being pipeline tools. Add to Data & Code Availability.
- **Uncommitted artifacts** — ~~NEW-392 Table S6~~ and AlphaFill-coverage Table S1 have no committed backing JSON in `reports/` or `ARTIFACTS.md`. **Table S6 RESOLVED 2026-07-29**: the backing artifact existed all along — `reports/fair_comparison/fair_comparison_new392.json` — and all 24 cells verify against it; the caption now cites it. (I first mis-read an independent re-eval as showing a transcription error in the EF+G+AR+FA AUROC; it was an estimator difference, not an error — see the next item. The printed .945 is correct.) **Table S1 still open.**
- ~~**AUROC estimator disagreement on AR rows (NEW 2026-07-29)**~~ **FIXED 2026-07-29**: `_macro_auroc` is now rank-based with mean ranks for ties (matches sklearn exactly; tests in `enzymeforge_v2/tests/test_metrics_auroc.py`). All 25 reported AUROCs recomputed via `scripts/recompute_auroc.py`, each gated on reproducing its checkpoint's logged accuracy/macro F1. Non-AR rows unchanged; AR rows fell 0.008-0.015. Table 1 `EF + G + AR` .942->.933 and `EF + G + AR + FA` .944->.933, moving the AUROC bold to `EF + G + FA` and putting GraphEC's .941 slightly above the AR variants — the results prose now says so explicitly and explains why (the AR cascade suppresses off-path mass). Three double-rounded std digits also corrected (.011->.012, .005->.006, .015->.014). Remaining loose end: the pre-fix `gated_ar_forgeas` AUROC stored in `fair_comparison_new392.json` (0.9446) does not match a re-run of the pre-fix estimator on that checkpoint (0.9497); both are discarded, but the discrepancy is unexplained.
- ~~**Orphaned file** — `reports/reeval_auroc_splits.json` looks like a broken re-eval (accuracy=0.0, near-random AUROC) and is uncited; confirm it doesn't inform the "EF baseline AUROC not logged" note, then delete or document.~~ **RESOLVED 2026-07-29**: it *was* broken — `scripts/reeval_with_auroc.py` read embeddings from `data/enzymeforge/processed/embeddings_pt` (1152-d, wrong encoder) instead of the 1280-d `data/generated/esm2_650m_pt` used for training, so every prediction was garbage. It never informed the paper. Replaced by `scripts/reeval_seed42_auroc.py`, which reproduces each row's logged metrics exactly and recovered the five missing seed-42 AUROCs (`reports/reeval_seed42_auroc.json`). Delete `reeval_auroc_splits.json` and `reeval_with_auroc.py`.
- **Param-count Table S2** — classifier line 1.38M vs computed ~1.31M (256×5106+5106); minor.
- **Convergent-evolution generality** — "cosine sim >0.98 at <16% identity" generalizes from **5 EC case studies, best-pair-per-EC**, one case (EC 4.6.1.24) right at 15.9% / 0.987. Soften to "for the pairs analyzed (Table 4)."

---

## ⚠️ Contradiction With Saved Memory — Needs Your Call

The `project_mechsplit_zero_ec_overlap` memory note says MechSplit train/test have **0 EC overlap**. The Supplementary agent computed **37 overlapping EC classes** in the committed `mechsplit.pkl` (293 test ECs, 256 truly disjoint, 37 recurring under distinct mechanism clusters) — and this **matches what the paper's supplement actually claims** ("37 of 293 recur"). So the paper is correct against the data, and the **memory note appears stale**. Exact-match top-k is ~0 because those 37 recur under *different mechanisms*, not because overlap is literally zero.

→ Recommend updating that memory note to the 37-overlap reality.

---

## Architecture Fidelity — Confirmed Correct (Methods agent)

All named architectural landmines are faithfully implemented and match the paper:
- Branch gating is **softmax over branches**, not sigmoid.
- Pooling is **end-pooling** (learned-query attention pool as the only reduction).
- AR head is **dual-flow** (local→metrics, global→aux loss); 64-d parent embed; masks invalid children.
- Structure grid is **5×3**; 1-step GearNet with GRU+residual+LN.
- ForgeAS uses **GAT, 4 heads**, 3 layers; 28-d edges (16 RBF + 4 quaternion + 8 seq-sep); EC-level triplet loss.
- Both PLM streams share **one frozen ESM-2 650M** (1280-d), not ProtTrans.
- Trainable params ~4.02M baseline / ~4.46M full (matches "~4.5M").
- ForgeAS split projection correctly avoids the 75:1 scalar:embedding ratio.

---

## Suggested Fix Order

1. **Terminology + attribution** (Blocker 1) — rename "gated cross-attention" → "gated fusion"; correct the 0.481 attribution in abstract & discussion; note "EnzymeForge" = best config per split.
2. **Regenerate broken supplementary tables** (Blockers 2, 4; Major 8) from committed JSONs — Table S3 hyperparameters, NEW-392 table, sweep-table bolding.
3. **Fix dangling refs** (Blocker 3) and stale `ARTIFACTS.md`.
4. **Numeric fixes** — 734→874, 70/15/15→70/12/18, "293 disjoint"→"256 disjoint (37 recur)", MC-dropout, feature-order equation.
5. **Add MAPred citation + training-data-matched fair-comparison disclosure** (Majors 5, 6).
6. **Soften discussion overreaches** (Major 7) or run the missing cofactor-only ablation.
7. Pin tool versions; commit or annotate NEW-392 / AlphaFill artifacts; clean up orphaned re-eval file.

All items except the optional cofactor ablation and MAPred re-comparison are localized text/table edits — **no re-training required**.

---

# Fixes Applied (2026-07-24) — paper aligned to code/data as ground truth

Ground-truth values were re-extracted directly from the repo (not the agent summaries) using `enzymeml_venv_3.10`. Key verifications:
- **Hyperparameters** (from `run_sweep.py` defaults + `rows.py` overrides — the pipeline that produced the tables): weight decay **1e-4**, batch **16 × accum 4 = 64**, epochs **30** (50 for AR/gated rows), patience **5** (8 for those), warmup **500 steps**, focal **α=0.25 uniform**, contact graph **8 Å**, MC-dropout **p=0.1/20 passes**, cofactor stream = single `nn.Linear`, ForgeAS feature order **[p_cal; σ; e]**, 128-d = **active-site embedding** (EC-contrastive head is a separate 64-d).
- **Data**: M-CSA unique ECs = **874**; MechSplit test = **293** ECs, **37 recur / 256 unseen** vs train+val (5.9% of test proteins) — CONFIRMED correct (my earlier "0 overlap" was a multi-EC miscount; the memory *file* already had 37); cofactor coverage = **92.8%** (per-L1: 94/92/88/93/96/99/91); split counts 24,251/4,084/6,309 = **70/12/18**.
- **NEW-392** regenerated from `fair_comparison_new392.json`; **sweep-table bolding** recomputed.

### Files edited
- `main.tex` (abstract): gated cross-attention→gated fusion; 0.481 qualified as concat+AR+scalar; per-benchmark config noted.
- `introduction.tex`: gated cross-attention→gated fusion.
- `related_work.tex`: gated cross-attention→gated fusion; per-sample→per-residue gate; SCREEN description.
- `methods.tex`: 14 fixes — terminology, contact 8 Å, cofactor linear, MC-dropout 0.1/20, feature order, active-site embedding, focal α uniform, WD 1e-4, warmup 500 steps, epochs 30/50, patience 5/8, batch 16×4, split 80/20, modality-dropout attribution, Table S8→S4/S5 (`\ref` via `xr`).
- `results.tex`: figure caption (self-attention + feature order), concat fusion, active-site embedding, "fully fair"→same test set (training-set difference disclosed), EC5 +32pp attribution qualified.
- `supplementary.tex`: 874 ECs, 80/20 + 70/12/18, AlphaFill 92% + real per-L1 table, 8% no-cofactor, softmax gating, modality-dropout branch, hparam table (WD/α/warmup/patience/batch), Fig 7→Fig S3, convergence text, "fully fair"→same test set, NEW-392 values+bolding, sweep bolding (S4/S5), modality-dropout lesson rewrite, active-site embedding, attention-pooling.
- `architecture_tikz.tex`: ForgeAS output list reordered to [p; σ; e].
- `reports/ARTIFACTS.md`: S5/S8→S4/S5 with correct row counts; `MEMORY.md` index hook corrected (0→37 overlap).

Verification: `rg` sweep confirms **no residual wrong values**; all `\ref` targets resolve (main↔supp via `xr`).

### Deliberately NOT changed (need your input / external info)
1. ~~**MAPred citation**~~ **DONE 2026-07-29**: bib entry verified via Crossref (`rong2025mapred` — Rong, Zhong, Zheng, Hong & Liu, *Autoregressive enzyme function prediction with multi-scale multi-modality fusion*, Briefings in Bioinformatics 26(5):bbaf476, doi 10.1093/bib/bbaf476). New related-work subsection §2.6 "Hierarchical and autoregressive EC prediction" credits MAPred for the parent-conditioned AR factorisation and HIT-EC for level-wise supervision, notes their 8.5% F1 drop without AR as independent corroboration, and explicitly declines to compare their threshold-based multi-label F1 against our argmax macro F1.
2. ~~**Matched-training fair comparison**~~ **RESOLVED 2026-07-29**: there was no contradiction — the two artifacts measure different things. `fair_comparison/fair_comparison_standard.json` (the ~17pp figure) evaluates the **full-data 67K checkpoints** on GraphEC's test proteins — test-matched only, as `baselines/fair_comparison.py`'s own docstring states. The reduced-data run is `reports/fair_comparison_sweep/` (EF retrained from scratch on 30,998 records from `standard_graphec_subset_train.txt`, same 276 test proteins): best EF acc .366 vs GraphEC .326 (**+4.0pp**), macro F1 .343 vs .355 (**−1.2pp**) — reproducing the 2026-05-17 memory note exactly. Now disclosed in the main results prose and new supplementary Table S7 (`tab:supp_matched`), covered by `verify_paper_tables.py`. **One TODO left in the LaTeX**: the subset matches GraphEC *feature coverage*, not GraphEC's training size (74,487 per §S11), so the run handicaps EF rather than equalising both; confirm the intent, and if a true training-size match is wanted, GraphEC must be retrained on the same 31K subset.
3. **Param-table S2 sub-rows** (classifier 1.38M vs computed ~1.31M) — left as-is; within the "~" tolerance and the measured ~4.02M/~4.46M totals are correct.
4. **Tool-version pinning** (Rhea/MMseqs2/ESMFold/DSSP/DRFP in Data & Code Availability) — not added; needs version info to avoid fabrication. Existing section is incomplete, not wrong.
5. ~~**Orphaned `reports/reeval_auroc_splits.json`** — uncited; left for you to delete or document.~~ **DONE 2026-07-29**: deleted, along with the buggy `scripts/reeval_with_auroc.py` that produced it (wrong embedding directory — see the resolved item above).
