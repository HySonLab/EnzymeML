# Plan — EnzymeForge manuscript claim audit (round 3)

**Target** `paper/main.tex`, `paper/sections/*.tex`, `paper/supplementary.tex`
**Codebase** this repo, branch `paper/correct-metric-conventions`, HEAD `27a0a06`
**Date** 2026-08-15
**Ask** "Check if all the claims in the current paper match and reflect correctly
the current code, data, results in the repo. Then list them out."

## Why round 3

Rounds 1 (`enzymeforge-manuscript-audit.md`, 2026-08-07) and 2
(`enzymeforge-manuscript-round2-audit.md`, 2026-08-15) each covered a subset.
Since round 1 the branch has taken 8 claim-correcting commits (`9676149`..`27a0a06`).
Round 3 is a **full re-sweep**: every quantitative and methodological claim in the
current text, re-checked against the artifacts as they stand at HEAD — including
re-verifying claims rounds 1–2 marked verified, since the text has changed under them.

## Method

Lead-owned, no subagents (session policy forbids Agent delegation unless the user
asks). Round 2 was run the same way. Evidence = direct reads of result JSON/CSV,
checkpoint configs, dataset pickles, and source.

## Claim inventory to check

1. **Abstract / headline numbers** — 1,003 M-CSA entries; 34,644 enzymes;
   CLEAN 0.950 → 0.411 (−53.9 pp); EF MechSplit .481/.428, +7.0/+7.8 pp;
   worst Holm p = 1.8e−9; standard split .511/.972/.974 vs .490/.950/.950;
   macro F1 .329 vs .332; smallest Holm p = 0.11; 5,796 pairs, AUROC .724/.639,
   29% of different-EC pairs > 0.98.
2. **Table 1 (standard)** — every cell vs `results/`; 3-seed mean±std; bolding;
   GraphEC row provenance; the stated metric conventions (sklearn-default macro F1,
   tie-corrected AUROC) vs what the scoring code actually does.
3. **Table 2 (MechSplit)** — every cell; L3-vs-majority-baseline claim (0.140 < 0.147).
4. **Table 3 (ablation)** — all 12 deltas recomputed from Table 2 means.
5. **Methods** — architecture (d=256, LayerNorm, softmax gate, BridgeNetQuad,
   attention pooling, AR factorisation), ForgeAS (130-d, GAT, 4 heads),
   ESM-2 650M everywhere, training hyperparameters, seeds, splits, structure sources.
6. **Data claims** — 74,487/25,923 CLEAN vs 66,735/23,331 EF (11.6%/11.1% less);
   AlphaFold coverage; Price-149/ESMFold; 83.2% vs 10.0% homolog rates.
7. **ForgeAS standalone** — 373 proteins, 148,412 residues, 1,834 catalytic,
   ROC-AUC 0.732, AP 0.097, best F1 0.188 @ 0.9, 1.2% positives.
8. **Supplementary** — significance tables, GraphEC §S11, convergent evolution §S9,
   leakage ablation, per-EC breakdown.
9. **Reproduction risks** — seeding, availability URL, missing artifacts,
   hardcoded numbers in the DOCX pipeline, anything a reviewer could not rerun.

## Carry-forward from rounds 1–2 (re-check status)

- C1 round 2: `github.com/HySonLab/EnzymeML` is private → 404.
- Round 1 open: `run_sweep.py` never seeds torch.
- Round 2 M3: "AlphaFold covers 99.6%" is coverage of the backfilled artifact.
- Round 2: Price-149 = 100% ESMFold + all-zero cofactors.

## Deliverable

Exactly one artifact: `outputs/enzymeforge-manuscript-round3-audit.md`, with every
claim listed and labelled `verified` / `mismatch` / `unsupported` / `unverifiable`,
each carrying the file:line of the claim and the evidence path. Ends with `Sources`.
