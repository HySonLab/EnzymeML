# Summary of corrections in this revision

This revision corrects a set of numerical and terminology issues surfaced by an
end-to-end re-verification of every quantitative claim against the underlying
data, and adds one new controlled experiment. All reported numbers are now
traceable to source data and are consistent across the manuscript, the
supplementary, and the compiled PDF/DOCX. No conclusion changes; several claims
are now stated more precisely and with error bars.

## A. Benchmark framing: "0% EC overlap" → mechanism-disjoint

MechSplit partitions enzymes by **catalytic mechanism** (M-CSA mechanism
clusters + DRFP reaction fingerprints), not by EC label. We had described this
as "0% EC overlap," which is not exact: because a single EC can arise from
multiple mechanisms, some test ECs recur in training under distinct mechanisms.

- Verified directly from the split: **256 of 293 test EC classes are entirely
  unseen in training; the remaining 37 (12.6%) recur only under distinct
  mechanisms** (affecting 5.9% of test proteins). Exact-match accuracy remains
  ~0 by construction (top-1 = 0.3%).
- All "0%/zero EC overlap" statements (abstract, introduction, results, Table 2
  caption, supplementary, Fig. 2) reworded to **"mechanism-disjoint."** This is
  now consistent with the Methods sentence that already reported "37 of 293."

## B. Dataset-count corrections (verified against source data)

| Claim | Was | Now | Source |
|---|---|---|---|
| M-CSA entries | 1,004 | **1,003** | `mcsa_entries.json` (1,003 records) |
| MechSplit test EC classes | 313 | **293** | distinct full-EC among 6,309 test proteins |
| AlphaFill cofactor coverage | ~60% (40% none) | **~92% (≈8% none)** | `all_cofactors.pkl` (91.5–92.9% across splits) |
| ForgeAS pretraining proteins | 36,786 | 36,786 (confirmed) | `train_filtered.fasta` |

Stale "total EC-class" statistics that did not reproduce against current data
(e.g., "936 EC classes," "805/936 M-CSA-covered") were removed; the dataset is
now described by the figures that are stable and meaningful (5,106-class label
space; 34,644 enzymes; 293 disjoint test EC classes).

## C. Baseline / results number corrections

- **Table 1, CLEAN acc_L1: 0.955 → 0.950.** The other CLEAN cells came from the
  retrained-on-standard model (`clean_standard_trained_results.json`), whose
  acc_L1 is 0.950; 0.955 had been carried over from a different source. The
  collapse magnitude is correspondingly **−54.4 pp → −53.9 pp** (0.950 → 0.411),
  and Fig. 2 was regenerated to match.
- **Per-EC (isomerases, EC 5) gated-fusion gain: +33 pp → +32 pp** (measured
  +32.4 pp; direction unchanged).
- Multi-seed prose alignment: the result tables were already 3-seed (42/43/44);
  surrounding narrative that still carried single-seed values (and, in the DOCX,
  a stale "single seed only" disclaimer) was synced to the 3-seed numbers.

## D. New experiment: controlled ForgeAS leakage ablation

The previous leakage statement ("removing 203/127 M-CSA entries changes acc_L1
by <0.5 pp") was single-seed and not reproducible as stated. We replaced it with
a **matched-control ablation across three seeds**:

- Retrained ForgeAS after removing the **3,392 pretraining proteins (9.2%)** that
  share an EC class with the MechSplit test set.
- Control: removed **3,392 random non-overlapping proteins** (identical 9.2%
  reduction; all EC-overlapping proteins retained).

| Variant (MechSplit acc_L1) | mean ± std (3 seeds) |
|---|---|
| Published (unchanged pretraining) | 0.481 ± 0.021 |
| Random-removal control | 0.461 ± 0.015 |
| EC-overlap removed (leakage-free) | 0.471 ± 0.020 |

**Leakage-specific effect (leakage-free − control) = +1.0 ± 3.2 pp — a difference
statistically indistinguishable from zero.** ForgeAS pretraining therefore does
not leak test-set EC information into the downstream model; the earlier
"negligible" characterization holds, now supported by a controlled multi-seed
measurement rather than a point estimate.

## E. Consistency and figures

- Fig. 2 (CLEAN collapse) regenerated: axis/legend now read "standard split" vs
  "MechSplit (mechanism-disjoint)"; CLEAN standard acc_L1 = 0.950; drop −53.9 pp.
- The DOCX deliverable was reconciled against the LaTeX so that every number
  matches, including the embedded Fig. 2 image.
- Removed a dangling "Supplementary Section S12.5" cross-reference (the leakage
  result is stated inline).

All experiment artifacts are available under
`reports/reviewer_experiments/` (`leakage_ablation/`, `control_ablation/`,
`leakage_ms/summary_3seed.json`).
