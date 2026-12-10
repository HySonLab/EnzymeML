# Cofactor contribution study: pre-registered protocol

Status: written before any run of this study. Changes made after results are
seen must be listed under "Deviations" at the end, with the date and reason.

## Question

Does the AlphaFill cofactor stream improve EnzymeForge on MechSplit, and if it
does, is the gain cofactor information, or capacity, or label information
carried by the transplant sources?

## What exists already (not pooled with this study)

* `reports/cofactor_delta.csv`: rows 22 vs 37 (branch removed), seeds 42-44,
  trained before `seed_everything`. acc_L1 +3.37 pp, paired SD 2.82 pp, not
  resolved. Same-seed retrains differ by up to 5.5 pp (sigma_run 3.70 pp).
* `reports/jbhi_revision/cofactor_testtime_delta_ci.csv`: zeroing or shuffling
  the descriptor at test time on the published checkpoints lowers acc_L1 by
  2.0-2.6 pp. This shows reliance, not benefit, and the inputs are out of
  distribution.
* `reports/jbhi_revision/alphafill_leakage_mechsplit_full_summary.txt`: 95.3% of
  test proteins with an EC-annotated transplant source have a source with
  their full EC, which MechSplit holds out of training.

These runs used different code and seeding. They are reported as history and
never pooled with the runs below.

## Arms

Every arm is row 22 (`ar_scalar_forgeas`: concat fusion, AR head, ForgeAS
scalar) with one change, so each contrast changes one thing.

| arm | row | change | isolates |
|---|---|---|---|
| on | 22 `ar_scalar_forgeas` | none | reference |
| zero | 40 `ar_scalar_forgeas_cofzero` | descriptor zeroed, train and test; branch kept | information at matched capacity (primary) |
| shuffle | 41 `ar_scalar_forgeas_cofshuffle` | descriptor permuted across proteins (seeded), train and test | protein-specific information vs. marginal distribution |
| off | 37 `ar_scalar_forgeas_nocofactor` | branch removed (71,680 parameters) | replication of the earlier ablation |
| noleak | 42 `ar_scalar_forgeas_cofnoleak` | descriptor rebuilt without transplants from PDB entries annotated with any MechSplit test EC, train and test | information without the held-out-label channel |

## Design

* Split: MechSplit (`train_mechsplit.txt`, 6,309-protein `mechsplit.txt`).
* Seeds 42-51 (n = 10) for every arm. Arms share seeds, so at a given seed
  they share the train/validation partition, initialisation (on/zero/shuffle/
  noleak have identical architectures) and batch order. The analysis is paired
  by seed.
* All runs come from one commit with `seed_everything`, rows' own 50-epoch /
  patience-8 budget, batch 16 x 4 accumulation, lr 1e-4, one A100 each. The
  run script refuses a checkout with modified tracked files and records the
  commit, node, GPU and every attempt in `run_info.json`.
* Feature files are served from packed stores (`scripts/pack_feature_store.py`).
  These are verified bit-identical to the `.pt` files before use. DataLoader
  workers are re-created each epoch (`--no-persistent-workers`). The batch
  order is then the one `num_workers=0` gives, and a resumed run replays the
  uninterrupted one (`test_resume_determinism.py`).
* Order of execution: primary (on, zero) first, then secondary (shuffle, off),
  then noleak, which is conditional on the descriptor rebuild passing its
  verification gate (below). Within a stage the seeds go in the outer loop, so
  pairs complete together.

## Endpoints and analysis (`scripts/cofactor_study.py reduce`)

**Primary.** MechSplit acc_L1, on - zero, mean of the 10 per-seed differences.
Report a two-sided 95% paired-t interval and p-value. Report alongside it a
95% interval that resamples seed pairs and target-EC clusters together
(cluster x seed bootstrap, 10,000 draws), since proteins sharing a target EC
are not independent.

**Decision rule.**
* *Contribution demonstrated*: the paired-t lower bound > 0 AND the cluster x
  seed lower bound > 0.
* *Not demonstrated*: otherwise. We then report the interval's upper bound as
  the largest effect the data allow, and the minimum detectable effect.

**Secondary** (Holm-adjusted within each family, never upgrading a failed
primary):
1. Contrasts at acc_L1: on - shuffle, on - off, zero - off, shuffle - zero,
   noleak - zero, on - noleak.
2. Levels: on - zero at acc_L2 and acc_L3.
3. Descriptor strata (normal arm's mask: 5,829 bearing / 480 absent), per
   contrast and level. These are descriptive only. Attribution to cofactor
   information expects the effect to sit in the bearing stratum. An equal or
   larger effect in the absent stratum (as in the earlier study) argues
   against it.

**Attribution to cofactor chemistry** needs both of these:
* a demonstrated primary;
* noleak - zero with a Holm-adjusted p < 0.05 and a positive interval.

If on - zero is demonstrated but noleak - zero is not, the gain is attributed
to transplant sources that carry held-out labels, and the paper says so.

## Power

At the earlier paired SD (2.82 pp), a two-sided paired t-test at alpha 0.05
and power 0.80 detects 8.73 pp with n = 3, 4.69 pp with n = 5, 3.25 pp with
n = 8 and 2.81 pp with n = 10 (`cofactor_study.py power --paired-sd 2.82`).
With sigma_run (3.70 pp) as the paired SD, n = 10 detects 3.68 pp. The earlier
study's point estimate (+3.37 pp) lies between the two. Shared seeding should
lower the paired SD below the earlier unseeded value, which would improve the
detectable effect. That is expected, not assumed.

## Leakage-controlled descriptor (row 42)

The original extractor (`enzymeforge/data/cofactor_extractor.py`, cited in the
supplement) had been excluded from git by an unanchored `data/` ignore rule.
It was recovered and committed on 2026-11-30 (jbhi-seq-only 31d36b2) and is
carried on this branch unchanged. `scripts/cofactor_descriptor_rebuild.py`
calls it directly (variant `extractor`) and only filters out the HETATM records
of excluded transplants. Per that code, the descriptor uses CA from
`all_structures.pkl`, and every HETATM atom (any compound, hydrogens included)
counts for the distance. The type block is set only for the 20 curated codes.
This matches the Supplement; the Methods sentence about keeping only curated
ligands is wrong and must be corrected. Seven re-implemented variants are
scored alongside as diagnostics. The question is whether AlphaFill's current
files still reproduce the shipped `all_cofactors.pkl`; the server has changed
since the descriptors were built.

`verify` scores the variants against the shipped file (500 proteins, 90%
descriptor-bearing).

**Gate.** At least 95% of sampled proteins reproduced exactly (same shape,
distance within 1e-4, identical type block). `build` refuses any variant that
does not pass; the pre-registered choice is `extractor`. If no variant passes, row 42 is not run and the protocol
reports the leakage question as unresolved.

**Exclusion rule.** A transplant is dropped when its source PDB entry is
annotated (SIFTS `pdb_chain_enzyme`, entry level) with any full EC that occurs
in the MechSplit test set. The rule uses split membership, not the query's own
label, so it applies identically to training and test proteins. Sources
without an EC annotation, or with partial ECs, are kept. If a protein's
AlphaFill files cannot be found, it gets a zero descriptor, never the original
one. The `.stats.tsv` file counts these proteins and the dropped hits.

## Compute

50 runs (5 arms x 10 seeds), ForgeAS-scalar rows, about 37 epochs on
average to early stopping in earlier runs.
* At the earlier 43 min/epoch (file-open bound), each run is about 27 GPU-h,
  about 1,300 GPU-h in total.
* At the 11 min/epoch measured for single-file rows, each run is about 7 h,
  about 350 GPU-h in total.

`scripts/cofstudy/bench_loader.py` measures data time with and without the
packed stores before anything is submitted. The primary stage alone is 20
runs.

## Deviations

**2026-12-02 — `cofactor_descriptor_rebuild.py` crash fix (ab9c089).**
The `verify` step aborted on both cached and freshly fetched files: the
diagnostic re-implementations assumed a numeric residue number, and at
least one cached CIF carries `.` in that field. The fix skips atoms
without a residue number and records a per-protein failure as an error
in the report rather than ending the run. Tooling only; no arm had been
run from the rebuilt descriptor, and the original extractor (variant
`extractor`) was unaffected.

**2026-12-02 — missing-AlphaFill scoring corrected (8c810be).**
`verify` scored proteins with no AlphaFill entry as mismatches rather
than as all-zero descriptors, which is what the original build produced
for them. Corrected so such proteins score as reproduced, and the gate
accepts any variant above 95%. Applied before the noleak build and
before any row-42 run. Under the corrected scoring `extractor` passed
at 0.998 (499/500, including 18 no-entry proteins).

Both fixes were carried in a separate unpacked copy outside the
repository; the checkout used by all 50 training runs stayed at 095023f
throughout, as the design section requires.

**2026-12-09 — expected paired-SD reduction did not occur.**
The power section anticipated that shared seeding would lower the paired
SD below the earlier unseeded 2.82 pp. The observed paired SD for the
primary contrast was 3.71 pp, close to the earlier sigma_run (3.70 pp).
The design therefore detected 3.70 pp at 80% power rather than the
2.81 pp projected. No analysis was changed; recorded because it bears on
how the primary null is read.

**2026-12-09 — exploratory rows in the supplementary table.**
The supplementary table reports all seven L1 contrasts at acc_L2 and
acc_L3. Family 2 pre-specifies only on-zero at those levels, so the
other twelve rows are exploratory and carry no Holm adjustment; they
are labelled as such and none is nominally significant.
