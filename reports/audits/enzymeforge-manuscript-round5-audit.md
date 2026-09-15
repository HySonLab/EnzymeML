# Paper–code audit (round 5): EnzymeForge manuscript

**Target** the working-tree paper at HEAD `aa848ba` on branch
`paper/correct-metric-conventions`, after round 4's twelve-item fix list was landed
(commits `d786bfa`, `ea30374`, `5544bfb`, `a0ba5a1`, `fbf1abc`, `aa848ba`).
**Date** 2026-08-17.
**Method** four **zero-context** auditors, one per section group, none given any
knowledge of this session, of rounds 1–4, of the plan, or of the commit messages.
Each was explicitly barred from `outputs/`, from `git log`/`show`/diffs, and from
treating any `.md` under `reports/` as evidence — several of those files now state
conclusions about the very claims under audit. Each was told that
`verify_paper_tables.py` passes and that this is **not** evidence a claim is correct.

This differs from rounds 1–4, which were lead-owned: the lead had written the text
being audited and therefore knew what each sentence was meant to say. Round 5's
auditors are the same model family, so this removes *context* bias, not model bias.

**Coverage**

| auditor | scope | primary evidence |
|---|---|---|
| A | `methods.tex`, `introduction.tex`, `related_work.tex`, `main.tex` | source code |
| B | `results.tex`, `discussion.tex` | `ground_truth/` per-seed JSON, `mcnemar.json` |
| C | supplementary §S1–S10 | processed pickles, `split_homology/`, run configs |
| D | supplementary §S11–S17 | sweep tables, GraphEC artifacts, `.pt` caches |

**Verification status.** Every finding in the BLOCKING and CONFIRMED sections below
was re-derived by the lead from the artifacts before being recorded here. Findings
marked `[A, unre-verified]` are auditor A's, reported as received; they are
plausible and specific but the lead has not independently reproduced them.

---

## BLOCKING

### R5-1 — The reported ForgeAS features are not isotonically calibrated `mismatch`

`methods.tex:213-214` "where $\hat p_i^{\text{cal}}$ is the isotonically-calibrated
catalytic probability"; also `methods.tex:124`, `main.tex:130-131`
("the ablation gains come from its calibrated catalytic-probability channel"),
`introduction.tex:63-64`.

Verified by the lead:

```
data/generated/forgeas_features/extraction_manifest.json
  → calibrator: None, calibrator_fitted: False, calibrator_metadata: None

column 0, forgeas_features/ (the cache every reported row reads):
  A0A009IHW8  L=269  unique=269  range [0.0012, 0.9980]
  A0A011QK89  L=388  unique=388  range [0.0014, 0.9220]
column 0, forgeas_features_noleak/ (genuinely calibrated):
  A0A009IHW8  L=269  unique= 20  range [0.0000, 0.3513]
  A0A024RXP8  L=514  unique= 17  range [0.0000, 0.3598]
```

All-unique continuous values are raw MC-mean sigmoid scores. The 16–20 unique
values per protein in the `noleak` cache are the step function characteristic of
isotonic regression. Both headline rows record
`active_site_cache_dir: .../data/generated/forgeas_features` in their
`config.json` — the uncalibrated cache.

The word is wrong in four places, and the abstract's causal sentence attributes the
ablation gain to a property the features do not have. This matters most for the
headline MechSplit row, where that channel is one of only two input dimensions.

**Fix** either re-extract with a fitted calibrator and re-run, or strike
"isotonically-calibrated" from all four sites and say "raw MC-dropout mean
catalytic probability". The second is a wording fix; the first changes results.

### R5-2 — MechSplit training used 25,923 of 28,335 proteins, undisclosed `mismatch`

`methods.tex:20-21` ("The final dataset contains 34,644 enzymes");
`methods.tex:220-222` attributes the 30%-identity MMseqs2 filter **only** to
ForgeAS pretraining.

Verified by the lead:

```
mechsplit.pkl train_entries            : 28335
enzymeforge_v2/ablation/ids/train_mechsplit.txt : 25923  (strict subset)
train_entries ∩ train_filtered.fasta   : 25923  ← exactly the shipped ids file
enzymeforge_v2/ablation/ids/train_standard.txt  : 74487  (unfiltered)
```

`train_filtered.fasta` is the output of the 30%-identity MMseqs2 leakage filter
(`data/generated/forgeas_training/manifest.json`: `min_seq_id 0.3, coverage 0.5`).
So the filter was applied to the MechSplit *downstream training set* as well, not
just to ForgeAS pretraining, and the standard split had no equivalent filter.

`make_ids.py:178-183` writes `mechsplit["train_entries"]` directly, without
intersecting the filtered FASTA — so re-running the shipped code produces 28,335,
not the 25,923 that was actually trained on. The script does accept a
`--filtered-fasta` argument (default `train_filtered.fasta`) but the
MechSplit-train branch does not apply it.

Direction: the filter makes MechSplit *harder*, so it does not inflate the
headline MechSplit claim. But it is undisclosed data handling, it is asymmetric
between the two splits the paper compares, and the code does not reproduce the
artifact.

**Fix** disclose both the reduction and the asymmetry in Methods, and reconcile
`make_ids.py` with the shipped ids file.

### R5-3 — Availability URL is a private repository `mismatch`

`main.tex:135`, `main.tex:156`. Open since round 2. Deferred by the user on
2026-08-17: the repository will be made public separately. Recorded here because
round 5's auditors independently re-raised it, and it blocks submission.

---

## CONFIRMED (lead re-derived each)

### Results and discussion

- **R5-4** `results.tex:123` — "11.6% and 11.1% less data than the baseline" uses
  EF as the denominator. `(74487−66735)/74487` = **10.4%**, `(25923−23331)/25923`
  = **10.0%**. The quoted values are `(CLEAN−EF)/EF`. *(Note: the 23,331 figure is
  90% of 25,923, so this sentence is also downstream of R5-2.)*
- **R5-5** `results.tex:181` — a **second copy of the §S13 stratification claim**,
  missed when §S13 was corrected. Pairs 0.579 (the 197-protein "seen 1–4" bucket)
  with "218 test proteins" (= 21 absent + 197), and is still the undiffused value.
  Correct at λ=1: **0.645** for the 197 bucket, **0.633** pooled over 218.
- **R5-6** `results.tex:324` — Table 3's caption still says the baseline trains
  "up to 30 (patience 5)", "early-stopped at **5**--24", and that "the other three
  pairs are budget-matched". All three contradict the corrected §S8: the seed-42
  ceiling was **60**, the run reached **35**, and +G vs baseline is not matched.
- **R5-7** `discussion.tex:68` — "~3 hours of ForgeAS pretraining". The only
  ForgeAS logs (`forgeas_retrain_v2/v3.log`) span **11h46m** of continuous
  compute: 905 timestamps, max gap 1.8 min, no idle gap over 5 min, 10 epochs.
  The adjacent "~8 hours of training" is also unsourced. Caveat: the logs are
  named *retrain* and may not be the run behind the number, but they are the only
  evidence and contradict it ~4×.

### Supplementary

- **R5-8** `supplementary.tex:141` — S3's standard-train coverage **91.8%** uses
  the complete-feature denominator (68,090/**74,150**); every other row in the
  table uses the raw partition count, which gives **91.41%** (68,090/74,487).
  The table mixes two conventions while claiming coverage is uniform across
  partitions.
- **R5-9** `supplementary.tex:275` — S7 promises "per-**L2** heatmaps for **both**
  standard and MechSplit". Only `l1_heatmap.png` exists in each directory, there is
  no L2 heatmap anywhere in the repo, and `per_ec_breakdown/standard/` has 2 rows
  against `mechsplit/`'s 8.
- **R5-10** `supplementary.tex:397` — S10's caption asserts "**the pooled column**
  reproduces main-text Table 1 exactly". The printed table has no pooled column;
  only NEW-392 and Price-149 are shown. The arithmetic is right, but a reader of
  the table cannot check the caption.
- **R5-11** `supplementary.tex:216` — S5's "263K / 330K" for BridgeNetQuad
  compares **3-branch concat** against **4-branch gated**. It reads as a
  gated-vs-concat cost of +67K; the same-branch-count deltas are ~1.3–1.5K.
- **R5-12** `supplementary.tex:620` — "corrected $p < 10^{-3}$ **throughout**".
  Exactly one of 36 EF-vs-GraphEC comparisons has `p_holm = 0.00167`, and it is the
  one producing the quoted **+9.1 pp** lower bound.
- **R5-13** `supplementary.tex:960` — S16's heatmap is captioned "**hierarchical**
  F1". `analysis_per_ec_breakdown.py::plot_l1_heatmap` plots
  `aggregate_by_level(per_class, "L1")["macro_f1"]`, i.e. exact 4-digit EC macro F1
  grouped by L1 digit — a different and far smaller quantity than the `f1_L1` used
  in Tables 1/2/S11. Cell values are internally reproducible; the metric name is
  wrong.
- **R5-14** `supplementary.tex:630` — "roughly twice GraphEC's training data" is
  internally ambiguous: 1.94× the **34,467** GraphEC-feature-available set but
  0.90× the **74,487** nominal training file, and §S13 uses both figures
  (`:683`, `:704`).
- **R5-15** `supplementary.tex:1020` — the AR-head paragraph reproduces +7.2/+5.8 pp
  without the budget-confound caveat that Table 3's own caption carries.

---

## `[A, unre-verified]` — auditor A's remaining code-vs-claim findings

Reported as received. Specific and artifact-cited, but not independently
reproduced by the lead.

| id | site | claim vs code |
|---|---|---|
| A2 | `methods.tex:46` | "learned no-cofactor embedding" — the cofactor stream is `Linear(21,256)`+LN with no zero-vector special case; `no_cofactor_embed` exists only in `components.py` classes v2 never instantiates. The ~8% figure verifies (6,321/74,691 = 8.46%) |
| A3 | `methods.tex:8-10` | mapping "via EC number **and active-site residue pattern**" — `protein_mcsa_mapping.pkl` records `match_type` ∈ {ec_number: 41080, None: 378}; no residue-pattern match type exists. 2,574/34,644 MechSplit proteins are absent from the mapping entirely |
| A4 | `methods.tex:86-91` | "the remaining 1,382 are predicted with ESMFold" — `esmfold_pdbs/` holds **1,045**. 73,646+1,045 = 74,691 = the feature-cache size, and 75,028−74,691 = 337, so the downstream 99.6% and 337 are right; the sentence is internally inconsistent |
| A5 | `methods.tex:200` | Eq. 7's MLM conditional $p(x_j\mid x_{\setminus j})$ — no input masking occurs; the mask only selects which positions contribute, with `mean` reduction. Loss weights (1.0/0.5/0.1) undocumented |
| A6 | `methods.tex:197` | Eq. 6's Euclidean triplet — code uses **cosine** distance with in-batch hardest mining, margin 0.2, "same EC" at 3 digits. None of that appears in the manuscript |
| A7 | `methods.tex:283` | "A100 **40GB**" — the only device record in the repo (`inference_timing.json`) says **80GB** |
| A9 | `methods.tex:11-15` | "no two enzymes sharing a mechanism entry appear in different partitions" — M-CSA entry 377 has 6 train + 1 test protein. Root cause: entries assigned wholesale, but proteins map to up to 6 entries. 7 proteins affected (0.02%) |
| B1 | `methods.tex:250` | the AR "global flow" is called an **auxiliary** loss; `ar_global_weight = 0.6`, so it carries 60% of the gradient |
| B2 | `methods.tex:55` | "fused by a gated fusion bridge" — the headline MechSplit row `ar_scalar_forgeas` records `bridge_type: "concat"` |
| B3 | `methods.tex:121-137` | Eq. 6's $\mathbf F^{\text{emb}}\in\mathbb R^{L\times128}$ is **zero-width** in the headline MechSplit row: `active_site_dim: 2` → `nn.Linear(0,256)`, checkpoint weight shape (256, 0) |
| B4 | `main.tex:116-121` | "no difference reaching significance" over four quantities — `mcnemar.json['standard']` contains only `accuracy` and `acc_L1`; f1$_{L1}$ and macro F1 were never tested (McNemar does not apply to macro F1) |
| B5 | `methods.tex:220` | a 30%-identity filter "ensuring no test-set homologs appear in training" — the repo's own `withdrawn_pairs_realigned.json` shows pairs the estimator scored at 0.058 whose aligned identity is 0.686 |
| B8 | `introduction.tex:30-33` | the PLP example is logically inverted: two sequences at <30% identity cannot be co-clustered by a 40% cutoff, so they land in *different* clusters — which is the leakage being argued for |
| B9 | `introduction.tex:20-22` | "CLEAN reports 95.5% L1 accuracy", cited to the CLEAN paper, coincides exactly with `clean_results.json`'s `mechsplit.acc_L1 = 0.955143` for the released model. Possible mis-citation of an internal measurement |
| B6, B7, B10, B11 | various | wording: three f1 levels not four; macro-F1 parenthetical omits the union convention; "8 sequence-separation bins" is an 8-d embedding over 65 values; ESM-2 runs zero times at eval (cached) |

---

## Unverifiable (no artifact either way)

Pre-existing, and consistent with round 4's R2–R4.

- §S2's `ρ = −0.12, p = 0.18` — no script, no artifact. Auditor C's reconstruction
  gave **+0.456** (opposite sign) on a guessed methodology, so this is
  `unverifiable`, not `mismatch`. C also found a documented precedent:
  `paper/apply_revisions.py:110` carries a similar "no significant correlation"
  statistic tagged `add_todo(..., "Verify cluster size stats from data")`.
- §S17 "LayerNorm improved macro F1 by +3 pp" — no with/without ablation exists.
- §S13's protein-centric F1 with diffusion (0.489/0.430/0.568) — no saved artifact.
- §S13 "no test protein appears in its training file" — no overlap check saved.
- §S1's 2,412 / 337 completeness drop counts — not reconstructible from the cited
  artifacts.
- §S10's "387 carry AlphaFold models" — no per-protein structure-provenance record.
- `methods.tex:9` "M-CSA version 5.0" — no version recorded by `download_mcsa.py`.
- `methods.tex:273` "mixed precision causes silent NaN" — float32 verified, the
  causal claim is not.
- The `mechsplit.pkl` **build procedure** — `validate_mechsplit_artifact.py:6-11`
  states the building script is not in the repository. Contents verified; procedure
  not.
- External: SwissProt 3% multi-EC, UniProt 250M/0.5%, ESM3 98B, GraphEC's 5,106
  classes, DPFunc modality dropout, MAPred, and the `related_work.tex:64` priority
  claim.

---

## What the auditors confirmed

Substantial independent reproduction, recomputed rather than read off the page:
all of Tables 1, 2 and 3 including every Δ and bolded maximum; both full-sweep
tables S11 bit-exactly; every cell of S9, S10 and S12; the McNemar family with
Holm reimplemented from raw p-values at m=126/135 with zero error; the parameter
table by instantiating the model; the pooled-SD interval **1.35–1.66**; the
**1.51–2.03** drop ratio; §S15's four rank cells; the magnitude ratios
**re-measured from the `.pt` caches** rather than trusted from the JSON; the
scalar-vs-full deltas; the ForgeAS leakage ablation including the ±3.2 pp as the
paired per-seed sd; and the 3-seed epoch counts.

## Two observations about the process

**Two auditors disagreed on the epoch count, and the split is diagnostic.** B
reported "5, 24, 22 (verified from `epoch_history.json`)" — the original round-4
M1/M2 bug. C and D both read **35**, 24, 22. Seeds 43/44 have `len == max` by
coincidence, so the trap is invisible except at seed 42, where the tail starts at
epoch 31. Independent 2-of-3, with the dissenter using exactly the method that
produced the defect.

**The verifier passed 412 values while fifteen confirmed defects stood.** The
pattern is specific and is the lesson: R5-5 and R5-6 are duplicated claims in
`results.tex` whose counterparts in the supplementary *were* fixed and *are*
guarded. R5-8's cofactor check tests only the full-dataset row. The gap is not
check count but **claims restated in more than one file** — §S13 was corrected
without asking whether `results.tex` said the same thing.

## Sources

Paper: `paper/main.tex`, `paper/sections/*.tex`, `paper/supplementary.tex` at
`aa848ba`. Code: `enzymeforge_v2/`, `enzymeforge/`,
`new_enzyme_function_prediction/features/forgeas/`, `scripts/`, `paper/scripts/`.
Artifacts: `reports/**` (JSON/npz/log), `data/enzymeforge/processed/*.pkl`,
`data/generated/{forgeas_features,forgeas_features_noleak,esm2_650m_pt,esmfold_pdbs,forgeas_training}/`.
Prior rounds: `outputs/enzymeforge-manuscript{,-round2,-round3,-round4}-audit.md`
(withheld from all four auditors).
