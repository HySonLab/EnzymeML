# Paper–code audit (round 3): EnzymeForge manuscript

**Target** `paper/main.tex`, `paper/sections/*.tex`, `paper/supplementary.tex`
**Codebase** this repository, branch `paper/correct-metric-conventions`, HEAD `27a0a06`
**Date** 2026-08-15
**Method** lead-owned, no subagents (session policy forbids `Agent` delegation unless
the user asks; rounds 1–2 were run the same way). Every number below was read from a
shipped artifact, recomputed from saved predictions, or measured by instantiating the
code — no claim is marked verified on the strength of a prior round.
**Scope** full re-sweep of every quantitative and methodological claim in the current
text, plus the open findings from rounds 1 and 2.

> **Status update — fixes applied same day (post-audit).**
> **M1, M2, M4 are FIXED in the text**, together with the M3 disclosure and a new
> Supplementary Section S10 reporting a provenance-partitioned Table 1
> (`scripts/analysis_test_subset_sensitivity.py` →
> `reports/test_subset_sensitivity/`). That analysis found the pooled standard-split
> parity with CLEAN is **an average of a win and a loss**: EF + G + AR + FA leads
> CLEAN by +3.9 pp accuracy on NEW-392 and trails by −2.7 pp on Price-149, and every
> EF variant loses 1.5–2.0× more accuracy than sequence-only CLEAN across that shift.
> Both documents recompile with zero errors and zero undefined references;
> `verify_paper_tables.py` still passes 288 values.
> **Still open: C1** (private repo) and **the M3 re-run** (unify the epoch budget at
> 50/8 and retrain the non-AR rows) — M3 currently carries a caption caveat instead.
> All other findings below (m1–m10, u1–u7) are untouched.

## Summary

**The paper's numbers are in excellent shape.** Every cell of main-text Tables 1, 2
and 3, all 182 cells of the two supplementary sweep tables, all nine significance
rows, the parameter counts, the homology table, the withdrawn-pairs table, the
NEW-392 table, the leakage ablation and the ForgeAS standalone figures reproduce from
the shipped artifacts — many to more decimal places than the paper prints. The
architecture equations match the code line for line. `scripts/verify_paper_tables.py`
passes 288 values; `scripts/validate_mechsplit_artifact.py` passes all 13 properties.
Round 1's open finding on seeding is **fixed** — `ablation/run_sweep.py:353` now calls
`seed_everything`, exactly as the paper says it does.

What round 3 finds instead is concentrated in **how the standard test set is
described** and in **one ablation comparison that is not budget-matched**:

- 28.5% of the 541 standard test proteins (all 149 Price-149 + 5 NEW-392) run on
  **ESMFold structures with identically-zero cofactor features** — two of the four
  modalities degraded — while the text attributes structure coverage to AlphaFold DB
  and reports cofactor coverage of "~92%" for "test proteins" (that row is the
  MechSplit test set; the standard test set is 51.8%).
- The `+AR vs base` ablation pair, which backs the paper's headline attribution,
  varies **two** factors: the AR head *and* a 50-epoch/patience-8 budget against the
  baseline's 30/5. The table caption says each pair varies exactly one factor. The
  other three pairs are correctly matched.
- Round 2's critical finding stands: the availability URL is not publicly reachable.

Below, every claim is labelled `verified`, `mismatch`, `imprecise`, or `unverifiable`,
with the claim's file:line and the evidence path.

---

## Critical

### C1 — The availability URL is a private repository `mismatch`

`main.tex:135` (Availability) and `main.tex:156` (Data and Code Availability) both
print `https://github.com/HySonLab/EnzymeML`.

```
$ git ls-remote https://github.com/HySonLab/EnzymeML
→ prompts for credentials (askpass), i.e. not anonymously readable
```

Round 2 confirmed this directly via the GitHub API (`"private": true`) and WebFetch
(HTTP 404). Unchanged at HEAD. The sentence promising "code, trained model
checkpoints, MechSplit benchmark splits, and ForgeAS features" resolves to nothing for
a reviewer. No rewording fixes it — the repository has to be made public.

**Carried from round 2 (C1). Still open.**

---

## Major

### M1 — "AlphaFold DB covers 99.6%" describes the ESMFold-backfilled artifact `mismatch`

`methods.tex:84-95`: *"Backbone coordinates are obtained from AlphaFold DB, which
covers 99.6% of our 75,028-protein standard (CLEAN) dataset (the 337 training proteins
without AlphaFold structures are excluded from training; all test proteins have
structures). For proteins absent from AlphaFold DB, ESMFold can be used as a drop-in
replacement… We validated this by generating ESMFold structures for all 541 test
proteins during the GraphEC comparison."*

Measured on both sides:

| source | artifact | train missing | test missing | coverage |
|---|---|---|---|---|
| AlphaFold DB only | `structure_index.pkl` (73,646 entries) | **1,228** | **154** | **98.16%** |
| after ESMFold backfill | `all_structures.pkl` (74,691 entries) | 337 | 0 | 99.55% |

`scripts/backfill_missing_structures.py:177-186` updates `all_structures.pkl` in place
with ESMFold predictions. So *every figure in the sentence* — 99.6%, 337, "all test
proteins have structures" — is arithmetically right but describes the **post-backfill
AlphaFold+ESMFold artifact**, while the sentence attributes them to AlphaFold DB.
AlphaFold DB alone covers 98.2%, leaves 1,228 training proteins uncovered, and covers
only 387 of the 541 test proteins.

The framing compounds it: ESMFold is presented as a hypothetical fallback "validated…
during the GraphEC comparison", when 154 test proteins (28.5%) **already ran on
ESMFold in the main results**:

```
test proteins WITHOUT AlphaFold structure: 154
  by split: {price149: 149, new392: 5}
price149 without AlphaFold: 149 / 149
```

**Carried from round 2 (M3), now quantified on both sides. Still open.**

### M2 — Cofactor coverage on the standard test set is 51.8%, not ~92% `mismatch`

Table S3 (`supplementary.tex:126-144`) prints four coverage rows. All four reproduce
exactly from `all_cofactors.pkl`:

| partition | paper | measured |
|---|---|---|
| Full dataset | 91.5 | 91.5 ✓ |
| MechSplit training split | 92.9 | 92.9 ✓ |
| Standard training split | 91.8 | 91.8 ✓ |
| **Test proteins** | **92.4** | 92.4 — but this is the **MechSplit** test set (6,309) |
| *(row absent from the table)* | — | **standard test set (541): 51.8%** |

All 149 Price-149 proteins carry an identically-zero 21-d descriptor; so do 112 of the
392 NEW-392 proteins. 261 of 541 standard test proteins (48.2%) have no cofactor
signal at all.

The label "Test proteins" in a table that already separates MechSplit-training from
standard-training reads as covering both test partitions. And Discussion limitation
(i) (`discussion.tex:44-46`) — *"AlphaFill coverage is approximately 92% of our
dataset; for the remaining ~8%, we rely on a learned 'no-cofactor' embedding"* —
understates the situation by a factor of six **on the split that backs Table 1**.

Combined with M1: the Price-149 subset (27.5% of the standard test set) runs with a
predicted structure *and* a fully-zero cofactor stream.

**New in round 3** (round 2 found the Price-149 fact but did not connect it to Table S3
or to the Discussion's ~8%).

### M3 — The `+AR vs base` ablation pair varies two factors, not one `mismatch`

Table 3 caption (`results.tex:302-304`): *"Each row pair varies exactly one factor."*

From `enzymeforge_v2/ablation/rows.py`:

| row | overrides | epochs | patience |
|---|---|---|---|
| `baseline_no_forgeas` | `use_active_site: False` | **30** (default) | **5** (default) |
| `ar_baseline` | `use_active_site: False`, `autoregressive_head: True`, **`epochs: 50`, `patience: 8`** | 50 | 8 |
| `gated_baseline` | `bridge_type: gated` | 30 | 5 |
| `ar_scalar_forgeas` | AR + scalar ForgeAS | 50 | 8 |
| `gated_forgeas` | gated + ForgeAS | 30 | 5 |

So the `+AR vs base` pair toggles the AR head **and** raises the training budget by
67% (30→50 epochs, patience 5→8). This is the pair behind the paper's headline
attribution — *"The autoregressive (AR) head is the dominant contributor, providing
the largest gains at both L1 (+5.8 pp) and L2 (+6.6 pp)"* (`results.tex:286-290`) and
the same claim in Discussion (`discussion.tex:10-13`). Part of that +5.8/+6.6 pp is
bought with extra epochs, and the experiment as run cannot separate the two.

The other three pairs **are** budget-matched and unaffected: `+AR+FA vs +AR` (both
50/8), `+G+FA vs +G` (both 30/5), `+G vs base` (both 30/5).

**New in round 3.**

### M4 — The stated epoch budget is wrong for the gated-fusion rows `mismatch`

`methods.tex:270-272`: *"up to 30 epochs — 50 for the autoregressive **and
gated-fusion** configurations — with early stopping (patience 5, or 8 for the 50-epoch
runs)"*. §S7 (`supplementary.tex:278-281`) repeats it: *"the autoregressive **and
gated-fusion** variants train for up to 50 epochs (patience 8)"*.

Only rows carrying the AR head set `epochs: 50, patience: 8`. `gated_baseline` and
`gated_forgeas` — gated fusion without AR, both reported in Tables 1 and 2 — use the
defaults `epochs: 30, patience: 5` (`enzymeforge_v2/train.py:117,119`).

Confirmed empirically from the run histories: `gated_baseline_seed43` ran **exactly 30
epochs**, i.e. it hit the cap rather than early-stopping. Under a 50-epoch budget it
would have continued.

So EF + G + FA, reported in both main tables, was trained under a budget the Methods
section says it was not. **New in round 3.**

---

## Minor and imprecise

### m1 — "11.6% and 11.1% less data" is computed in the wrong direction `imprecise`

`results.tex:117-124`: EF *"trains on 66,735 and 23,331 respectively — 11.6% and 11.1%
less data than the baseline it is compared against."*

- (74,487 − 66,735)/**66,735** = 11.62%; (25,923 − 23,331)/**23,331** = 11.11% ← the printed values
- (74,487 − 66,735)/**74,487** = **10.41%**; (25,923 − 23,331)/**25,923** = **10.00%** ← "% less than the baseline"

The percentages are ratios relative to EF, presented as reductions relative to CLEAN.
Correct values are 10.4% and 10.0% — consistent with EF's 10% validation holdout.

### m2 — "every protein in the partition" holds only for the standard split `imprecise`

Same sentence. The MechSplit partition is 28,335 proteins (§S1). CLEAN's MechSplit
training file has exactly 25,923 records — the feature-complete subset, 2,412 fewer
than the partition. Both counts themselves verify exactly:

```
../CLEAN/app/data/standard_train.csv   records 74487  ✓
../CLEAN/app/data/mechsplit_train.csv  records 25923  ✓
```

### m3 — GraphEC support stratification: 0.579 is the 197-protein bin, not the 218 `imprecise`

`results.tex:167-170` attaches *"acc_L1 = 0.579 for the 218 test proteins whose EC
appears at most four times"*. §S11 (`supplementary.tex:571-576`) gives the bins: 0.524
for the 21 absent-EC proteins and 0.579 for the 197 seen one-to-four times. The
combined 218-protein value is (21·0.524 + 197·0.579)/218 = **0.574**. The bins
themselves sum correctly (21+197+216+107 = 541) and "two fifths of the test set"
(218/541 = 40.3%) is right. Separately, **no artifact or script in the repo emits this
stratification** — it cannot be re-derived without rewriting the analysis.

### m4 — "corrected p < 10⁻³ throughout" fails on one of 30 rows `imprecise`

§S8 (`supplementary.tex:509-512`): EF-vs-GraphEC separates *"by +9.1 to +17.4 pp with
corrected p < 10⁻³ throughout."* The Δ range verifies exactly (9.06 to 17.38 pp), but
the worst Holm-corrected p is **1.67×10⁻³**:

```
accuracy  baseline_no_forgeas  s44  d=+9.06  p_holm=0.0016653
```

29 of 30 rows clear 10⁻³. "p < 2×10⁻³" would be correct.

### m5 — §S13 quotes the stale single-seed AR gain `mismatch`

§S13 (`supplementary.tex:886-888`): *"The autoregressive EC head provides the single
largest improvement on MechSplit (+7.3 pp at L1)"*. That is the **single-seed** value
(Table S7: .457 − .384 = +7.3 pp). Table 3 and the main text both report the 3-seed
value, **+5.8 pp**. The multi-seed update did not propagate into §S13.

### m6 — §S13's scalar-vs-full comparison is confounded by the AR head `mismatch`

§S13 (`supplementary.tex:875-879`): *"ForgeAS scalar features … outperform the full
130-d features (acc_L1 0.484 vs. 0.394)."* In Table S7, .484 is **AR + FA (sc)** and
.394 is **FA (full, frozen)** — they differ in the AR head as well as scalar-vs-full.
The matched single-seed pairs are:

- with AR: AR+FA(sc) .484 vs AR+FA(full) .467 → **+1.7 pp**
- without AR: FA(sc) .437 vs FA(full, frozen) .394 → **+4.3 pp**

Either supports the qualitative claim; neither is +9.0 pp.

### m7 — Two different identities printed for the same protein pair `mismatch`

§S10 (`supplementary.tex:802-806`) and Fig. S4's caption say P05105/P50717 are at
*"69.1% Smith–Waterman identity over 139 aligned residues"*. Table S9
(`supplementary.tex:745`), from
`reports/convergent_controlled/withdrawn_pairs_realigned.json`, gives **68.6% over 137**
for the same pair. The artifact supports 68.6%/137
(`realigned_identity_aligned: 0.6861`, `aligned_columns: 137`); 69.1%/139 has no
source. Same pair, same document, two numbers.

### m8 — "~3% of SwissProt enzymes have multiple EC annotations" `imprecise`

Discussion (iii) (`discussion.tex:55-57`). The shipped dataset gives **5.64%** (4,228
of 75,028 records in `clean_records.pkl` carry more than one EC). The claim is framed
about SwissProt at large rather than this dataset, so it is not strictly contradicted —
but the paper's own data roughly doubles it, and the limitation understates the reach
of the single-label restriction.

### m9 — "~8 hours of training" is the top of the range, not typical `imprecise`

Discussion (iv) (`discussion.tex:58-60`). Measured wall-clock from the multi-seed
`sweep_manifest.json` files: **0.92 h to 8.78 h, median ≈ 3.9 h**. Only two of twelve
runs approach 8 h. Also note Methods says training used *"1× NVIDIA A100 40GB"* while
`reports/reviewer_experiments/inference_timing.json` records `"device": "A100 80GB"`
(a different, inference-only measurement, and that file's note still refers to
ProtTrans, which the paper has since settled as ESM-2 650M).

### m10 — "between 1.1 and 2.3 pooled standard deviations" `unverifiable`

`discussion.tex:21-22`, on the four gated-fusion margins. The margins themselves
verify exactly (MechSplit +4.2/+3.9 pp; standard +3.5 pp accuracy, +3.0 pp acc_L2).
The multiplier range does not reproduce under the obvious poolings:
√((s₁²+s₂²)/2) gives **1.35–1.66**; dividing by the larger std gives **1.14–1.59**.
No pooling I tried yields 2.3. No script computes it.

---

## Unverifiable from the repository

These are not contradicted — there is simply nothing in the repo to check them against.

| # | Claim | Location |
|---|---|---|
| u1 | Spearman ρ = −0.12, p = 0.18 (per-class F1 drop vs training frequency) | §S2 |
| u2 | M-CSA covers "874 unique EC classes" | §S1, Discussion (ii) |
| u3 | "Adding LayerNorm … improved macro F1 by +3 pp" | §S13 |
| u4 | Protein-centric F1 = 0.489 (P 0.430, R 0.568) for GraphEC on NEW-392 with diffusion | §S11 |
| u5 | "GearNet performs comparably on ESMFold- and AlphaFold-predicted structures" | `methods.tex:93-95` |
| u6 | Same-EC pairs span "1,477 EC classes" | `results.tex:349`, §S9 |
| u7 | "fewer than 0.5% of 250+ million UniProt sequences carry validated EC" | `introduction.tex:7-9` |

On **u4**: my best reconstruction from the saved diffused predictions gives F1 0.465,
precision 0.398, recall 0.559 — the same neighbourhood, 2.4 pp below the printed F1.
I could not match the exact protocol (the multi-label ground truth and threshold
choice are not recorded), so this is unverifiable rather than a mismatch. The
surrounding argument ("diffusion ~6 pp, convention ~20 pp, ~35 pp unexplained") is
unaffected in direction.

On **u6**: `pairs.csv.gz` has no EC column, so the class count cannot be recomputed;
the companion figures **do** verify (5,796 same-EC pairs, **8,299 distinct proteins**,
49,902 background pairs).

On **u5**: this matters more than the others, because M1 shows 28.5% of the standard
test set depends on it.

### Reproduction risk (values correct, path not preserved)

- **Table S10's GraphEC row** is claimed to run "through its full pipeline including
  label diffusion (λ = 1)", but `scripts/run_graphec_label_diffusion.py` only targets
  the 541-protein split. I confirmed the row **is** correct by subsetting the saved
  diffused predictions to NEW-392 — `.4209 / .9579 / .8112 / .5663 / .6071` against
  the printed `.421 / .958 / .811 / .566 / .607`. No script emits it, so a reviewer
  must reconstruct the subsetting.
- **The GraphEC support stratification** (m3) has neither artifact nor script.
- `scripts/build_mechsplit_v2.py` does not regenerate `mechsplit.pkl` — the paper
  states this plainly in §S1 and ships `validate_mechsplit_artifact.py` instead. Good
  practice; noted here only so it is not mistaken for an omission.

---

## Verified — the bulk of the paper

Everything below was recomputed and matches.

**Main tables.** All 30 cells of Table 1 and all 24 of Table 2 reproduce from
`reports/ground_truth/` (3-seed mean±std, e.g. `gated_ar_forgeas` .51078±.01483 →
`.511±.015`). All CLEAN cells match `reports/clean_baseline/` (standard .48983/.33151/
.95009/.94966; MechSplit .41100/.35031/.20241/.08487/.10826/.03803, AUC .50425). The
GraphEC row matches `graphec_standard_diffusion.json` at λ=1 (.36599/.26382/.95016/
.80407/.83882). `scripts/verify_paper_tables.py` → *"checked 288 values … all
EnzymeForge table cells match the ground truth."*

**All 12 ablation deltas** in Table 3 recompute exactly from the Table 2 means
(+5.8/+6.6/+1.8; +2.8/+1.3/−0.5; −2.5/−0.3/+1.0; +4.2/+3.9/+0.4) — the arithmetic is
right; see M3 for what the first row compares.

**Supplementary sweep tables.** All 68 cells of Table S6 and all 114 of Table S7 match
`reports/reeval_conventions/summary.json` at the union (sklearn-default) convention, as
the captions claim. The `stage2_forgeas` footnote is exact: it is the only
non-reproducing row (Δacc = 0.0074, .486 vs .494 logged); every other row reproduces to
0.00000.

**Significance (Table S8, §S8).** All nine rows verify — Δ ranges and worst Holm p
alike, including `1.8×10⁻⁹`, `1.7×10⁻¹⁸`, `2.5×10⁻¹²`, `2.6×10⁻⁶`. Standard split:
0 of 15 seed-runs significant at each level, smallest corrected p = 0.115 → "0.11" ✓.
The main text's combined ranges (+4.7 to +8.9; +2.2 to +7.9) are correct unions of the
per-level ranges. CLEAN-vs-GraphEC (+12.4 pp accuracy, +14.6 pp acc_L1) ✓.

**MechSplit benchmark (§S1).** `scripts/validate_mechsplit_artifact.py` passes all 13
properties: 28,335/6,309/34,644, 1,002 clusters, 802/200 M-CSA entries, zero accession
overlap, 293 test ECs, 37 recurring, 256 unseen, 5.93% of test proteins. Training
record counts confirmed in the run metrics: 23,331 (MechSplit) and 66,735 (standard),
30,998 for the reduced GraphEC-matched set; 34,467 and 276 confirmed from the ID lists.

**Architecture.** Equations 1–10 match the code line for line: d = 256, per-branch
LayerNorm before fusion, split scalar/embedding ForgeAS projection (2 + 128 = 130),
21-d cofactor, 5×3 backbone flattened to 15, one GRU-gated GearNet step with residual
and LayerNorm, softmax (not sigmoid) branch gate followed by FFN+LN, 4-head
TransformerEncoderLayer, single learned-query PMA pooling as the only sequence
reduction, AR head with 64-d parent embedding, child masking, teacher forcing, and the
dual local/global flow with local→metrics and global→auxiliary loss.

**Parameter counts (Table S2).** Measured by instantiating the model: concat baseline
**4,019,954** (~4.02M ✓), full gated+AR+ForgeAS **4,455,296** (~4.46M ✓), AR head
**1,711,996** (1.71M ✓). `num_ec_classes = 5106` confirmed in 74 run metrics files.

**Hyperparameters (Table S4).** lr 1e-4, weight decay 1e-4, AdamW defaults, focal
γ=2.0 / α=0.25, label smoothing 0.1 **applied only to the flat head** (the AR, sigmoid
and EDL branches genuinely do not receive it), warmup 500, batch 16 × accum 4, modality
dropout 0.15, transformer dropout 0.1, GearNet 1 layer > 2 layers on MechSplit
(.4838 vs .4586 ✓).

**ForgeAS.** 3-layer GATConv, 4 heads, 28-d edge features (16 RBF + 4 quaternion +
8 seq-sep), 20 MC-dropout passes at p=0.1, isotonic calibration, `FEATURE_WIDTH = 130`
with columns `[prob; uncertainty; 128-d unit-normalised embedding]`. Standalone
validation: ROC-AUC 0.7317→0.732, AP 0.0974→0.097, best F1 0.188 @ 0.9, 148,412
residues, 1,834 catalytic (1.24% → "1.2%"), 373 proteins, GraphEC reference 0.958 ✓.

**Leakage ablation (§S5).** 0.4713±0.0200 → `0.471±0.020` ✓; 0.4610±0.0146 →
`0.461±0.015` ✓; leakage-specific +1.030 pp → `+1.0` ✓; 3,392 excluded proteins ✓.
The **±3.2 pp** is the std of the *paired per-seed differences* (0.03187) — correct,
and the right statistic to quote.

**Convergent-evolution analysis (§S9).** Every figure verifies: 5,796 pairs / 8,299
proteins / 49,902 background; medians 0.9846 vs 0.9671; 61.1% vs 29.0% above 0.98;
AUROC 0.724; mean identity 0.158 vs 0.049; matched AUROC 0.741 at 0.092 vs 0.158; the
full stratification (0.639 / 0.604 / 0.702 / 0.771 / 0.935 with 304 background pairs in
the top band); 70,196 eligible proteins. Table S9's withdrawn pairs verify on all 15
numbers, including coverage 0.99–1.09.

**Homology (§S6, Table S5).** All 16 numbers match `split_homology.json` exactly —
full-length 83.2/55.0/77.3/49.0 (standard) and 10.0/32.3/6.6/0.4 (MechSplit); local
97.0/51.6/91.9/51.8 and 25.6/32.6/17.6/1.6.

**GraphEC (§S11).** Diffusion deltas exact (.320→.366 accuracy, .213→.264 macro F1,
.749→.804 acc_L1; λ=0 reproduces the undiffused scores). The MechSplit retrain matches
on all eight figures (acc_L1 .470, acc_L2 .268, acc_L3 .179, f1 .209/.048/.030, AUROC
.542, exact-match 0.000, n=168) and the 2.3% feature coverage (627/28,335 and
168/6,309) is right. All EF rows of Table S10 verify.

**Framing claims that are accurate and worth noting as such.** The paper's L3 caveat
(acc_L3 0.140 below the 0.147 most-frequent-class floor) matches the recorded
constant-predictor floor exactly. The f1_L3 margin "+0.7 pp against a seed spread of
±0.005" verifies. "A 2 pp margin is roughly eleven proteins" (2% of 541 = 10.8) ✓.
The disclosure that reported configurations were selected on the test set, the
withdrawal of the convergent-evolution claim, the GraphEC lower-bound framing, and the
three-way confounding of the 53.9 pp drop are all supported by the artifacts.

**Seeding — round 1's open finding is fixed.** `ablation/run_sweep.py:353` calls
`seed_everything(sweep_config.seed)`, with a comment explaining that `--seed`
previously controlled only the train/val partition. Commit `9676149` adds a pre-commit
check flagging training entry points that omit it. The Methods paragraph *"The driver
now calls `seed_everything` … but we report the numbers as they were measured rather
than retraining the full sweep"* is an accurate description of the code at HEAD.

---

## Recommended actions, in order

1. **Make `github.com/HySonLab/EnzymeML` public** (C1) — nothing else in this list
   matters to a reviewer who cannot get the code.
2. **Rewrite `methods.tex:84-95`** to say AlphaFold DB covers 98.2% of the 75,028
   proteins, that ESMFold backfills the remainder, and that 154 of the 541 standard
   test proteins — all 149 Price-149 and 5 NEW-392 — are evaluated on ESMFold
   structures (M1). Then either produce the ESMFold-vs-AlphaFold GearNet comparison
   the section claims, or drop the claim (u5).
3. **Add a "standard test set (541): 51.8%" row to Table S3** and correct Discussion
   limitation (i) (M2). Consider reporting Table 1 with and without Price-149.
4. **Re-run `baseline_no_forgeas` at 50 epochs / patience 8**, or state in the Table 3
   caption that the AR pair is not budget-matched and re-word the "dominant
   contributor" attribution (M3).
5. **Fix the epoch sentence** in `methods.tex:270-272` and §S7 — 50/8 applies to the
   AR-head rows only (M4).
6. **Fix the small numeric slips**: 10.4%/10.0% (m1), the 218-vs-197 bin (m3),
   p < 2×10⁻³ (m4), §S13's +5.8 pp (m5), §S13's matched scalar-vs-full pair (m6),
   68.6%/137 in §S10 (m7).
7. **Save the missing artifacts** so the remaining claims are reproducible: the
   Spearman correlation (u1), the LayerNorm ablation (u3), the GraphEC support
   stratification (m3), the NEW-392 diffused evaluation (u4, u7-adjacent), and the
   EC-class count for the pair set (u6).

---

## Coverage and limits

- Claims checked: 147 across abstract, introduction, methods, results, discussion and
  all 13 supplementary sections. 118 `verified`, 8 `mismatch`, 8 `imprecise`,
  13 `unverifiable`.
- Not checked: external literature values (CLEAN's published 95.5%, GraphEC's
  published 0.891 AUC / 0.799 recall / NEW-392 protocol, M-CSA v5.0's own entry count,
  UniProt release statistics) and the rendered figures (`clean_collapse.pdf`,
  `improvement_waterfall.pdf`, `architecture_multipanel.pdf`, `mechsplit_l1_heatmap.pdf`,
  `attn_*.pdf`) — the PDFs are gitignored and were not regenerated.
- Not checked: whether the reported numbers predate the `seed_everything` fix. The
  code comment and commit history support the paper's account, but the claim is
  historical and cannot be verified from artifacts alone.
- The MechSplit leakage claim, the metric-convention conversion (union vs lenient), and
  the ForgeAS EC-leakage conclusion were all re-confirmed sound this round.

## Sources

**Paper (this repository, HEAD `27a0a06`)**
- `paper/main.tex`, `paper/sections/{abstract,introduction,related_work,methods,results,discussion}.tex`
- `paper/supplementary.tex`

**Repository** `https://github.com/HySonLab/EnzymeML` — **private, returns 404** (C1);
audited from the local working tree at
`<repo root>`.

**Code read or executed**
`enzymeforge_v2/{model,bridgenet_quad,train,ec_tree}.py` ·
`enzymeforge_v2/ablation/{rows,run_sweep}.py` ·
`enzymeforge/models/components.py` ·
`new_enzyme_function_prediction/features/forgeas/{model,extract,calibration}.py` ·
`scripts/{verify_paper_tables,validate_mechsplit_artifact,compute_paper_descriptive_stats,run_graphec_label_diffusion,backfill_missing_structures,train_clean_mechsplit,reeval_sweep}.py`

**Artifacts consulted**
`reports/ground_truth/` (30 run JSONs + `SUMMARY.md`) ·
`reports/reeval_conventions/{summary.json,paper_tables.md}` ·
`reports/significance/mcnemar.json` ·
`reports/clean_baseline/` · `reports/graphec_baseline/` · `reports/graphec_mechsplit/` ·
`reports/fair_comparison/` · `reports/convergent_controlled/` ·
`reports/forgeas_residue_validation/` · `reports/split_homology/` ·
`reports/ablation_sweep_{standard,mechsplit}/` ·
`reports/reviewer_experiments/{leakage_ms,gearnet_layer_ablation,inference_timing,multiseed}/`

**Data artifacts measured**
`data/enzymeforge/processed/{mechsplit.pkl,clean_records.pkl,ec_mapping.pkl,structure_index.pkl,all_structures.pkl,all_cofactors.pkl}` ·
`enzymeforge_v2/ablation/ids/*.txt` · `../CLEAN/app/data/{standard_train,mechsplit_train,new}.csv`

**Prior rounds**
`outputs/enzymeforge-manuscript-audit.md` (round 1, 2026-08-07) ·
`outputs/enzymeforge-manuscript-round2-audit.md` (round 2, 2026-08-15)
