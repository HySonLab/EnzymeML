# Paper–code audit (round 4): EnzymeForge manuscript

**Target** the **working-tree** paper — `paper/main.tex`, `paper/sections/*.tex`,
`paper/supplementary.tex`. Note that `discussion.tex`, `methods.tex`, `results.tex`
and `supplementary.tex` carry **uncommitted** round-3 fix edits on top of HEAD
`27a0a06`; this text has never been audited as a whole.
**Codebase** this repository, branch `paper/correct-metric-conventions`.
**Date** 2026-08-16.
**Method** lead-owned, no `Agent` delegation (session policy: only on explicit user
request), consistent with rounds 1–3. Every number below was read from a shipped
artifact, recomputed from saved predictions, or measured by instantiating the code.
Nothing is marked verified on the strength of a prior round.
**Scope** every quantitative and methodological claim in the current text, plus
round 3's two open items.

---

## Summary

**The results are in good shape and the round-3 fixes are real.** The new
Supplementary §S10 (provenance-partitioned standard split) reproduces to the last
digit — all 40 table cells, all 8 prose deltas, CLEAN's 13.0 pp drop, the four EF
drops and the "1.5–2.0×" ratio — and its pooled column reproduces main-text Table 1
exactly. The §S3 cofactor-coverage table, the methods' structure-provenance numbers
(98.2% / 73,646 / 1,382 / 154 / 28.5%), the §S9 homology table, the parameter counts
(to the last kilo-parameter), the ForgeAS leakage ablation, the convergent-evolution
analysis, the withdrawn-pairs table, the per-EC breakdown, the GraphEC
reproduction-gap accounting and every hyperparameter all verify against the
artifacts or the code. `verify_paper_tables.py` passes 288 values;
`validate_mechsplit_artifact.py` passes all 13 properties. Equations 1–6 match
`enzymeforge_v2/model.py` line for line.

What round 4 finds is concentrated in **the claims round 3 added or sharpened, which
no automated check guards**, and in **three long-standing implementation-detail
claims that were never measured**:

- The **epoch-budget disclosure is wrong on the standard split**. Round 3 sharpened
  it to "non-AR rows train at 30 epochs / patience 5"; 6 of the 9 non-AR standard
  runs were configured for **50** epochs, and the MechSplit seed-42 baseline for
  **60**. The latter also falsifies §S8's explicit claim that `+G vs base` is
  budget-matched "at 30/5".
- **§S13's GraphEC support stratification is computed on undiffused predictions**,
  contradicting the same section's statement that all GraphEC numbers now use
  diffusion at λ = 1. Recomputed with diffusion, the quoted 0.897 becomes 0.944.
- **The attention interpretability figure overstates its result**: in P05105,
  position 50 — one of the two residues the caption says coincides with an attention
  peak — ranks **44th of 139** and sits *below* the mean attention weight.
- **"GELU throughout"**, **"clamp logits to [-50, 50]"** and the **"~75:1 magnitude
  ratio"** (quoted three times) do not match the code or the shipped features:
  the model is ReLU throughout, the clamp is [-30, 30], and the measured ratio is
  ≤31:1 under any natural definition.
- **Two hardcoded supplementary cross-references point at the wrong sections**
  (S6 → should be S9; S11 → should be S13).
- Round 2/3's critical finding stands: **the availability URL is a 404**.

Below, every claim is labelled `verified`, `mismatch`, `imprecise`, or
`unverifiable`, with the claim's file:line and the evidence path.

---

## Critical

### C1 — The availability URL is a private repository `mismatch`

`main.tex:135`, `main.tex:156` — "Code, checkpoints, and MechSplit splits are
available at `https://github.com/HySonLab/EnzymeML`".

```
$ curl -o /dev/null -w "%{http_code}" https://github.com/HySonLab/EnzymeML   → 404
$ curl https://api.github.com/repos/HySonLab/EnzymeML                        → 404
$ git remote -v  → origin git@github.com:HySonLab/EnzymeML.git
```

The remote exists but is not public. Unchanged from rounds 2 and 3. Every
reproducibility statement in the paper — including the seven "available in the code
repository" pointers — is unreachable to a reader. This is the one finding that
blocks nothing internally and everything externally.

---

## Mismatches

### M1 — The non-AR epoch budget is 50 on the standard split, not 30 `mismatch`

`methods.tex:276–280` — "up to 30 epochs — 50 for the configurations carrying the
autoregressive head … The gated-fusion rows without the AR head train under the
30-epoch, patience-5 budget."
`supplementary.tex:284–287` — "every other row — including the gated-fusion variants
without the AR head — trains for up to 30 epochs (patience 5)."

Measured from each run's `config.json`:

| run | `epochs` | `patience` | paper says |
|---|---|---|---|
| `ablation_sweep_standard/baseline_no_forgeas` (s42) | 30 | 5 | 30/5 ✓ |
| `multiseed_standard/baseline_no_forgeas_seed43` | **50** | 5 | 30/5 ✗ |
| `multiseed_standard/baseline_no_forgeas_seed44` | **50** | 5 | 30/5 ✗ |
| `ablation_sweep_standard/gated_baseline` (s42) | 30 | 5 | 30/5 ✓ |
| `multiseed_standard/gated_baseline_seed43` | **50** | 5 | 30/5 ✗ |
| `multiseed_standard/gated_baseline_seed44` | **50** | 5 | 30/5 ✗ |
| `ablation_sweep_standard/gated_forgeas` (s42) | 30 | 5 | 30/5 ✓ |
| `multiseed_standard/gated_forgeas_seed43` | **50** | 5 | 30/5 ✗ |
| `multiseed_standard/gated_forgeas_seed44` | **50** | 5 | 30/5 ✗ |

Six of the nine non-AR standard runs — two of the three seeds behind Table 1's
`EF baseline` and `EF + G + FA` rows — ran under a 50-epoch ceiling. The stated
protocol is not the protocol that produced the numbers. This is a disclosure defect
rather than a results defect (patience-5 early stopping fired well below 50 in five
of the six runs: 8, 6, 41, 29, 6, 7 epochs), but the `gated_baseline_seed43` run
used 41 epochs, which the stated 30-epoch ceiling would have forbidden.

**Fix:** state the standard-split budget as 50/5 for the non-AR rows, or as
"30–50 depending on seed", and drop the sentence asserting a uniform 30/5.

### M2 — The MechSplit baseline ran under a 60-epoch ceiling, so `+G vs base` is not budget-matched either `mismatch`

`supplementary.tex:291–300` — "the concat baseline early-stopped at 5, 24 and 22
epochs and never approached **its own 30-epoch ceiling**. … The other three row
pairs in that table are budget-matched: … and both `+G+FA` versus `+G` and
**`+G` versus baseline at 30/5**."

`reports/ablation_sweep_mechsplit/baseline_no_forgeas/config.json` →
`{"epochs": "60", "patience": "5", "seed": "42"}`

The seed-42 MechSplit baseline was configured for **60** epochs, not 30. Seeds 43
and 44 were 30/5, so the ceiling is inconsistent across the three seeds that Table 2's
`EF baseline` row averages. Consequences:

1. "its own 30-epoch ceiling" is wrong for seed 42.
2. `+G vs base` pairs `gated_baseline` (30/5 in all three seeds) against a baseline
   that is 60/5 in one seed — so **three** of Table 3's four pairs are matched, not
   the four the caption implies, and the sentence explicitly naming `+G` versus
   baseline as matched "at 30/5" is false.

Materially this is benign — the seed-42 baseline early-stopped at 5 epochs and so
never approached either ceiling, which *strengthens* the paper's point — but the
caption and §S8 make a checkable claim that the configs contradict.

The parts of §S8 that **do** verify exactly: the AR rows ran 50, 38 and 37 epochs
(`ar_baseline` seeds 42/43/44) and the baseline early-stopped at 5, 24 and 22
(`baseline_no_forgeas` seeds 42/43/44); `+AR+FA` vs `+AR` is matched at 50/8;
`+G+FA` vs `+G` is matched at 30/5 in all three seeds.

### M3 — "GELU throughout" — the model is ReLU throughout `mismatch`

`supplementary.tex:229–231` — "**Activation functions:** GELU throughout; a softmax
over branches gates the fusion module, and a sigmoid activates the ForgeAS catalytic
probability head."

Every activation in the v2 network that produced every reported number is `ReLU`:

- `enzymeforge_v2/bridgenet_quad.py:60,63` — concat fusion MLP (2×)
- `enzymeforge_v2/bridgenet_quad.py:116` — gate MLP
- `enzymeforge_v2/bridgenet_quad.py:121` — gated output projection
- `enzymeforge_v2/model.py:230` — flat EC classifier

`nn.GELU` appears only in the **v1** package (`enzymeforge/models/components.py`),
which is not the model used for any reported result. The softmax-gate and
sigmoid-head halves of the sentence are correct.

### M4 — The logit clamp is [-30, 30], not [-50, 50] `mismatch`

`supplementary.tex:993` — "We use float32 throughout and clamp logits to
$[-50, 50]$ before softmax."

`enzymeforge/train/losses.py:78` — `logits = logits.clamp(-30.0, 30.0)`

No `±50` clamp exists anywhere in `enzymeforge/` or `enzymeforge_v2/`. The float32
claim is correct (no `autocast`, `GradScaler` or AMP path in `enzymeforge_v2/train.py`).

### M5 — §S13's GraphEC support stratification is undiffused, contradicting the same section `mismatch`

`supplementary.tex:755–760` — "**all** GraphEC numbers in this paper now use it
[label diffusion] at $\lambda = 1$, the setting most favourable to GraphEC."
`supplementary.tex:666–671` and `results.tex:180–183` — the support stratification:
acc$_{L1}$ = 0.524 (21 proteins, EC absent), 0.579 (197, seen 1–4×), 0.852 (216,
5–19×), 0.897 (107, ≥20×); exact-match 0.000 / 0.076 / 0.431 / 0.607.

Recomputed from `reports/graphec_baseline/graphec_standard_diffusion_predictions.npz`,
binning the 541 test proteins by their true EC's frequency in
`baselines/GraphEC/EC_number/data/EC_train.pkl` (74,487 entries — **verified
identical** to the CLEAN standard training split):

| bin | n | acc$_{L1}$ λ=0 | exact λ=0 | acc$_{L1}$ λ=1 | exact λ=1 | paper |
|---|---|---|---|---|---|---|
| absent | 34 | 0.412 | 0.000 | 0.412 | 0.000 | 21 / .524 / .000 |
| 1–4 | 216 | 0.653 | 0.130 | 0.722 | 0.153 | 197 / .579 / .076 |
| 5–19 | 184 | 0.837 | 0.435 | 0.891 | 0.478 | 216 / .852 / .431 |
| ≥20 | **107** | **0.897** | **0.607** | 0.944 | 0.720 | **107 / .897 / .607** |

The ≥20 bin matches the paper **exactly in size and in both metrics at λ = 0** and
not at λ = 1. The stratification is therefore computed on undiffused predictions.
My lower-bin sizes differ (34/216/184 vs 21/197/216), so the paper used a different
frequency definition there — probably multi-label EC counting — which I cannot pin
down because **no artifact or script in the repo produces these numbers** (see R3).

Impact: the main text leans on this ("its errors concentrate almost entirely in
sparsely supported EC classes … 0.579 … versus 0.897"). Under the diffusion setting
the paper says it uses everywhere, the spread narrows from 31.8 pp to 22.2 pp and
both endpoints move. The qualitative conclusion survives; the numbers do not.

**Fix:** either recompute the stratification at λ = 1, or state explicitly that this
one analysis is scored without diffusion and why.

### M6 — The attention figure's central claim is false for one of its two residues `mismatch`

`supplementary.tex:894–897` — "In P05105, attention peaks at positions **50 and 68**
(Glu35 and Asp52, the canonical catalytic dyad)"; figure caption
`supplementary.tex:911–913` — "Catalytic residues at positions 50 and 68 (arrows)
**coincide with attention peaks**."

Measured from `reports/attention_analysis_mechsplit/P05105_attention.json`
(`pool_attn`, L = 139, `catalytic_positions = [50, 68]`):

| position | attention weight | rank | vs mean (0.00719) |
|---|---|---|---|
| 68 | 0.05298 | **2 of 139** | 7.4× mean |
| 50 | 0.00550 | **44 of 139** | **0.76× mean — below average** |

Position 68 is a genuine peak. Position 50 is unremarkable — it carries *less* than
the average attention weight and 43 other positions carry more. The top-8 attention
positions are 69, 68, 59, 71, 67, 116, 78, 75; position 50 is nowhere near them.

P50717 fares better because the prose is vaguer: "it peaks near the corresponding
catalytic glutamate" — position 70 ranks 2 of 142 (0.04128) ✓, though position 52
ranks 30th.

The conclusion drawn — "The attention-pooling mechanism therefore focuses on
function-relevant residues, providing an interpretable basis for EnzymeForge's
predictions" — is supported by one residue in each of two homologous proteins, not
by the dyad as claimed.

**Fix:** report that attention concentrates on the catalytic **aspartate/glutamate
at position 68/70** and is unremarkable at the second dyad member, and soften the
caption. The section already carries an honest caveat about the two proteins being
homologues; this needs the same treatment.

### M7 — The "~75:1 magnitude ratio" is not supported by the shipped features `mismatch`

Quoted three times: `methods.tex:128` ("avoiding the ${\sim}$75:1 magnitude ratio
that a single shared projection would impose"), `methods.tex:290` ("75:1 magnitude
ratio between modalities"), `supplementary.tex:956–958` ("we observed a 75:1
magnitude ratio that caused the fusion MLP to ignore the smaller-magnitude
branches").

Measured over 51,864 residues from 120 cached ForgeAS feature tensors
(`data/generated/forgeas_features/*.pt`, [L, 130]):

| definition (embedding : scalar block) | ratio |
|---|---|
| mean absolute value per dimension | 3.5 : 1 |
| **block L2 norm per residue** (embedding is unit-normalised) | **30.6 : 1** |
| per-dimension standard deviation | 1.0 : 1 |
| max absolute value | 0.25 : 1 |

No definition reaches 75:1; the largest is 30.6:1. Separately, §S13 grounds the
figure in a *different* pair of quantities — "ForgeAS outputs calibrated
probabilities in [0, 1] while ESM-2 embeddings have magnitudes ${\sim}0.1$" — which
would give ~10:1, so the two statements of "75:1" are not even measuring the same
thing.

The **design conclusion is sound**: 31:1 is a large disparity and fully justifies
both the split projection (Eq. 4) and the per-branch LayerNorm. Only the number is
wrong.

**Fix:** quote the measured ratio (~30:1 on the block-norm definition), say which
quantities it compares, and add a line to a check script so it stays honest.

### M8 — "between 1.1 and 2.3 pooled standard deviations" does not reproduce `mismatch`

`discussion.tex:21–22` — of the four gated-fusion margins just quoted (+4.2 pp
acc$_{L1}$ and +3.9 pp acc$_{L2}$ on MechSplit; +3.5 pp accuracy and +3.0 pp
acc$_{L2}$ on standard): "These margins are between 1.1 and 2.3 pooled standard
deviations".

Recomputed from `reports/ground_truth/` (the four margins themselves all verify
exactly — see V-list):

| pooled-SD definition | resulting range |
|---|---|
| $\sqrt{(s_1^2+s_2^2)/2}$, ddof = 1 (the natural reading) | **1.35 – 1.66** |
| same, ddof = 0 | 1.66 – 2.03 |
| $\sqrt{s_1^2+s_2^2}$ | 0.96 – 1.17 |
| SE of the difference, $\sqrt{(s_1^2+s_2^2)/3}$ | 1.66 – 2.03 |
| $\max(s_1,s_2)$ | 1.14 – 1.59 |
| $\mathrm{mean}(s_1,s_2)$ | 1.37 – 1.79 |

No definition spans 1.1 to 2.3. The paper's tables use ddof = 1 (confirmed:
`ar_scalar_forgeas` acc$_{L1}$ population SD 0.0175 → sample SD 0.0214 → Table 2's
".481±.021"), under which the range is 1.35–1.66.

The **rhetorical point survives** — "we read them as consistent trends rather than
established effects" is true at 1.4–1.7 SD as much as at 1.1–2.3 — but the interval
is not a measured quantity.

### M9 — Two hardcoded supplementary cross-references point at the wrong sections `mismatch`

`main.tex` loads `xr` + `\externaldocument{supplementary}`, so `\ref`-based
cross-references resolve correctly. Three references in `results.tex` bypass that
and hardcode a number; two are wrong.

Actual section numbering (`\thesection` = `S\arabic{section}`, no resets):

| # | section | |
|---|---|---|
| S6 | Hyperparameter choices | |
| S9 | Train–test homology in each split | `sec:supp_seqid` |
| S10 | The standard test set is not homogeneous | `sec:supp_provenance` (new) |
| S11 | Full ablation sweep | `sec:supp_sweep` |
| S13 | GraphEC fair comparison details | `sec:supp_graphec` |

- `results.tex:52` — homology discussion cites "Supplementary Section **S6**".
  Homology is **S9**; S6 is Hyperparameter choices. **Wrong.**
- `results.tex:257` — the GraphEC MechSplit retrain is "reported in Supplementary
  Section **S11**". GraphEC is **S13**; S11 is the Full ablation sweep. **Wrong.**
  (Round 3 recorded "§S11 cites wrong artifact" as a 2026-07-29 defect; it was never
  fixed, and inserting §S10 moved the target one further away.)
- `results.tex:354` — "Supplementary Fig. **S3**" for the per-EC-L1 heatmap.
  **Correct** (S1 = architecture, S2 = attention subfigure pair, S3 = heatmap).

`supplementary.aux` (dated 2026-08-06, i.e. pre-§S10) records
`sec:supp_sweep → S10` and `sec:supp_graphec → S12`, confirming both the old and the
new numbering and that neither ever made "S6" or "S11" correct.

**Fix:** replace both with `\ref{sec:supp_seqid}` and `\ref{sec:supp_graphec}`.

### M10 — "scalar outperforms full ForgeAS (0.484 vs 0.394)" compares an unmatched pair `mismatch`

`supplementary.tex:970–973` — "On MechSplit, ForgeAS scalar features (probability +
uncertainty, 2 dimensions) outperform the full 130-d features (acc$_{L1}$ 0.484 vs.
0.394)."

Both values are from Table S7 (verified cells), but they are different
architectures:

| row | acc$_{L1}$ | AR head? | ForgeAS |
|---|---|---|---|
| `AR + FA (sc)` | .484 | **yes** | scalar |
| `FA (full, frozen)` | .394 | **no** | full 130-d |
| `AR + FA (full)` | .467 | yes | full 130-d |
| `FA (sc)` | .437 | no | scalar |

The quoted Δ = +9.0 pp bundles the scalar-vs-full contrast with the AR head, which
§S13 itself calls "the single largest improvement on MechSplit (+7.3 pp)". The
correctly matched contrasts are **+1.7 pp** (`AR+FA(sc)` vs `AR+FA(full)`) and
**+4.3 pp** (`FA(sc)` vs `FA(full, frozen)`) — 2× to 5× smaller than claimed.

This is the same defect class round 3 caught in Table 3's `+AR vs base` pair, one
section over, and it drives the paper's stated explanation for why scalar features
are preferred.

---

## Imprecise

- **i1** `methods.tex:313–314` — "Standard deviations are ${\leq}0.06$ across **all
  metrics and configurations** (largest: $0.057$ on f1$_{L1}$ for EF + G + FA on
  MechSplit)." Over the cells actually printed in Tables 1 and 2 the maximum is
  **0.0574** on exactly that cell — the claim is precisely right in that scope. But
  `standard/gated_baseline` f1$_{L2}$ has SD **0.0679**, so "all metrics and
  configurations" over-reaches. Narrow the scope to the reported cells.
- **i2** `supplementary.tex:898–899` and the figure caption at `:919` say P05105 and
  P50717 are at "**69.1%** Smith–Waterman identity over **139** aligned residues",
  while Table S10 (`tab:supp_convergent`, same pair, same alignment) prints
  **68.6%** over **137** columns. `withdrawn_pairs_realigned.json` gives 0.6861 /
  137 (or 0.6763 over the shorter sequence). Two numbers for one measurement in one
  document; Table S10's is the sourced one.
- **i3** `supplementary.tex:983` quotes the AR head at "+7.3 pp at L1" while
  `results.tex:300` and `discussion.tex:12` quote +5.8 pp. Both are correct — the
  first is single-seed (seed-42 sweep: .457 − .384), the second is the 3-seed mean
  (.4527 − .3950 = +5.77) — but neither is labelled, so the document appears to
  give two values for one quantity.
- **i4** `methods.tex:319–320` — "The ablation sweep evaluated **17** configurations
  on the standard split and 19 on MechSplit". `reports/ablation_sweep_standard/`
  holds 19 run directories. One (`edl_baseline`) is legitimately excluded — its
  `metrics.json` records `"skipped": true, num_samples: 0`. The other,
  `diffusion_forgeas` (accuracy 0.482, a post-hoc label-diffusion pass over
  `forgeas_full_frozen`'s predictions, `source_row` recorded in the artifact), is
  **omitted from Table S6 but included in Table S7** as "diffusion + FA" (.408).
  The two supplementary tables therefore count differently. No bolding changes
  (0.482 < G+FA's 0.527) and the selection-bias argument is unaffected, but the
  inconsistency should be stated.
- **i5** `results.tex:206` — GraphEC's diffusion is run at "$\lambda = 1$, the
  setting most favourable to it". True for accuracy (.366 > .349 > .327 > .320),
  macro F1 and acc$_{L1}$; **not** for AUROC, which is marginally higher at
  λ = 0.5 (0.95037 vs 0.95016). Negligible, but "most favourable" is a universal.
- **i6** `supplementary.tex:427–429` — EF variants lose "between 1.5 and **2.0**
  times CLEAN's drop". Measured: 1.50, 1.65, 1.68 and **2.03** (the baseline).
  Marginally outside the stated interval; say "1.5 to 2.0" → "1.5 to 2.0" holds only
  after rounding.
- **i7** `methods.tex:192` — "**Four** prediction heads are trained jointly",
  followed by three losses and then "The fourth head uses MC-dropout ($p=0.1$, 20
  forward passes)". MC-dropout is an inference procedure over the existing network,
  not a trained head. Code confirms three trained heads
  (`new_enzyme_function_prediction/features/forgeas/model.py`: catalytic classifier,
  EC-contrastive, MLM) plus `num_mc_passes = 20` at extraction time.

---

## Reproduction risks

### R1 — The automated guard does not cover anything round 3 added

`scripts/verify_paper_tables.py` passes **288 values** and is genuinely good: it
parses the `.tex` (not hardcoded expectations) and covers Tables 1/2/3, the two
supplementary sweep tables, the CLEAN and GraphEC rows, the structured abstract, the
significance prose and the training-set sizes. Its coverage gaps are exactly where
this round's findings sit:

| paper content | guarded? |
|---|---|
| Tables 1, 2, 3; Tables S6, S7; abstract; significance prose | **yes** |
| `discussion.tex` — *the file is never read by the script* | **no** (→ M8) |
| §S3 cofactor-coverage table | no |
| §S8 epoch/budget claims | no (→ M1, M2) |
| §S10 provenance table (40 cells + 8 deltas) | no |
| methods structure-provenance numbers (98.2 / 73,646 / 154 / 28.5%) | no |
| §S4 parameter counts | no |
| §S9 homology table | no |
| §S13 GraphEC stratification, protein-centric F1, MechSplit retrain | no (→ M5) |
| §S5 activations / dropout / LayerNorm claims | no (→ M3) |
| §S17 lessons-learned numbers | no (→ M4, M7, M10) |

The script's own docstring explains it exists because "hand-checking does not scale
to ~90 numeric cells". The round-3 edits added roughly 60 more cells and a dozen
prose numbers outside its reach, and 6 of this round's 10 mismatches are in that
unguarded region.

**Fix:** extend it to `discussion.tex`, the §S10 table (against
`reports/test_subset_sensitivity/summary.json`), the §S3 table, the §S9 table, the
epoch claims (against each run's `config.json` — this would have caught M1 and M2
mechanically), and the parameter counts (by instantiating the model).

### R2 — §S2's Spearman correlation has no artifact and no script `unverifiable`

`supplementary.tex:108–113` — "we computed the Spearman correlation between
per-class F1 drop (standard → MechSplit) and training class frequency. For the
EnzymeForge baseline, $\rho = -0.12$ ($p = 0.18$)".

No file under `reports/` contains this correlation, and no script computes it.
`scripts/cross_validate_similarity.py` mentions `spearman_rho` but for an unrelated
similarity check. This is the sole evidence for the paper's claim that MechSplit
degradation is not a class-rarity artifact — a load-bearing control with no
provenance.

### R3 — Three §S13 quantitative blocks have no saved artifact `unverifiable` / partly reproduced

- **Support stratification** (M5 above): no artifact, no script. I could not
  reproduce the bin sizes (21/197/216 vs my 34/216/184), only the ≥20 bin.
- **Protein-centric F1** — `supplementary.tex:766–767`: "we obtain F1 = 0.489
  (precision 0.430, recall 0.568)". No artifact; the nearest one
  (`graphec_new392_with_threshold.json`) gives 0.294/0.330/0.265 *undiffused*.
  **I reproduced it**: scoring `scores_lambda_1` on the 392 NEW-392 proteins against
  the multi-label truth in `ec_labels.pkl`, per-protein precision/recall averaged
  across proteins, threshold + top-1 kept → **F1 0.4902, P 0.4319, R 0.5668**.
  Verified.
- **The gap decomposition** — "Diffusion contributes roughly 6 pp of the difference
  and the metric convention roughly 20 pp, leaving about 35 pp unexplained."
  **Reconciles exactly** from the undiffused macro F1: 0.213 → 0.264 (diffusion,
  +5.1 pp) → 0.490 (protein-centric convention, +22.6 pp) → 0.841 (published,
  +35.2 pp unexplained); total 62.8 pp. Verified, but only after reconstructing the
  chain, because the paper does not name its starting point.

All three should be emitted to `reports/` by a script.

### R4 — Lessons-learned and cost numbers are unmeasured `unverifiable`

- `supplementary.tex:959` — LayerNorm before fusion "improved macro F1 by +3 pp".
  No before/after artifact exists.
- `discussion.tex:66–67` — "${\sim}$8 hours of training and ${\sim}$3 hours of
  ForgeAS pretraining on a single A100". No timing artifact for either;
  `reports/reviewer_experiments/inference_timing.json` covers *inference* only.
- `methods.tex:223–226` — the leakage ablation removes "the 3,392 pretraining
  proteins (9.2%)". The count is **hardcoded** in
  `scripts/run_leakage_ablation.sh:75` (`"excluded_proteins": 3392`) rather than
  measured, and the denominator implied by 9.2% (~36,870) is recorded nowhere.
  `forgeas_calibration.json` reports 31,137 proteins, against which 3,392 would be
  10.9%. The ablation's *results* verify exactly (see V-list); only the exclusion
  bookkeeping is unsourced.

### R5 — The shipped PDFs predate every round-3 fix `reproduction risk`

`paper/main.pdf`, `paper/supplementary.pdf` and `paper/supplementary.aux` are all
dated **2026-08-06**; `supplementary.tex` is dated 2026-08-15. The PDFs contain no
§S10, no provenance disclosure, no ablation-caption caveat and the old §S3 table.
The four edited section files are also **uncommitted**. Anyone reading the PDF, or
anyone checking out HEAD, sees the pre-fix paper.

**Fix:** recompile both documents (twice, for `xr`) and commit the section edits.

### R6 — MechSplit cannot be rebuilt from source `disclosed`

`supplementary.tex:62–69` states plainly that the split ships as a data artifact,
that the generating script is not preserved, and that
`scripts/build_mechsplit_v2.py` is a *different* split which consumes
`mechsplit.pkl` rather than regenerating it. This is the correct handling of an
irreducible gap, and `scripts/validate_mechsplit_artifact.py` checks all 13
properties the claims rest on (all pass). Recorded here as a standing risk, not a
defect.

### R7 — Artifact metadata contradicts the paper (paper is right) `reproduction risk`

- `reports/convergent_controlled/summary.json` records
  `"identity_method": "… identity over aligned columns"`, but the code
  (`scripts/analysis_convergent_controlled.py:120–137`) normalises identical columns
  by the **shorter sequence** for the `identity` field used in filtering — exactly
  what `supplementary.tex:854–857` says. The artifact's own metadata string is the
  wrong one.
- `reports/reviewer_experiments/inference_timing.json` notes "Excludes ProtTrans
  (~200 ms)". The sequence encoder is ESM-2 650M (`input_dim: 1280` in every run
  config) — a settled point. Stale artifact text only.

---

## Verified

Everything below reproduces from a shipped artifact, from saved predictions, or by
instantiating the code. Where the paper prints 3 decimals, most of these agree to 4.

**Automated checks**
- `scripts/verify_paper_tables.py` → 288 values, zero mismatches.
- `scripts/validate_mechsplit_artifact.py` → all 13 properties pass: n_train 28,335;
  n_test 6,309; n_total 34,644; 1,002 clusters; 802/200 M-CSA train/test entries;
  zero accession overlap; 293 test ECs; 37 recurring; 256 unseen; 5.93% of test
  proteins recurring.

**Tables 1, 2, 3** — every EF, CLEAN and GraphEC cell (via the verifier).
Independently: Table 3's four deltas recomputed from `reports/ground_truth/` →
+5.77/+6.65/+1.83, +2.79/+1.34/−0.46, −2.49/−0.34/+1.02, +4.16/+3.86/+0.39, matching
the printed +5.8/+6.6/+1.8, +2.8/+1.3/−0.5, −2.5/−0.3/+1.0, +4.2/+3.9/+0.4.

**Supplementary §S10 (new) — complete verification.** All 40 table cells (means and
SDs, both subsets, five models) reproduce from
`reports/test_subset_sensitivity/summary.json` to ±0.0005. All eight prose deltas:
NEW-392 +3.91/+1.39/+2.21/+4.51 pp, Price-149 −2.68/−1.05/+2.24/+1.44 pp. CLEAN's
cross-subset accuracy drop 12.95 pp → "13.0". The four EF drops −26.31/−21.84/
−21.39/−19.55 pp. The pooled column reproduces Table 1 exactly
(.490/.332/.950/.950; .466/.297/.930/.921; .503/.328/.948/.927; .504/.331/.965/.969;
.511/.329/.972/.974) and the pooled margin +2.09 pp → "+2.1".

**§S3 cofactor coverage — measured directly from `all_cofactors.pkl`** (74,691
tensors scanned): full dataset 91.54% → 91.5; standard training 91.83% → 91.8;
MechSplit training 92.93% → 92.9; MechSplit test 92.39% → 92.4; **standard test
51.76% → 51.8**. NEW-392: 280 of 392 non-zero (→ 112 zero ✓); Price-149: **0 of
149** ✓. The 48.2% fallback share ✓.

**Methods structure provenance — measured from `structure_index.pkl`** (73,646
entries): 73,646 / 75,028 = **98.16% → 98.2%** ✓; remainder 1,382 ✓; NEW-392 in
AlphaFold 387/392 ✓; Price-149 **0/149** ✓; 154 of 541 not AlphaFold =
**28.47% → 28.5%** ✓. `clean_records.pkl` splits: 74,487 train / 392 new392 /
149 price149 ✓.

**Split statistics** — `num_train_records` in every run's `metrics.json`: MechSplit
**23,331** ✓, standard **66,735** ✓, reduced GraphEC-matched set **30,998** ✓.
MechSplit 28,335 / 6,309 ✓; standard 74,487 ✓.

**§S9 homology table — every cell** from `reports/split_homology/split_homology.json`:
full-length standard 83.18/55.05/77.26/48.98 → 83.2/55.0/77.3/49.0; full-length
MechSplit 10.00/32.3/6.64/0.40 → 10.0/32.3/6.6/0.4; local standard
97.04/51.6/91.87/51.76 → 97.0/51.6/91.9/51.8; local MechSplit 25.58/32.6/17.61/1.55
→ 25.6/32.6/17.6/1.6. MMseqs2 release 18.8cc5c ✓, sensitivity 7.5 ✓, coverage
floors 0.8 / 0.0 ✓.

**Equations 1–6 match `enzymeforge_v2/model.py` line for line**
- Eq. 1 `LN(E W_s + b)` → `seq_norm(embedding_proj(embeddings))` (`:288`)
- Eq. 2 `LN(GearNet(X W_x, A))`, X ∈ ℝ^{L×5×3} flattened to 15 → `:291–293`
- Eq. 3 `LN(V_cof W_c + b)` → `:299–301`
- Eq. 4 `LN(F^sc W_sc + F^emb W_emb)`, separate projections **summed** before LN,
  split at columns 2/128 → `:306–312`, `_as_scalar_dim = 2`, `_as_embed_dim = 128`
- Eq. 5 concat MLP → `BridgeNetQuadConcat.fusion`
- Eq. 6 `π = softmax(MLP([H₁..H₄])) ∈ ℝ^{L×4}`, `LN(FFN(Σ πᵢHᵢ))` →
  `bridgenet_quad.py:143` (`softmax(dim=-1)` over branches), `:149` weighted sum,
  `norm(out_proj(fused))`. The "unlike independent per-modality sigmoids" contrast
  is correct.
- Eq. pool: `AttnPool(TransformerEnc(Z̃))`, the only sequence reduction → `:323–332`

**§S4 parameter counts — measured by instantiating the model**, every row exact:
seq proj 327,936 → 328K; GearNet + struct proj 465,152 → 465K; cofactor 5,632 → 6K;
ForgeAS proj 33,792 → 34K; concat bridge 262,656 → 263K; gated bridge 329,732 →
330K; cross-attention 1,315,072 → 1.32M; attention pooling 263,936 → 264K; flat
classifier 1,378,034 → 1.38M; AR head 1,711,996 → 1.71M. **Totals 4,019,954 →
~4.02M** and **4,455,296 → ~4.46M** ✓; discussion's "~4.5M trainable atop the frozen
650M ESM-2" ✓.

**§S6 hyperparameters — every row against run `config.json`**: LR 1e-4 ✓, weight
decay 1e-4 ✓, focal γ 2.0 ✓, focal α 0.25 ✓, warmup 500 ✓, patience 5/8 row-dependent
✓, d = 256 ✓, 4 heads ✓, GearNet layers 1 ✓, batch 16 with accumulation 4 (eff. 64) ✓,
modality dropout 0.15 ✓. AdamW β = (0.9, 0.999) ✓ (PyTorch defaults; only `lr` and
`weight_decay` are overridden). Label smoothing 0.1 applied to the flat head only —
`ec_focal_loss` receives it (`train.py:349–354`), `sigmoid_focal_bce` and the
evidential head do not ✓. float32 throughout, no AMP path ✓.
GearNet "1 > 2 on MechSplit" ✓ (0.4838 vs 0.4586, `gearnet_layer_ablation.json`).

**ForgeAS standalone (§ForgeAS quality) — every number** from
`residue_auc_summary.json`: 373 proteins ✓, 148,412 residues ✓, 1,834 catalytic ✓
(= 1.24% → "1.2%" ✓), ROC-AUC 0.7317 → 0.732 ✓, AP 0.0974 → 0.097 ✓, best F1 0.188
at threshold 0.9 ✓, GraphEC reference 0.9583 → 0.958 ✓.

**ForgeAS architecture — against
`new_enzyme_function_prediction/features/forgeas/`**: frozen ESM-2 650M, 1280-d →
256 ✓ (`DEFAULT_ESM_DIM = 1280`, `DEFAULT_HIDDEN_DIM = 256`); 3-layer GATConv ✓
(`DEFAULT_NUM_GAT_LAYERS = 3`), 4 heads ✓; 28-d edge features = 16 RBF + 4 quaternion
+ 8 sequence-separation ✓ (`graph.py`: `DEFAULT_RBF_BINS = 16`, 4-d unit quaternion,
8-d separation embedding); dual cross-attention ✓; 130-d output = calibrated
probability + MC-dropout σ + 128-d L2-normalised embedding ✓; isotonic calibration ✓
(`sklearn.isotonic.IsotonicRegression`); MC-dropout p = 0.1 ✓
(`DEFAULT_DROPOUT = 0.1`), 20 passes ✓ (`num_mc_passes = 20`); 30% MMseqs2 identity
leakage filter ✓.

**ForgeAS EC-leakage ablation — exact.** From the six run `metrics.json` files:
no-leak 0.4498 / 0.4893 / 0.4747 → **0.4713 ± 0.0200** → "0.471 ± 0.020" ✓; control
0.4763 / 0.4595 / 0.4471 → **0.4610 ± 0.0147** → "0.461 ± 0.015" ✓; paired
difference **+1.03 ± 3.19 pp** → "+1.0 ± 3.2" ✓ and correctly described as
indistinguishable from zero.

**§S14 convergent-evolution analysis — every number** from
`convergent_controlled/summary.json` plus `pairs.csv.gz`: 70,196 eligible proteins ✓;
5,796 same-EC / 49,902 background ✓; **1,477 EC classes and 8,299 proteins**
recomputed from the pair list ✓; medians 0.9846 / 0.9671 → 0.985 / 0.967 ✓; 61.09% /
28.97% → 61.1% / 29.0% ✓; AUROC 0.724 ✓; mean identity 0.1575 / 0.0487 → 0.158 /
0.049 ✓; identity-matched AUROC 0.7409 → 0.741 at 0.0918 / 0.1575 → 0.092 / 0.158 ✓;
stratified AUROC 0.6387 / 0.6036 / 0.7015 / 0.7707 / 0.9354 → 0.639 / 0.604 / 0.702 /
0.771 / 0.935 ✓; 0–5% band 1,339 vs 32,407 pairs ✓; 20–30% band resting on 304
background pairs ✓; BLOSUM62, gap open −11, extend −1 ✓; normalisation by the shorter
sequence ✓ (code, `:128–137`).

**Table S10 withdrawn pairs — every cell** from `withdrawn_pairs_realigned.json`:
5.8/68.6/137 ✓, 7.0/69.2/842 ✓, 8.1/40.8/446 ✓, 8.9/54.2/840 ✓, 15.9/49.1/794 ✓;
coverage 0.9856–1.0877 → "0.99–1.09" ✓; "41–69% identity" ✓ (40.8–69.2).

**GraphEC — Table 1 row and the reproduction-gap accounting.** From
`graphec_standard_diffusion.json` at λ = 1: accuracy 0.3660 → .366 ✓, macro F1 0.2638
→ .264 ✓, acc$_{L1}$ 0.8041 → .804 ✓, f1$_{L1}$ 0.8388 → .839 ✓. AUROC recomputed
(macro OvR, tie-aware) = **0.9502** → .950 ✓ and it is indeed the highest value in
Table 1, above EF+G+FA's .944 and the AR variants' .933 ✓. Diffusion lift
0.320 → 0.366, 0.213 → 0.264, 0.749 → 0.804 ✓; λ = 0 reproduces the undiffused
scores bit-exactly ✓ (0.3197781885 in both files). Trained on 74,487 proteins ✓
(`EC_train.pkl` has exactly 74,487 entries, identical to the CLEAN train split).

**Table S9 (NEW-392) — recomputed from the saved predictions**, all five GraphEC
columns exact at λ = 1: accuracy **0.4209** → .421, AUROC **0.9579** → .958,
acc$_{L1}$ **0.8112** → .811, top-3 **0.5663** → .566, top-5 **0.6071** → .607. The
caption's "full pipeline including label diffusion (λ = 1)" is correct. The three EF
rows match `fair_comparison_new392.json` (baseline .531/.953/.967/.640/.671; G+FA
.577/.949/.974/.630/.676; G+AR+FA .556/.945/.982/.656/.671). *(No summary JSON is
saved for the GraphEC row — see R3 — but it is fully recomputable.)*

**§S13 reduced-training-set comparison — exact.** `fair_comparison_sweep/gated_forgeas`
(`num_train_records` 30,998): accuracy 0.36594 → 0.366 ✓, acc$_{L1}$ 0.80797 → 0.808
✓, macro F1 0.34331 → 0.343 ✓; GraphEC 0.32609 / 0.78261 / 0.35488 → 0.326 / 0.783 /
0.355 ✓; margins +3.99 → +4.0 pp ✓, +2.54 → +2.5 pp ✓, −1.16 → −1.2 pp ✓.

**§S13 MechSplit retrain — exact.** `graphec_mechsplit_retrained.json`: n = 168 ✓,
acc$_{L1}$ 0.4702 → 0.470 ✓, acc$_{L2}$ 0.2679 → 0.268 ✓, acc$_{L3}$ 0.1786 → 0.179 ✓,
f1$_{L1}$ 0.2087 → 0.209 ✓, f1$_{L2}$ 0.0482 → 0.048 ✓, f1$_{L3}$ 0.0296 → 0.030 ✓,
AUROC 0.5422 → 0.542 ✓, exact-match 0.000 ✓. Feature coverage: the log's final line
reads `Feature coverage: 795/34644 (2.3%)` ✓; 627 + 168 = 795 ✓; 627/28,335 = 2.21%
→ "2.2% of the available training data" ✓; 168/6,309 = 2.66% → "2.7% of the test
partition" ✓.

**Per-EC breakdown (§per_ec) — from `reports/per_ec_breakdown/mechsplit/`**:
`ar_scalar_forgeas` EC 1 = 0.5626 → 0.56 ✓ and EC 4 = 0.5718 → 0.57 ✓, and both are
the maximum across all rows ✓. `gated_forgeas` EC 5 = 0.4073 vs
`baseline_no_forgeas` 0.0829 = **+32.4 pp** → "+32 pp" ✓.

**MechSplit L3 constant-predictor baseline — recomputed**: the most frequent L3 class
in the test set is 3.1.1 with 927 of 6,309 proteins = **0.1469** → "0.147" ✓, and the
paper's acc$_{L3}$ = 0.140 does sit below it ✓.

**Discussion margins** — MechSplit gated fusion +4.16 / +3.86 pp → +4.2 / +3.9 ✓;
standard gated fusion **+3.51 pp accuracy** → +3.5 ✓ and **+3.02 pp acc$_{L2}$** →
+3.0 ✓; best MechSplit acc$_{L1}$ 0.4806 → 0.481 ✓ with concat fusion ✓
(`ar_scalar_forgeas` is non-gated); +7.0 pp over CLEAN ✓ (0.4806 − 0.411 = 6.96) and
+7.8 pp f1$_{L1}$ ✓.

**M-CSA provenance** — `mcsa_summary.txt`: 1,003 entries ✓, **874 unique EC
numbers** ✓, EC classes 1–7 ✓; 1,002 assigned in the shipped artifact (802 + 200) ✓,
disclosed as such ✓.

**Seeding disclosure** — `enzymeforge_v2/ablation/run_sweep.py:353` now calls
`seed_everything` ✓, added in commit `2161275` ("Seed the sweep driver's RNGs so
--seed actually controls the run"), which corroborates the paper's honest statement
that the *reported* numbers were produced without torch seeding and that the std
therefore bounds validation-resampling plus unseeded nondeterminism.

**Table 1 caption's re-evaluation claim** — every `reports/ground_truth/*.json`
carries `"reproduces": true`, so "re-evaluating the saved checkpoints, which
reproduce their logged accuracy and macro F1 exactly" ✓. Table S6's `stage2 + FA`
footnote (accuracy .486 re-derived vs .494 logged, all other rows within 5×10⁻⁴) ✓.

**Table row counts** — Table S6 prints 17 rows, Table S7 prints 19 ✓ (see i4 on what
the standard count excludes).

**External claims** (not checkable from this repo, flagged as such): UniProt release
2024_04 "250+ million sequences, fewer than 0.5% with experimentally validated EC";
CLEAN's published 95.5% L1 accuracy; GraphEC's published precision 0.887 / recall
0.799 / F1 0.841 / AUC 0.891 on NEW-392; "~3% of SwissProt enzymes have multiple EC
annotations"; ">8,000 classes" in the full EC tree.

---

## Ranked fix list

1. **C1** — make the repository public, or change the availability statement.
2. **M1, M2** — correct the epoch-budget disclosure (standard non-AR rows are 50/5
   for seeds 43/44; MechSplit seed-42 baseline is 60/5) and drop the claim that
   `+G vs base` is matched at 30/5.
3. **M5** — recompute the GraphEC support stratification at λ = 1, or state that it
   alone is undiffused; emit it to `reports/`.
4. **M6** — rewrite the §S15 attention claim and figure caption around position 68
   only; position 50 carries below-average attention.
5. **M9** — replace the two hardcoded `Section~S6` / `Section~S11` with `\ref`.
6. **M10** — replace the 0.484-vs-0.394 comparison with a matched pair (+1.7 pp or
   +4.3 pp).
7. **M3, M4, M7** — fix "GELU throughout" → ReLU, "[-50, 50]" → [-30, 30], and
   "~75:1" → the measured ~30:1 (naming the quantities compared).
8. **M8** — recompute or drop the "1.1 to 2.3 pooled standard deviations" interval.
9. **R1** — extend `verify_paper_tables.py` to `discussion.tex`, §S3, §S8 (epoch
   configs), §S9, §S10 and the parameter counts. This alone would have caught M1,
   M2, M8 and the parameter/coverage families mechanically.
10. **R2, R3, R4** — emit the Spearman control, the GraphEC stratification and
    protein-centric F1, and the LayerNorm/timing measurements to `reports/`.
11. **R5** — recompile both PDFs and commit the four edited section files.
12. **i1–i7** — the wording tightenings above.

---

## Sources

**Paper (this repository, working tree, branch `paper/correct-metric-conventions`)**
- `paper/main.tex`, `paper/sections/{introduction,related_work,methods,results,discussion}.tex`
- `paper/supplementary.tex`
- `paper/main.pdf`, `paper/supplementary.pdf` (stale, dated 2026-08-06 — see R5)

**Repository**
- `https://github.com/HySonLab/EnzymeML` — **404 / not publicly reachable** (C1)
- local remote: `git@github.com:HySonLab/EnzymeML.git`, HEAD `27a0a06` + 4 uncommitted
  section edits

**Code read or executed**
`enzymeforge_v2/{model,bridgenet_quad,train,ec_tree}.py`,
`enzymeforge_v2/ablation/run_sweep.py`, `enzymeforge/train/losses.py`,
`new_enzyme_function_prediction/features/forgeas/{model,graph,extract,calibration,data}.py`,
`scripts/{verify_paper_tables,validate_mechsplit_artifact,analysis_test_subset_sensitivity,analysis_convergent_controlled,run_leakage_ablation.sh}`

**Artifacts consulted**
`reports/ground_truth/{standard,mechsplit}/`, `reports/test_subset_sensitivity/summary.json`,
`reports/split_homology/split_homology.json`, `reports/significance/mcnemar.json`,
`reports/convergent_controlled/{summary.json,pairs.csv.gz,withdrawn_pairs_realigned.json}`,
`reports/forgeas_residue_validation/residue_auc_summary.json`,
`reports/graphec_baseline/*`, `reports/graphec_mechsplit/*`,
`reports/graphec_featuregen_mechsplit.log`, `reports/fair_comparison{,_sweep}/*`,
`reports/ablation_sweep_{standard,mechsplit}/*/{config,metrics,epoch_history}.json`,
`reports/reviewer_experiments/{multiseed,multiseed_standard,leakage_ms,leakage_ablation,control_ablation,gearnet_ablation}/`,
`reports/per_ec_breakdown/mechsplit/`, `reports/attention_analysis_mechsplit/`,
`reports/reeval_conventions/summary.json`,
`data/enzymeforge/processed/{clean_records,structure_index,all_cofactors,mechsplit,ec_mapping,ec_labels}.pkl`,
`data/generated/forgeas_features/`, `baselines/GraphEC/EC_number/data/EC_train.pkl`,
`new_enzyme_function_prediction/data/mcsa/mcsa_summary.txt`

**External references cited by the paper but not verifiable from this repository**
CLEAN (Yu et al. 2023), GraphEC (Song et al. 2024), M-CSA v5.0
(`https://www.ebi.ac.uk/thornton-srv/m-csa/`), AlphaFill (`https://alphafill.eu/`),
AlphaFold DB (`https://alphafold.ebi.ac.uk/`), UniProt (`https://www.uniprot.org/`)

**Prior rounds** `outputs/enzymeforge-manuscript-audit.md`,
`outputs/enzymeforge-manuscript-round2-audit.md`,
`outputs/enzymeforge-manuscript-round3-audit.md`
