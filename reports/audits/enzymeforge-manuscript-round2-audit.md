# Paper–code audit (round 2): EnzymeForge manuscript

**Target** `paper/main.tex`, `paper/sections/*.tex`, `paper/supplementary.tex`
**Codebase** this repository, branch `paper/correct-metric-conventions`, HEAD `27a0a06`
**Date** 2026-08-15
**Method** lead-owned, no subagents (see *Coverage and limits*)
**Scope** the 8 claims round 1 (2026-08-07) left `unverified`, plus its 3 open findings

## Summary

Every one of the eight claims round 1 could not reach is now checked against the
shipped artifacts, and **all eight are numerically correct** — several to more
decimal places than the paper claims. The dataset counts in the abstract
(34,644 / 6,309 / 293 / 256 / 37 / 5.9%) reproduce exactly, as do the M-CSA
partition, the cofactor dimension, the 5,106-class count, the AR head's
internals, and every figure in the ForgeAS leakage ablation including the
±3.2 pp.

The paper's *arithmetic* is in good shape. What this round found instead is a
gap between what the numbers count and what the prose says they mean. One
sentence in the structure-stream paragraph is literally true on every count and
still leaves a reader with the wrong picture of the test set: 154 of the 541
standard-split test proteins — including **all 149 Price-149 proteins** — carry
ESMFold structures and identically-zero cofactor features, not AlphaFold
structures with measured cofactors.

Separately, round 1's top-priority action is still open, and the one external
check it deferred came back bad: **the repository URL printed twice in the
paper is private and returns 404.**

## Critical

### C1 — The availability URL is a private repository

`paper/main.tex:135` (Availability and Implementation) and `:156` (Data and Code
Availability) both print `https://github.com/HySonLab/EnzymeML`. Round 1 marked
this `unverified`. It is now verified, and it fails:

```
$ gh api repos/HySonLab/EnzymeML --jq '{private, visibility, pushed_at}'
{"private": true, "visibility": "private", "pushed_at": "2026-08-04T08:36:08Z"}

WebFetch https://github.com/HySonLab/EnzymeML  →  HTTP 404 Not Found
```

The repo exists and is actively pushed to; it is simply not public. Every
reviewer who clicks either link gets a 404, and the sentence promising "code,
trained model checkpoints, MechSplit benchmark splits, and ForgeAS features"
resolves to nothing.

This is the single highest-severity item in either audit round. It is not a
writing defect — no rewording fixes it. Status: `verified` defect.

## Major

### M3 — "AlphaFold DB covers 99.6%" is coverage of the backfilled artifact, not of AlphaFold DB

`methods.tex:85-88`: "AlphaFold DB…, which covers 99.6% of our 75,028-protein
standard (CLEAN) dataset (the 337 training proteins without AlphaFold structures
are excluded from training; all test proteins have structures)."

Measured against the artifact the training and eval code actually reads
(`all_structures.pkl`, the default in `train.py:1214` and
`ablation/run_sweep.py:716`), every number checks out:

```
all_structures.pkl: 74,691 entries
standard train missing: 337   test missing: 0   coverage: 99.5508%
```

But `all_structures.pkl` is not AlphaFold DB. It is AlphaFold DB **plus 1,045
ESMFold structures** added by `scripts/backfill_missing_structures.py`, whose
docstring is explicit: *"Backfill missing structures via ESMFold… Covers both
training proteins (AlphaFold DB returned 404) and test-set proteins (NEW-392,
Price-149) that were never processed."* Against the pre-backfill snapshot
`structure_index.pkl`:

```
structure_index.pkl (AlphaFold-only): 73,646 entries → coverage 98.16%
backfilled: 1,045 total = 891 standard-train + 154 standard-test
```

So AlphaFold-DB-only coverage is **98.2%, not 99.6%**, and the count of training
proteins AlphaFold DB lacks is **1,228, not 337** — 337 is what remains *after*
ESMFold filled 891 of them.

The clause that matters most is "all test proteins have structures". True — but
only because 154 test proteins were given ESMFold structures. The subject of
that sentence is AlphaFold DB, so it reads as an AlphaFold coverage claim.

**Fix.** Attribute the 99.6% to the assembled structure set and name the split:
AlphaFold DB covers 98.2%; ESMFold fills the remainder; 337 training proteins
remain unresolved and are excluded. Status: `verified` mismatch.

### M4 — 100% of Price-149 runs on ESMFold structures and zero cofactor features

The ESMFold backfill is not spread evenly across the test set. It lands almost
entirely on one benchmark:

```
standard test 541 | ESMFold-backfilled 154 = 28.5%
  of NEW-392  :   5 / 392
  of Price-149: 149 / 149   (100%)
```

`backfill_missing_structures.py:190-197` also writes **zero cofactor features**
for every protein it fills — *"Adds zero cofactor features since AlphaFill
requires AlphaFold structures specifically."* Measured:

```
standard test (541): all-zero cofactor features 261 = 48.2%
  of which ESMFold-backfilled: 154
```

Cofactor is one of the four fused branches (`bridgenet_quad.py:41`, "Default 4
(seq + struct + cofactor + ForgeAS)"). For 154 test proteins that branch is
identically zero *by construction of the backfill*, not because those enzymes
lack cofactors — and the model cannot distinguish the two cases at input. The
remaining 107 zeros are legitimate AlphaFill "no transplanted ligand" results.

Consequence for Table 1: the standard split pools NEW-392 and Price-149, so
roughly a quarter of the headline test set is evaluated under a degraded
modality the methods section describes as fully present. MechSplit is far less
affected (`test 6,309 | ESMFold 168 = 2.66% | zero cofactors 480 = 7.6%`), which
is worth saying explicitly since it makes the MechSplit results the more robust
of the two.

**Fix.** Disclose in the structure/cofactor paragraphs that Price-149 is
ESMFold-derived with null cofactor features, and report the standard-split
zero-cofactor fraction. Status: `verified` mismatch.

### M5 — The 541-protein test set's composition is never stated in the main text

The paper refers throughout to "541 standard-split test proteins" without
saying what they are. `grep -rn "Price\|NEW-392" paper/sections/ paper/main.tex`
returns **nothing**; NEW-392 appears once in the whole manuscript
(`supplementary.tex:541`) and only to quote GraphEC's published numbers. The
composition — CLEAN's NEW-392 (392) + Price-149 (149) — is recoverable only
from `enzymeforge_metadata.pkl`.

These are two well-known CLEAN benchmarks with very different difficulty, and
Price-149 is the one M4 shows is degraded. Naming them costs one clause and is
what lets a reader compare against the CLEAN literature at all. Status:
`verified` omission.

### M1, M2, m1 from round 1 — all three still open

HEAD has not moved since round 1, and none were silently fixed:

| # | Finding | Current state |
|---|---|---|
| M1 | Sweep breadth "17 configurations on the standard split"; both artifact dirs hold 19 | `methods.tex:311` still reads `17`, two lines above `:317` "19 candidates" |
| M2 | "patience 5, or 8 for the 50-epoch runs" — no code path sets 8 | `methods.tex:272` unchanged; `train.py:119` still `patience: int = 5`, sole definition |
| m1 | "Four prediction heads are trained jointly" — Head D is inference-time MC dropout | `methods.tex:186` unchanged |

## Minor

### m2 — `AutoregressiveECHead`'s own docstring contradicts its `forward`

Here the **paper is right and the code comment is wrong**, which is the failure
mode most likely to mislead someone reimplementing from the repo.

`enzymeforge/models/components.py:458-460` (class docstring): *"The final
`logits` key blends both flows via a learned gate: `logits = gate * local_L4 +
(1 - gate) * global_L4`"*, and `:632` repeats "gated blend of local + global at
L4". But `:505-507` states *"No fusion gate — HIT-EC keeps local/global flows
separate"*, and `forward` does exactly that:

```python
# logits = local flow L4 (hierarchy-constrained, used for metrics)
outputs['logits'] = outputs[f'level_{self.num_levels}']
```

`methods.tex:240-245` describes the real behaviour correctly (local flow for
metrics, global flow as auxiliary loss). **Fix the docstring, not the paper.**

## Verified as correct

All eight round-1 `unverified` claims, closed by direct measurement.

| Claim | Measured | Source |
|---|---|---|
| 34,644 enzymes; 6,309 test | 28,335 + 6,309 = 34,644 | `mechsplit.pkl` |
| M-CSA 1,002 assigned; 802 train / 200 test | `num_clusters` 1002; stats 802/200 | `mechsplit.pkl["stats"]` |
| 293 test ECs, 256 unseen, 37 recurring | 293 / 256 / 37 exactly | `ec_labels.pkl` × `mechsplit.pkl` |
| "5.9% of test proteins" | 374 / 6,309 = **5.93%** | same |
| 75,028-protein standard set | `total_records` 75,028; 74,487 + 392 + 149 | `enzymeforge_metadata.pkl` |
| 337 excluded; all test have structures | 337 train missing, 0 test missing | `all_structures.pkl` (but see M3/M4) |
| Cofactor descriptor 21-d, 20 types | `cofactor_feature_dim: 21`, tensor `(269, 21)` | metadata + `all_cofactors.pkl` |
| 5,106 EC classes | `num_classes: 5106`, `ec_to_idx` len 5106 | metadata |
| AR head: 64-d parent embedding | `parent_embed_dim=64` | `components.py:473` |
| AR head: EC-tree child masking | `child_mask_l1l2/l2l3/l3l4`, `masked_fill(~mask, -6e4)` | `ec_tree.py:59-80`, `components.py:568` |
| AR head: dual-flow, local→metrics | local cascade + independent global heads | `components.py:484-511, 542-577` |
| ForgeAS dual cross-attention | `DualCrossAttention` = `seq_to_struct` + `struct_to_seq` | `forgeas/model.py:344-364` |
| Leakage: 0.471±0.020 vs 0.461±0.015 | 0.47128 ± 0.01996 vs 0.46098 ± 0.01464 | `leakage_ms/summary_3seed.json` |
| Leakage: +1.0±3.2 pp | `leakage_specific_pp` 1.0303; std of the 3 paired per-seed diffs (−2.65/+2.98/+2.76) = 3.19 | same |
| Leakage: 3,392 proteins removed | `excluded_proteins: 3392` | `leakage_ablation/summary.json` |

### Guards still green

```
$ python scripts/verify_paper_tables.py
checked 288 values against reports/ground_truth/
all EnzymeForge table cells match the ground truth      → exit 0

$ python -m pytest tests/ -q
39 passed in 28.96s
```

## Reproduction risks

- **R1 — still unpushed, and still the top action.** `HEAD` is 12 commits ahead
  of `origin/paper/correct-metric-conventions`. The unpushed set is the entire
  correction campaign — the GraphEC reframing, the CLEAN margin withdrawal, the
  seeded sweep driver, `verify_paper_tables.py`'s extension, the abstract and
  p-value checks. Round 1 flagged this on 2026-08-07; a week later it is
  unchanged. This project has already lost one round of this work (PR #8,
  closed unmerged). Combined with C1, the correction work is simultaneously
  absent from the public URL *and* absent from the remote.
- **R5 — the shipped metadata advertises a different encoder, and the loader
  would accept it silently.** `enzymeforge_metadata.pkl["config"]` records
  `embedding_backend: 'esmc-local'`, `embedding_dim: 1152`. The paper claims a
  frozen ESM-2 650M at 1280-d (`methods.tex:57,72,181`), and the reported runs
  do use it — `train.py:1216` and `run_sweep.py:104,720` default to
  `data/generated/esm2_650m_pt` with `input_dim: int = 1280`. The metadata is a
  stale March artifact. The risk is that `train.py:1306-1308` **infers
  `input_dim` from whatever cache it is handed** rather than asserting 1280, and
  `data/enzymeforge/processed/embeddings_pt/` (74,760 files, the 1152-d ESM-C
  cache) still sits on disk. A reproducer following the metadata trains a
  different model and gets no error. An assertion on the expected dim would
  close this.
- **R2/R3/R4 carry over** from round 1: DOCX divergence via the non-re-runnable
  `apply_revisions.py`; third-party reproduction unproven (checkpoints + ≥16 GB
  GPU, `reproduce_tables.sh` not executed here). R4 is now resolved *as a
  finding* — it became C1.

## Coverage and limits

All eight round-1 `unverified` claims are closed. **No subagents were used** —
this session's harness forbids `Agent` unless the user requests it, so every
result above comes from a command run directly in the lead session. Nothing was
delegated, and nothing is reported as delegated.

Not re-checked this round (verified in round 1 at this same HEAD, unchanged):
the architecture constants, training hyperparameters, and the five 2026-07-29
defects. See `outputs/enzymeforge-manuscript-audit.md`.

Still `unverified`:

- Whether the 154 ESMFold test structures materially change Table 1's numbers.
  Establishing that needs a re-evaluation on an AlphaFold-only subset, which
  requires checkpoints and a GPU. The *disclosure* defects (M3–M5) stand
  regardless of how that turns out.
- `scripts/reproduce_tables.sh` end-to-end (R3).
- Whether the 149 Price-149 proteins are genuinely absent from AlphaFold DB or
  were merely never downloaded. The backfill docstring says "never processed",
  which suggests the latter — if so, real AlphaFold structures may be
  obtainable and M4 is fixable by regenerating rather than by disclosure alone.
  This is the highest-value follow-up.

## Recommendation

1. **Make the repository public, or change the URL** (C1). Nothing else in this
   report matters to a reviewer who cannot fetch the code.
2. **Push the branch** (R1). One command, and it has been outstanding a week.
3. **Check whether Price-149 has AlphaFold structures.** If yes, regenerate and
   M3/M4 shrink to a footnote. If no, disclose per M3/M4 — and consider
   reporting NEW-392 and Price-149 separately, since pooling them hides that the
   degradation is entirely inside one of them.
4. Close M1 (`17`→`19`), M2 (drop "or 8 for the 50-epoch runs"), m1 (three
   trained heads + MC dropout), and m2 (fix the `AutoregressiveECHead`
   docstring, which is the code's error, not the paper's).
5. Add a dimension assertion on the embedding cache (R5).

No table cell changes, and no experiment needs rerunning for items 1, 2, 4 or 5.

## Sources

Local, at commit `27a0a06` on `paper/correct-metric-conventions`:

- `paper/main.tex:135,156`; `paper/sections/methods.tex:13-24,85-95,186,210-245,272,311-317`
- `paper/supplementary.tex:538-552`; `paper/sections/results.tex`, `discussion.tex`
- `enzymeforge_v2/train.py:97,119,1214-1216,1306-1308`; `data_loader.py:408-468`
- `enzymeforge_v2/ablation/run_sweep.py:104,716,720`; `enzymeforge_v2/ec_tree.py:59-89`
- `enzymeforge_v2/bridgenet_quad.py:41`
- `enzymeforge/models/components.py:444-577,632`
- `new_enzyme_function_prediction/features/forgeas/model.py:297-364,479`
- `scripts/backfill_missing_structures.py:1-8,145-201`
- `scripts/verify_paper_tables.py`; `tests/`
- `data/enzymeforge/processed/{mechsplit,enzymeforge_metadata,structure_index,all_structures,all_cofactors,ec_labels}.pkl`
- `reports/ARTIFACTS.md`; `reports/reviewer_experiments/leakage_ms/summary_3seed.json`;
  `reports/reviewer_experiments/leakage_ablation/summary.json`
- Prior round: `outputs/enzymeforge-manuscript-audit.md`, `outputs/.plans/enzymeforge-manuscript-round2.md`

External, fetched during this audit:

- `https://github.com/HySonLab/EnzymeML` — **private, HTTP 404** (GitHub API:
  `"visibility": "private"`). Cited in the paper as the availability URL.

Cited in the paper, not fetched (`unverified`):

- M-CSA `https://www.ebi.ac.uk/thornton-srv/m-csa/`, UniProt
  `https://www.uniprot.org/`, AlphaFill `https://alphafill.eu/`, AlphaFold DB
  `https://alphafold.ebi.ac.uk/`
