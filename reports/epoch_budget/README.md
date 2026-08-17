# Epoch budget per run — evidence for Supplementary §S8

Generated round 5, Phase 1 (round-4 findings M1 / M2). Machine-readable form in
`summary.json`.

## Method

For each paper row x seed x split: `config.json` gives the configured ceiling and
patience; `epoch_history.json` gives the last epoch actually trained.

**`epoch_history.json` is a truncated tail, not a full curve.** Its length is NOT the
epoch count — `max(entry["epoch"])` is. Example: mechsplit `baseline_no_forgeas` seed 42
has 5 entries, but they are epochs 31-35, so the run trained 35 epochs. Reading `len()`
there yields "5", which is exactly the number the current §S8 prints (see claim 3).

## Configured budgets

| | (30,5) | (50,5) | (60,5) | (50,8) |
|---|---|---|---|---|
| AR rows (22 runs) | — | — | — | **22** |
| non-AR rows (18 runs) | 11 | **6** | **1** | — |

## Last epoch trained

`CEILING` = the run reached its configured ceiling.

### standard

| row | AR | seed 42 | seed 43 | seed 44 |
|---|---|---|---|---|
| baseline_no_forgeas | – | 30/5 → 29 | 50/5 → 50 CEILING | 50/5 → 34 |
| gated_baseline | – | 30/5 → 26 | 50/5 → 44 | 50/5 → 35 |
| gated_forgeas | – | 30/5 → 30 CEILING | 50/5 → 40 | 50/5 → 32 |
| ar_baseline | AR | 50/8 → 50 CEILING | 50/8 → 48 | 50/8 → 50 CEILING |
| ar_scalar_forgeas | AR | 50/8 → 50 CEILING | 50/8 → 50 CEILING | 50/8 → 50 CEILING |
| gated_ar_baseline | AR | 50/8 → 50 CEILING | 50/8 → 50 CEILING | 50/8 → 50 CEILING |
| gated_ar_forgeas | AR | 50/8 → 50 CEILING | 50/8 → 50 CEILING | 50/8 → 48 |

### mechsplit

| row | AR | seed 42 | seed 43 | seed 44 |
|---|---|---|---|---|
| baseline_no_forgeas | – | **60/5 → 35** | 30/5 → 24 | 30/5 → 22 |
| gated_baseline | – | 30/5 → 23 | 30/5 → 30 CEILING | 30/5 → 29 |
| gated_forgeas | – | 30/5 → 25 | 30/5 → 18 | 30/5 → 28 |
| ar_baseline | AR | 50/8 → 50 CEILING | 50/8 → 38 | 50/8 → 37 |
| ar_scalar_forgeas | AR | 50/8 → 50 CEILING | 50/8 → 48 | 50/8 → 41 |
| gated_ar_baseline | AR | 50/8 → 43 | (missing) | (missing) |
| gated_ar_forgeas | AR | 50/8 → 50 CEILING | 50/8 → 35 | 50/8 → 41 |

## Audit of the five §S8 claims (`supplementary.tex:284-300`)

1. `:284-285` "AR configurations train for up to 50 epochs (patience 8)" —
   **verified.** All 22 AR runs are configured 50/8.
2. `:285-287` "every other row ... trains for up to 30 epochs (patience 5)" —
   **mismatch.** Wrong for **7 of 18** non-AR runs: all six standard seed-43/44 runs are
   50/5, and mechsplit `baseline_no_forgeas` seed 42 is 60/5.
3. `:292-293` "the AR rows ran 50, 38 and 37 epochs across seeds 42-44" —
   **verified** for mechsplit `ar_baseline`.
4. `:294-295` "the concat baseline early-stopped at 5, 24 and 22 epochs" —
   **mismatch.** Actual 35, 24, 22. The "5" is an `epoch_history` list-length miscount
   (entries are epochs 31-35).
5. `:295` "never approached its own 30-epoch ceiling" — **mismatch twice.** Its ceiling
   was 60, not 30; and it trained 35 epochs, exceeding the 30 quoted as the ceiling.
6. `:298-300` "the other three row pairs are budget-matched: +AR+FA vs +AR at 50/8, and
   both +G+FA vs +G and +G vs baseline at 30/5" — first two **verified**;
   **+G vs baseline is NOT matched** (mechsplit `baseline_no_forgeas` seed 42 is 60/5
   against `gated_baseline`'s 30/5). This is round-4 M2.

## New sub-finding: the standard-split rows mix two budgets across seeds

Every non-AR standard row is configured 30/5 at seed 42 and **50/5** at seeds 43 and 44.
Table 1's 3-seed means therefore average runs trained under two different ceilings, and
one of them (`baseline_no_forgeas` seed 43) reached its 50-epoch ceiling — so the extra
budget was used, not merely offered. This is not a disclosure gap but a
protocol inconsistency in the standard-split table itself, and §S8 currently says
nothing about it.

Scope note: main-text Table 3's Δ values are computed from MechSplit means only, so this
does not affect them. It affects Table 1.
