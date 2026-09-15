# Audit plan — enzymeforge-manuscript-round2

**Target.** The EnzymeForge manuscript (`paper/main.tex`, `paper/sections/*.tex`,
`paper/supplementary.tex`) against this repository, branch
`paper/correct-metric-conventions`, HEAD `27a0a06`.

**Why a round 2.** A lead-owned audit on 2026-08-07
(`outputs/enzymeforge-manuscript-audit.md`) checked 14 of 22 planned claims and
closed the five blocking defects from 2026-07-29. It left **8 claims explicitly
`unverified`** and 3 findings open (M1, M2, m1). HEAD has not moved since, so
re-checking the 14 already-verified claims would produce no new information.
This run closes the unverified set instead, and confirms the open findings are
still open.

**Repo is the primary source.** Self-audit: the "public codebase" is our own
working tree. The one genuinely external check is whether the repository URL
printed in the paper resolves publicly.

## Claims to check (the round-1 `unverified` set)

1. **Dataset counts (MechSplit).** 34,644 enzymes / 6,309 test / 293 test ECs /
   256 unseen / 37 recurring / 5.9%. These are in the abstract — highest
   reviewer-exposure of anything left.
2. **Standard split counts.** 75,028 proteins / 99.6% AlphaFold coverage / 337
   training proteins excluded.
3. **MechSplit M-CSA partition.** 1,002 entries, 802 train / 200 test.
4. **ForgeAS leakage ablation.** 0.471±0.020 vs 0.461±0.015, +1.0±3.2 pp,
   3,392 proteins / 9.2%.
5. **Cofactor descriptor.** 21-d = 1 normalised distance + 20 one-hot.
   `data_loader.py` reads `cofactor_dim` from the data, so this needs the
   artifact, not just the code.
6. **AR head.** 64-d parent embedding, EC-tree child masking, dual-flow.
7. **ForgeAS dual cross-attention**, and the 5,106-class count.
8. **Repository URL.** `https://github.com/HySonLab/EnzymeML` — public? contains
   this work?

## Also re-checked

- M1 (sweep breadth 17 vs 19), M2 (`patience 8` unsupported), m1 (four heads
  "trained jointly") — still open, or silently fixed?
- R1: is the branch still unpushed? This was round 1's top-priority action.
- Re-run `verify_paper_tables.py` and `pytest` to confirm the guards still pass.

## Method

Lead-owned, no subagents (this session's harness forbids `Agent` unless the user
asks). Every check is a command run directly in this session; the absence of
delegation is recorded, not implied.

Status vocabulary: `verified` (command output quoted) / `unverified` /
`inferred` / `blocked`. Claims not reached are listed as `unverified`, not
dropped.

## Artifacts
- Plan: `outputs/.plans/enzymeforge-manuscript-round2.md` (this file)
- Audit: `outputs/enzymeforge-manuscript-round2-audit.md`
