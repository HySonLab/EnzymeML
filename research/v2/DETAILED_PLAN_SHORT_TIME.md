# EnzymeForge — Compressed Plan (2 Weeks – 1 Month)

**Date:** 2026-03-19
**Principle:** Ship a focused paper with 3 clean contributions. Cut everything that isn't in the main results table or a required ablation.

---

## What Gets Cut vs. What Stays

| Original Plan | Decision | Reason |
|---------------|----------|--------|
| Multi-threshold MechSplit (30/40/50/60%) | **CUT → single 50% threshold** | One threshold is enough for the main story; others go to supplementary IF time allows |
| RetroRules templates | **CUT** | Rhea-DRFP alone expands coverage sufficiently |
| Dual-filter analysis (mechanism × sequence 2×2) | **DEFER to supplementary** | Interesting but not essential for acceptance |
| Frequency-stratified analysis | **DEFER to supplementary** | Same — add if time permits |
| Cross-attention fusion | **CUT → use BridgeNet concat only** | Simpler, proven, avoids debugging a new module under time pressure |
| BRENDA functional role weighting | **CUT** | Uniform cofactor weighting is fine; BRENDA adds pipeline complexity |
| Hierarchical 4-level output head | **CUT → flat EC classifier** | Adds significant complexity; flat head with ASL is sufficient |
| 7 baselines | **CUT → 3 baselines** | HIT-EC + CLEAN + ESM-GearNet; use published numbers for others in discussion |
| 5 seeds | **CUT → 3 seeds** | 3 seeds with paired bootstrap is still defensible |
| 7 ablation variants | **CUT → 3 ablations** | Full, −cofactor, −structure, seq-only |
| PARSE zero-shot baseline | **CUT** | Nice-to-have |
| Per-label focal parameters (GOBoost) | **CUT → standard ASL only** | One loss improvement is enough |
| CYP450 detailed case study | **SIMPLIFY → 1 figure** | 2–3 CYP enzymes, show cofactor features light up active site |

---

## What the Paper Needs (Minimum Viable)

| Item | Status | Why Essential |
|------|--------|---------------|
| MechSplit+ at 50% threshold | Must have | Contribution 1 — the benchmark IS the paper |
| Cofactor features from AlphaFill ([L, ~21]) | Must have | Contribution 2 — the method |
| EnzymeForge on standard splits | Must have | Shows competitive performance |
| EnzymeForge on MechSplit+ | Must have | Shows reduced degradation |
| 3 baselines on MechSplit+ | Must have | Proves all SOTA degrade |
| 3 ablations (±cofactor, ±structure) | Must have | Isolates cofactor contribution |
| Per-EC-class breakdown (EC 1–7) | Must have | Shows cofactor helps EC 1 most |
| 1 case study figure | Should have | Biological interpretability |
| ASL loss | Should have | Easy win for long-tail classes |

---

## Phase 1: Data & Benchmark

### 1A — Data Collection (all parallel)

| Task | Output | Priority |
|------|--------|----------|
| Download & parse M-CSA (734 mechanisms) | `data/mcsa_mechanisms.json` | **Critical** |
| Download Rhea; compute DRFP fingerprints | `data/rhea_drfp.pkl` | **Critical** |
| Map M-CSA → CLEAN dataset via UniProt | `data/mcsa_to_clean_mapping.csv` | **Critical** |
| Download AlphaFill CIFs for CLEAN proteins | `data/alphafill_cifs/` | **Critical** |

### 1B — MechSplit+ Construction

| Task | Output |
|------|--------|
| Compute pairwise M-CSA mechanism similarity (FEBS J 2025 bond-change vectors) | `mcsa_pairwise_similarity.npy` |
| Compute Rhea-DRFP cosine similarity for non-M-CSA enzymes | `rhea_pairwise_similarity.npy` |
| Merge similarities; cluster at **50% threshold only** | `mechsplit_clusters.json` |
| Create train/test split (no test cluster overlaps training) | `mechsplit_split.json` |
| Validate: class distribution, coverage | Validation stats |

**Depends on:** 1A.

### 1C — Cofactor Feature Extraction

| Task | Output |
|------|--------|
| Parse AlphaFill CIF → per-residue distance to nearest cofactor heavy atom | Distance tensors |
| Extract cofactor type one-hot (~20 classes) | One-hot tensors |
| Concatenate → [L, ~21] tensor per protein | `data/cofactor_features/{id}.pt` |
| Missing entries → zero vector | Default features |

**Depends on:** 1A (AlphaFill download). Parallel with 1B.

---

## Phase 2: Model & Training

### 2A — Architecture (minimal changes)

| Task | Output |
|------|--------|
| Add `cofactor_proj: Linear(21, 256)` | Modified `as_predictor.py` |
| Modify BridgeNet: `concat(seq, struct, cofactor)` → `Linear(768, 256)` | Modified BridgeNet |
| Flat EC classification output head | Modified classifier |
| Implement ASL loss | `train/losses.py` |
| Modify data loader for cofactor features | Updated `data_loader.py` |

**Can start immediately — parallel with Phase 1.**

### 2B — Training (15 runs total)

| # | Model | Split | Seeds | Purpose |
|---|-------|-------|-------|---------|
| 1–3 | EnzymeForge (full) | Standard (New-392) | 3 | Competitive performance |
| 4–6 | EnzymeForge (full) | MechSplit+ 50% | 3 | **Main result** |
| 7–9 | −cofactor (seq + struct) | MechSplit+ 50% | 3 | Ablation: cofactor contribution |
| 10–12 | −structure (seq + cofactor) | MechSplit+ 50% | 3 | Ablation: structure contribution |
| 13–15 | seq-only | MechSplit+ 50% | 3 | Ablation: floor |

Plus 1 quick hyperparameter sweep before committing to 3-seed runs.

**Depends on:** 2A + 1C + 1B.

---

## Phase 3: Baselines (6 runs total)

| # | Baseline | Split | Priority |
|---|----------|-------|----------|
| 1 | HIT-EC | Standard | **Must have** |
| 2 | HIT-EC | MechSplit+ 50% | **Must have** |
| 3 | CLEAN | Standard | **Must have** |
| 4 | CLEAN | MechSplit+ 50% | **Must have** |
| 5 | ESM-GearNet | Standard | **Must have** |
| 6 | ESM-GearNet | MechSplit+ 50% | **Must have** |

**Depends on:** 1B. Parallel with Phase 2.

**If a baseline fails:** Drop it. Use published standard numbers. 2 baselines is still acceptable.

---

## Phase 4: Analysis

### Required (3 tables + 4 figures)

| Output | Content |
|--------|---------|
| **Table 1** | 3 baselines + EnzymeForge: Standard F1 vs. MechSplit+ F1 + Drop |
| **Table 2** | 4 ablation variants on MechSplit+ with 95% CIs |
| **Table 3** | Per-EC-class (1–7) F1: EnzymeForge vs. best baseline |
| **Fig 1** | Architecture diagram |
| **Fig 2** | MechSplit+ degradation bar chart |
| **Fig 3** | EC subclass heatmap |
| **Fig 4** | CYP450 cofactor visualization (2–3 enzymes) |

### If Time Allows (add in this order)

| Priority | Extra Experiment | Impact |
|----------|-----------------|--------|
| 1st | Multi-threshold tables (add 40% and 60%) | Strengthens MechSplit+ as parametric benchmark |
| 2nd | More baselines (ProtDETR, GraphEC) | More rows in Table 1 |
| 3rd | Dual-filter 2×2 analysis | Disentangles mechanism vs. homology |
| 4th | Frequency-stratified analysis | Shows cofactor helps rare classes |
| 5th | 5 seeds instead of 3 | Tighter CIs |
| 6th | Label diffusion post-processing | Potential free F1 boost |
| 7th | Cross-attention ablation | Tests fusion strategy |

---

## Phase 5: Paper

| Section | Content | Length |
|---------|---------|--------|
| Abstract | Two blind spots + three contributions + headline number | 150 words |
| Introduction | EC prediction → benchmark leakage → cofactor blindness → contributions | 1.5 pages |
| Results | MechSplit+ (Table 1) → ablations (Table 2) → EC subclass (Table 3) → CYP450 (Fig 4) | 4 pages |
| Discussion | Limitations + future directions | 1 page |
| Methods | MechSplit+ protocol → AlphaFill features → model → training → statistics | 3 pages |

---

## Dependency Graph

```
1A: Data Collection (all parallel) ──────────────────────────┐
                                                             │
2A: Architecture Mods (start immediately) ───┐               │
                                             │               │
                    1C: Cofactor Features ←──┼── 1A done     │
                              │              │               │
                    1B: MechSplit+ ←─────────┼── 1A done     │
                              │              │               │
                              ▼              ▼               │
                    2B: Training (15 runs) ←─┘               │
                              │                              │
          3: Baselines (6 runs, parallel) ←── 1B done        │
                              │                              │
                              ▼                              │
                    4: Analysis + Figures                     │
                              │                              │
                              ▼                              │
                    5: Paper Writing                          │
```

**Critical path:** 1A → 1B → 2B → 4 → 5

**Parallel work while critical path runs:**
- 2A alongside 1A/1B
- 1C alongside 1B
- Phase 3 alongside Phase 2
- Fig 1 anytime
- Intro/Methods draft during training

---

## Decision Rules During Execution

| Situation | Action |
|-----------|--------|
| MechSplit+ mapping yields < 200 CLEAN enzymes | Use Rhea-DRFP only (skip M-CSA bond-change vectors) |
| AlphaFill download is slow | Subset to MechSplit+ proteins only |
| HIT-EC code won't run | Drop it; CLEAN + ESM-GearNet (2 baselines) |
| Standard F1 < 0.78 | Debug data loader / cofactor feature alignment |
| MechSplit+ F1 same as baselines | Check EC 1 specifically; subclass story may still work |
| Training faster than expected | Add extras from "If Time Allows" list in priority order |

---

## Absolute Minimum (Worst Case Fallback)

| Component | Minimum |
|-----------|---------|
| Benchmark | MechSplit+ at 50%, M-CSA-only (no Rhea expansion) |
| Method | Cofactor features via BridgeNet concat, flat classifier, standard focal loss |
| Baselines | CLEAN only |
| Ablations | Full vs. −cofactor (1 ablation) |
| Seeds | 1 seed |
| Venue | Bioinformatics (Q1) instead of Nature Communications |

Still publishable: MechSplit+ is a contribution even standalone, and showing CLEAN degrades 20%+ while cofactor-aware variant degrades less is a clean, novel finding.

---

*Last updated: 2026-03-19*
