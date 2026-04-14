# EnzymeForge — Implementation Plan (Task-Based)

**Author:** Han Le Hoang Ngoc
**Date:** 2026-03-19
**Execution:** Claude Code assisted

---

## Executive Summary

Three contributions targeting Nature Communications: (1) MechSplit+, a multi-database mechanism-aware benchmark; (2) cofactor-aware structural encoding using AlphaFill; (3) empirical evidence that cofactor features specifically help on mechanism-novel enzymes.

---

## Research Gap → Contribution Mapping

| # | Research Gap | Our Contribution | Why Novel |
|---|-------------|-----------------|-----------|
| 1 | All EC benchmarks split by sequence/structure, not mechanism | **MechSplit+**: multi-database (M-CSA + Rhea-DRFP + RetroRules), multi-threshold (30/40/50/60%), dual-filter (mechanism × sequence) | No existing benchmark uses mechanism-aware splitting on New-392/New-815/Price |
| 2 | No EC predictor uses cofactor identity/proximity as input | **Cofactor-aware encoding**: AlphaFill per-residue [L, 21] features + BRENDA weighting + cross-attention fusion | DISCODE predicts cofactor preference, but no method uses cofactor as EC input |
| 3 | No analysis connects cofactor features to mechanism-based generalization | **Empirical analysis**: ablations, dual-filter grid, per-EC breakdown, frequency stratification, CYP450 case study | First to show cofactor features specifically rescue mechanism-novel performance |

---

## Phase 1: Data Collection & MechSplit+ Construction

### 1A — Raw Data Acquisition

| Task | Input | Output | Notes |
|------|-------|--------|-------|
| Download & parse M-CSA mechanism annotations | M-CSA database (EBI) | `data/mcsa_mechanisms.json` (734 mechanisms) | Parse step-by-step bond-change vectors |
| Download Rhea reactions; compute DRFP fingerprints | Rhea DB + `drfp` library | `data/rhea_drfp.pkl` (~15K reactions) | `pip install drfp` |
| Download RetroRules 2026 templates (diameter 2–4) | retrorules.org | `data/retrorules_templates.pkl` (5,796 EC numbers) | Focus on diameter 2–4 for core mechanism |
| Map M-CSA UniProt IDs → CLEAN dataset | UniProt cross-refs + CLEAN sequences | `data/mcsa_to_clean_mapping.csv` | Expect ~500–600 matches |
| Query BRENDA SPARQL for (EC, cofactor, functional_role) | BRENDA endpoint | `data/brenda_cofactor_roles.csv` | Catalytic/structural/regulatory roles |
| Download AlphaFill CIF files for CLEAN proteins | alphafill.eu API | `data/alphafill_cifs/` | ~95% UniProt coverage; batch download |

**Dependency:** None — all tasks are independent, can run in parallel.

### 1B — Mechanism Similarity Computation

| Task | Input | Output | Notes |
|------|-------|--------|-------|
| Compute pairwise M-CSA mechanism similarity | `mcsa_mechanisms.json` | `data/mcsa_pairwise_similarity.npy` | Use FEBS J 2025 bond-change vector framework |
| Compute pairwise Rhea-DRFP cosine similarity | `rhea_drfp.pkl` | `data/rhea_pairwise_similarity.npy` | For enzymes not in M-CSA |
| Compute RetroRules template overlap | `retrorules_templates.pkl` | `data/retrorules_overlap.npy` | At diameter 2–4 |
| Merge similarity matrices (M-CSA primary, Rhea/RetroRules secondary) | All 3 similarity matrices | `data/combined_mechanism_similarity.npy` | M-CSA takes precedence; Rhea fills gaps |

**Dependency:** Requires 1A complete.

### 1C — MechSplit+ Split Construction

| Task | Input | Output | Notes |
|------|-------|--------|-------|
| Cluster at 30%, 40%, 50%, 60% similarity thresholds | `combined_mechanism_similarity.npy` | `data/mechsplit_clusters_{30,40,50,60}.json` | Use agglomerative clustering |
| Create train/test splits (no test cluster overlaps training) | Clusters + CLEAN sequences | `data/mechsplit_splits_{30,40,50,60}.json` | Ensure balanced class distribution |
| Implement dual-filter: mechanism × sequence identity | MechSplit splits + BLAST all-vs-all | `data/mechsplit_dualfilter.json` | 2×2: (high/low mechanism sim) × (high/low seq ID) |
| Validate splits: coverage, class distribution, comparison with standard CLEAN | All splits | Validation report | Check no EC class is completely absent from test |
| Package as `benchmark/mechsplit_construction.py` | All above | Reusable benchmark code | Include CLI for reproducing splits |

**Dependency:** Requires 1B complete.

### 1D — Cofactor Feature Extraction

| Task | Input | Output | Notes |
|------|-------|--------|-------|
| Parse AlphaFill CIF → per-residue distance to nearest cofactor heavy atom | `alphafill_cifs/` | Distance tensors | Use Biopython or gemmi for CIF parsing |
| Extract cofactor type one-hot (~20 classes) | CIF ligand annotations | One-hot tensors | NAD+, FAD, heme, PLP, Zn²⁺, Ca²⁺, Mg²⁺, etc. |
| Concatenate → [L, ~21] per-protein tensor | Distance + one-hot | `data/cofactor_features/{uniprot_id}.pt` | One file per protein |
| Apply BRENDA functional role weighting | `brenda_cofactor_roles.csv` + features | Weighted feature tensors | catalytic=1.0, regulatory=0.5, structural=0.3 |
| Handle missing AlphaFill entries | Missing CIFs | Zero-vector default | ~5% of proteins |
| Package as `utils/features_extractors.py` | All above | Reusable extraction pipeline | Include CLI |

**Dependency:** Requires 1A (AlphaFill download + BRENDA query) complete. Independent of 1B/1C.

---

## Phase 2: Model Development & Training

### 2A — Architecture Modifications

| Task | Input | Output | Notes |
|------|-------|--------|-------|
| Add `cofactor_proj: Linear(21, 256)` | `models/as_predictor.py` | Modified model | ~5K new parameters |
| Modify BridgeNet for 3-way fusion | BridgeNet code | `concat(seq, struct, cofactor)` → `Linear(768, 256)` | Was `Linear(512, 256)` |
| Implement cofactor-conditioned cross-attention | New module | `models/cofactor_crossattn.py` | Protein tokens attend to cofactor embeddings |
| Change output head to hierarchical 4-level EC | Classifier code | Per-level outputs | HIT-EC-inspired; level k+1 conditioned on level k |
| Implement ASL (Asymmetric Loss) | `train/losses.py` | ASL class | Ridnik et al. ICCV 2021; separate gamma+/gamma- |
| Implement per-label focal parameters | `train/losses.py` | Per-label gamma lookup | GOBoost-inspired; inversely proportional to class frequency |
| Modify `train/data_loader.py` to load cofactor features | Data loader | Updated collate function | Handle variable-length cofactor tensors |

**Dependency:** Requires existing codebase. Independent of Phase 1 (can scaffold in parallel).

### 2B — Training: Standard Splits

| Task | Input | Output | Notes |
|------|-------|--------|-------|
| Train EnzymeForge (full) on New-392 | Model + features + standard split | Trained model (seed 1) | Monitor convergence |
| Hyperparameter search | Seed 1 results | Best config | LR, ASL gamma+/-, cross-attn heads, embed_dim |
| Train with best config on New-392, New-815, Price-149 (seed 1) | Best config | 3 trained models | Verify competitive standard-split performance |
| Run 5-seed experiments on best config | Best config | 5×3 = 15 models | For statistical significance |

**Dependency:** Requires 2A + 1D (cofactor features) complete.

### 2C — Training: MechSplit+ Splits

| Task | Input | Output | Notes |
|------|-------|--------|-------|
| Train EnzymeForge (full) on MechSplit+ (50% threshold), 5 seeds | Model + MechSplit+ splits | 5 models | Primary result |
| Train ablation: −cofactor (seq + struct only), 5 seeds | Modified model | 5 models | Tests cofactor contribution |
| Train ablation: −structure (seq + cofactor only), 5 seeds | Modified model | 5 models | Tests structure contribution |
| Train ablation: −cofactor −structure (seq only), 5 seeds | Modified model | 5 models | Baseline: sequence only |
| Train ablation: −cross-attention (BridgeNet concat), 5 seeds | Modified model | 5 models | Tests fusion strategy |
| Train ablation: −ASL (standard focal), 5 seeds | Modified model | 5 models | Tests loss function |
| Train ablation: −BRENDA weighting (uniform cofactor), 5 seeds | Modified model | 5 models | Tests role weighting |
| Optional: train on 30%, 40%, 60% thresholds | Model + other splits | Additional models | For multi-threshold table |

**Dependency:** Requires 2B (hyperparameters) + 1C (MechSplit+ splits) complete.

---

## Phase 3: Baseline Evaluation

### 3A — Baseline Reproduction

| Task | Input | Output | Priority |
|------|-------|--------|----------|
| Set up HIT-EC; run on standard splits + MechSplit+ (50%) | github.com/datax-lab/HIT-EC | HIT-EC results | **Must have** |
| Set up CLEAN; run on standard splits + MechSplit+ (50%) | github.com/tttianhao/CLEAN | CLEAN results | **Must have** |
| Set up ESM-GearNet; run on standard splits + MechSplit+ (50%) | github.com/DeepGraphLearning/ESM-GearNet | ESM-GearNet results | **Must have** |
| Set up ProtDETR; run on standard + MechSplit+ | github.com/yangzhao1230/ProtDETR | ProtDETR results | High (fallback: published std results) |
| Set up GraphEC; run on standard + MechSplit+ | github.com/biomed-AI/GraphEC | GraphEC results | High (fallback: published std results) |
| Set up MAPred; run on standard + MechSplit+ | Published code | MAPred results | Medium |
| Run PARSE zero-shot on MechSplit+ | PARSE code | PARSE results | Medium (floor baseline) |

**Dependency:** Requires 1C (MechSplit+ splits) complete. Independent of Phase 2.

**Fallback strategy:** If a baseline's code fails, use published standard-split numbers and only run MechSplit+ with the working baselines. Minimum viable: HIT-EC + CLEAN + ESM-GearNet.

---

## Phase 4: Analysis & Visualization

### 4A — Core Tables

| Task | Input | Output |
|------|-------|--------|
| Main results table: all baselines + EnzymeForge on standard vs. MechSplit+ | All trained models + baselines | **Table 1** |
| Ablation table: 7 variants with CIs | Ablation models | **Table 2** |
| Per-EC-class analysis: EC 1–7 breakdown | Full model predictions | **Table 3** |
| Dual-filter 2×2 grid: mechanism × sequence identity | Dual-filter splits + predictions | **Table 4** |
| Frequency-stratified analysis: rare/medium/common bins | Predictions + EC class frequencies | **Table 5** |
| Statistical significance: paired bootstrap (5 seeds, 1000 samples) | All seed results | p-values |

**Dependency:** Requires Phase 2C + Phase 3A complete.

### 4B — Figures

| Task | Input | Output |
|------|-------|--------|
| Architecture diagram (3-panel: seq/struct/cofactor → fusion → classifier) | Architecture spec | **Figure 1** |
| MechSplit+ degradation bar chart (all baselines drop 15–30%; EnzymeForge drops 12%) | Table 1 | **Figure 2** |
| EC subclass heatmap (cofactor-dependent classes show largest improvement) | Table 3 | **Figure 3** |
| Dual-filter 2×2 grid visualization | Table 4 | **Figure 4** |
| CYP450 3D cofactor visualization (PyMOL/ChimeraX) | AlphaFill CIF + predictions | **Figure 5** |
| Frequency-stratified bar chart (rare classes benefit most) | Table 5 | **Figure 6** |

**Dependency:** Requires 4A complete. Figure 1 can be made anytime.

### 4C — Case Study: Cytochrome P450

| Task | Input | Output |
|------|-------|--------|
| Select 5–10 CYP450 enzymes spanning different subfamilies | M-CSA + CLEAN | CYP subset |
| Extract heme-proximal per-residue cofactor features | AlphaFill CIFs | Feature visualization |
| Compare EnzymeForge vs. baselines on CYP subset | Predictions | CYP-specific results |
| Generate 3D visualization: cofactor features highlighting active site | PyMOL/ChimeraX | Case study figure |
| Write case study narrative | All above | Results subsection |

**Dependency:** Requires 4A predictions available.

---

## Phase 5: Paper Writing & Submission

### 5A — Manuscript Sections

| Section | Content | Length |
|---------|---------|--------|
| Abstract | EC prediction + two blind spots + three contributions + key result | 150 words |
| Introduction | EC importance → current methods → benchmark leakage → cofactor blindness → contributions | 1.5 pages |
| Results | MechSplit+ construction → baseline degradation → EnzymeForge → ablations → EC subclass → dual-filter → CYP450 | 4 pages |
| Discussion | Limitations (M-CSA size mitigated by Rhea, cofactor coverage) → future (reaction-aware, enzyme design) | 1 page |
| Methods | MechSplit+ protocol → AlphaFill extraction → architecture → training → statistical testing | 3 pages |
| Supplementary | Full baseline details, clustering details, all-threshold tables, per-EC results | ~10 pages |

### 5B — Code & Data Release

| Task | Output |
|------|--------|
| Clean code: docstrings, type hints, consistent naming | Production-quality codebase |
| Write README with installation, usage, reproduction instructions | README.md |
| Package MechSplit+ splits as downloadable benchmark | Zenodo DOI |
| Create `requirements.txt` / `environment.yml` | Dependency spec |

### 5C — Submission

| Task | Output |
|------|--------|
| Format for Nature Communications template | Formatted manuscript |
| Prepare cover letter | Cover letter |
| Submit | Done |

---

## Task Dependency Graph

```
Phase 1 (Data & Benchmark)
├── 1A: Data Collection (all parallel)
│   ├── M-CSA download/parse
│   ├── Rhea + DRFP
│   ├── RetroRules
│   ├── CLEAN mapping
│   ├── BRENDA query
│   └── AlphaFill download
├── 1B: Mechanism Similarity ← depends on 1A
├── 1C: MechSplit+ Splits ← depends on 1B
└── 1D: Cofactor Features ← depends on 1A (AlphaFill + BRENDA only)

Phase 2 (Model)
├── 2A: Architecture Mods (can start immediately, parallel with Phase 1)
├── 2B: Training Standard ← depends on 2A + 1D
└── 2C: Training MechSplit+ ← depends on 2B + 1C

Phase 3 (Baselines)
└── 3A: Baseline Reproduction ← depends on 1C (can start once splits ready)

Phase 4 (Analysis)
├── 4A: Tables ← depends on 2C + 3A
├── 4B: Figures ← depends on 4A (Fig 1 anytime)
└── 4C: CYP450 Case Study ← depends on 4A

Phase 5 (Paper)
├── 5A: Writing ← depends on 4A/4B/4C
├── 5B: Code Release ← depends on all code being finalized
└── 5C: Submission ← depends on everything
```

**Parallelization opportunities with Claude Code:**
- 1A tasks are all independent → run simultaneously
- 2A (architecture mods) can proceed while 1B/1C/1D run
- 3A (baseline setup) can proceed while 2B/2C train
- 4B (Figure 1: architecture diagram) can be made anytime
- 5A (Introduction, Methods) can start during Phase 4

---

## Success Criteria

| Criterion | Target | Minimum Acceptable |
|-----------|--------|-------------------|
| Standard split F1 | 0.84 | 0.81 (competitive) |
| MechSplit+ F1 (50%) | 0.72 | 0.65 (clearly best) |
| Baseline MechSplit+ drop | 15–30% | >10% for all baselines |
| EnzymeForge drop | 12% | <18% (clearly less than baselines) |
| EC 1 improvement | +15% over best baseline | +8% |
| Baselines compared | 7 | 3 (HIT-EC, CLEAN, ESM-GearNet) |
| Statistical significance | p < 0.05 | p < 0.10 |

---

## Fallback Strategies

| If... | Then... |
|-------|---------|
| M-CSA → CLEAN mapping yields < 300 enzymes | Lean on Rhea-DRFP expansion; report M-CSA subset as core + Rhea as extended |
| AlphaFill missing for > 10% of proteins | Default "no cofactor" vector; report coverage and analyze impact |
| Standard split F1 < 0.80 | Focus narrative entirely on MechSplit+; modest standard gains are fine if MechSplit+ story is strong |
| A baseline's code fails to reproduce | Use published standard results; run MechSplit+ with working baselines only |
| Cofactor features don't help on MechSplit+ | Pivot to MechSplit+ benchmark-only paper (still publishable at Bioinformatics Q1) |
| Cross-attention doesn't beat concat | Report as negative ablation result; BridgeNet concat remains default |
| Nature Comms rejects | Revise for Bioinformatics, Nature Machine Intelligence, or Nucleic Acids Research |

---

*Plan last updated: 2026-03-19*
