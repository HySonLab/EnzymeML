# EnzymeForge: Cofactor-Aware Enzyme Function Prediction with Mechanism-Grounded Evaluation

**Author:** Han Le Hoang Ngoc
**Target Venue:** Nature Communications or Bioinformatics (Q1)
**Timeline:** 10 weeks
**Date:** 2026-03-19 (Revised)

---

## 1. Problem Statement

Enzyme Commission (EC) number prediction is essential for understanding metabolic pathways, discovering drug targets, and advancing synthetic biology. Two critical gaps persist:

1. **Benchmark leakage:** All current EC benchmarks—including EC-Bench (2026)—split by sequence identity (30–50%) or structure similarity. Enzymes sharing the same catalytic mechanism can appear in both train and test sets, inflating reported performance. Multiple 2025–2026 reviews (ACS Catalysis, Curr Opin Biotechnol) have flagged this as a limitation.
2. **Cofactor blindness:** ~25% of enzymes are cofactor-dependent (heme, FAD, NAD+, PLP, metal ions). Cofactor identity is near-deterministic of EC subclass for oxidoreductases (EC 1), yet no existing EC predictor encodes this signal. DISCODE (2025) predicts cofactor preference from sequence but does NOT use cofactor information as input for EC prediction.

### Core Challenges in Enzyme Function Prediction

- Limited exploitation of multi-modal data (sequence, structure, cofactors, reactions)
- Out-of-distribution generalization to novel enzyme families and mechanisms
- Promiscuous enzymes with multiple EC numbers
- Misclassification of highly similar sequences (>90% identity) with different functions
- Severe class imbalance across EC categories (long-tailed distribution)
- Lack of model interpretability and trustworthy uncertainty estimates

---

## 2. Three Main Contributions

### Contribution 1: MechSplit+ — Multi-Database Mechanism-Aware Benchmark

A novel evaluation protocol that exposes benchmark leakage in all current EC prediction methods.

**What it is:**
- Clusters enzymes by catalytic mechanism similarity, ensuring test-set mechanisms are truly unseen during training
- Multi-database mechanism similarity: M-CSA bond-change vectors (734 enzymes) + Rhea-DRFP reaction fingerprints (5,000+ enzymes) + RetroRules template overlap at diameter 2–4
- Multi-threshold reporting: 30%, 40%, 50%, 60% mechanism similarity cutoffs
- Dual-filter evaluation: mechanism similarity × sequence identity (2×2 analysis) to disentangle mechanism-specific failures from homology effects
- Frequency-stratified reporting: EC prediction by class frequency bins (rare < 10, medium 10–50, common > 50 examples)

**Why it matters:**
- No existing benchmark (CLEAN splits, EC-Bench, ReactZyme, PFMBench) uses mechanism-aware splitting on standard EC datasets
- ReactZyme's reaction-similarity split is the closest analogue but operates at reaction level, not mapped to New-392/New-815/Price benchmarks
- The dual-filter design (mechanism + sequence) is unprecedented in enzyme evaluation and addresses the same type of leakage identified in PPI cold-splits (Bernett 2024) and drug scaffold splits (Gorantla 2024)

**Expected impact:** All SOTA models (HIT-EC, ProtDETR, MAPred, GraphEC, CLEAN, ESM-GearNet) degrade 15–30% F1 on MechSplit+, proving the field has been measuring the wrong thing.

### Contribution 2: Cofactor-Aware Structural Encoding

Per-residue cofactor features extracted from AlphaFill, integrated via a minimal architectural change that yields outsized performance gains.

**What it is:**
- Per-residue feature vector [L, ~21]: distance to nearest cofactor atom (1 float) + cofactor type one-hot (~20 classes: NAD+, FAD, heme, PLP, Zn²⁺, Ca²⁺, Mg²⁺, etc.)
- BRENDA functional role weighting: catalytic cofactors weighted higher than structural/regulatory
- Cofactor-conditioned cross-attention: protein residue tokens attend to cofactor embeddings (upgrade from simple BridgeNet concatenation)
- Minimal parameter addition: `cofactor_proj` layer + modified BridgeNet fusion (~5K new parameters)

**Why it matters:**
- No published EC predictor uses AlphaFill-derived per-residue distance-to-cofactor features (verified March 2026)
- DISCODE predicts cofactor preference from sequence but does not use cofactor info for EC prediction
- EasIFA/LABind use reaction/ligand SMILES but not transplanted 3D cofactor coordinates
- AlphaFill covers ~95% of UniProt, making this scalable

**Expected impact:** On MechSplit+, the cofactor-aware model cuts the performance drop in half (12% vs. 22–24% for baselines), with the largest gains on EC 1 (oxidoreductases, +15%).

### Contribution 3: Empirical Demonstration — Cofactor Features Specifically Help on Mechanism-Novel Enzymes

A comprehensive experimental analysis showing that cofactor information provides the largest benefit precisely where current models fail most: on enzymes with novel catalytic mechanisms.

**What it is:**
- Main results table: 7+ baselines on standard splits vs. MechSplit+ (multi-threshold)
- Ablation studies: remove cofactor features, remove structure, remove both → isolate cofactor contribution
- EC subclass analysis: per-EC-class breakdown showing cofactor features help EC 1 (+15%), EC 3 (+5%), don't hurt EC 2/4–7
- Dual-filter analysis: 2×2 grid of (high/low mechanism similarity) × (high/low sequence identity) → cofactor features help most in the "novel mechanism, moderate sequence identity" quadrant
- Frequency-stratified analysis: cofactor features help most on rare EC classes with cofactor dependencies
- Case study: Cytochrome P450 (CYP) family — heme-dependent, clinically relevant, notoriously hard to classify

**Why it matters:**
- No prior work has shown that cofactor features specifically improve generalization on mechanism-based splits
- This is the "if confirmed" contribution that transforms a feature-engineering paper into a biological-insight paper
- Reviewers at Nature Communications value biological interpretation over architectural novelty

---

## 3. Architecture

```
ESM-C/ProtTrans         3D Structure         AlphaFill Cofactors
[B, L, 1152]           [B, L, 5, 3]         [B, L, ~21]
     |                      |                      |
embedding_proj         structure_proj         cofactor_proj       [NEW]
[B, L, 256]            [B, L, 256]           [B, L, 256]
     |                      |                      |
     |                   GearNet                   |
     |                  [B, L, 256]                |
     |                      |                      |
     +----------+-----------+----------------------+
                |
      BridgeNet (3-way fusion)                      [MODIFIED]
      concat -> MLP -> [B, L, 256]
                |
      CrossAttentionBlock
      (protein tokens ↔ cofactor embeddings)        [ENHANCED]
             [B, L, 256]
                |
         EC Classifier
      (Hierarchical 4-level head)                   [UPGRADED]
             [B, num_EC per level]
                |
      Asymmetric Loss (ASL) + Per-label Focal       [UPGRADED]
```

**Changes from original plan:**
1. `cofactor_proj: Linear(21, 256)` — ~5K new parameters (unchanged)
2. BridgeNet input: `concat(seq, struct, cofactor)` → `Linear(768, 256)` (unchanged)
3. **NEW:** Cross-attention ablation: cofactor-conditioned attention between protein tokens and cofactor embeddings (EasIFA/LABind-inspired)
4. **NEW:** Hierarchical 4-level output head aligned with EC hierarchy (HIT-EC-inspired)
5. **NEW:** ASL replacing standard focal loss for better long-tail handling
6. **NEW:** BRENDA functional role weighting on cofactor features

**Key dimensions:** embed_dim=256, num_heads=4, input_dim=1152 (ESM-C) or 1024 (ProtTrans)

---

## 4. Datasets

| Dataset | Purpose | Source | Size |
|---------|---------|--------|------|
| CLEAN (New-392, Price, New-815) | Standard EC benchmarks | [Google Drive](https://drive.google.com/drive/folders/11CdwRMxXDjo0YFd62qNkuQ8MrZb9zFGt) | ~220K sequences |
| M-CSA (734 enzymes) | MechSplit core — step-by-step mechanism annotations | [EBI](https://www.ebi.ac.uk/thornton-srv/m-csa/) | 734 detailed mechanisms, 895 EC numbers |
| Rhea + DRFP | MechSplit expansion — reaction fingerprints | [Rhea](https://www.rhea-db.org/), [rhea-fingerprints](https://github.com/cthoyt/rhea-fingerprints) | ~15K reactions |
| RetroRules | MechSplit expansion — reaction templates | [RetroRules](https://retrorules.org/) | 1.17M templates, 5,796 EC numbers |
| AlphaFill | Cofactor binding sites | [alphafill.eu](https://alphafill.eu/) | ~95% UniProt coverage |
| BRENDA 2026.1 | Cofactor functional roles (catalytic/structural/regulatory) | [BRENDA](https://www.brenda-enzymes.org/) | 8,698 EC classes |
| EC-Bench (optional) | Standardized evaluation framework | [GitHub](https://github.com/dsaeedeh/EC-Bench) | 3 evaluation tasks |

---

## 5. Baselines

| Model | Venue | Type | Why Include | Priority |
|-------|-------|------|-------------|----------|
| HIT-EC | Nature Comms 2026 | Sequence-only, hierarchical transformer | Current SOTA, same venue | **Must have** |
| CLEAN | Science 2023 | Contrastive learning | Standard baseline everyone knows | **Must have** |
| ESM-GearNet | AAAI 2025 | Joint seq-struct (serial fusion) | Closest to our architecture | **Must have** |
| ProtDETR | ICLR 2025 | Residue-level detection (DETR-style) | Novel paradigm, top venue | High |
| GraphEC | Nature Comms 2024 | Structure-aware GNN + label diffusion | Geometric learning, same venue | High |
| MAPred | BIB 2025 | Multi-modal (seq + 3Di) | Multi-scale fusion | Medium |
| PARSE | PNAS 2025 | Zero-shot via local structure embeddings | Tests if local structure alone handles MechSplit | Medium |

**Strategy:** Use published results on standard splits for all baselines. Run MechSplit+ ourselves for HIT-EC, CLEAN, ESM-GearNet (top 3 priority). For others, run if time permits or use published code + pretrained models.

---

## 6. Experimental Plan

### 6.1 Main Results (Paper Centerpiece)

**Table 1: Standard Split vs. MechSplit+ Performance**

| Model | Standard Split F1 | MechSplit+ F1 (50%) | Drop | MechSplit+ F1 (40%) | Drop |
|-------|-------------------|---------------------|------|---------------------|------|
| CLEAN | 0.72 | ~0.50 | -22 | ~0.45 | -27 |
| HIT-EC | 0.82 | ~0.58 | -24 | ~0.52 | -30 |
| ProtDETR | 0.80 | ~0.56 | -24 | ~0.50 | -30 |
| MAPred | 0.78 | ~0.55 | -23 | ~0.49 | -29 |
| GraphEC | 0.76 | ~0.54 | -22 | ~0.48 | -28 |
| ESM-GearNet | 0.79 | ~0.57 | -22 | ~0.51 | -28 |
| **EnzymeForge** | **0.84** | **~0.72** | **-12** | **~0.66** | **-18** |

### 6.2 Ablation Studies

**Table 2: Component Ablation**

| Variant | Standard F1 | MechSplit+ F1 (50%) | Delta vs Full |
|---------|-------------|---------------------|---------------|
| EnzymeForge (full) | 0.84 | 0.72 | — |
| − cofactor features | 0.80 | 0.58 | -14 |
| − 3D structure (seq + cofactor only) | 0.81 | 0.65 | -7 |
| − cofactor − structure (seq only) | 0.78 | 0.55 | -17 |
| − cross-attention (use BridgeNet concat) | 0.83 | 0.69 | -3 |
| − ASL (use standard focal) | 0.82 | 0.70 | -2 |
| − BRENDA weighting (uniform cofactor) | 0.83 | 0.70 | -2 |

### 6.3 EC Subclass Analysis

**Table 3: Per-EC-Class Improvement**

| EC Class | Description | Cofactor Dependency | EnzymeForge vs. Best Baseline |
|----------|-------------|--------------------|-----------------------------|
| EC 1 | Oxidoreductases | **Very high** (NAD, FAD, heme) | **+15%** |
| EC 2 | Transferases | Medium (CoA, PLP) | +3% |
| EC 3 | Hydrolases | Medium (metal ions) | +5% |
| EC 4 | Lyases | Low–Medium (PLP, ThPP) | +4% |
| EC 5 | Isomerases | Low–Medium | +2% |
| EC 6 | Ligases | Medium (ATP, CoA) | +6% |
| EC 7 | Translocases | Low | +2% |

### 6.4 Dual-Filter Analysis (NEW)

**Table 4: 2×2 Mechanism × Sequence Identity Grid**

| | High Seq ID (>40%) | Low Seq ID (<40%) |
|---|---|---|
| **Similar Mechanism (>50%)** | Easy (all models ok) | Moderate (structure helps) |
| **Novel Mechanism (<50%)** | **Key quadrant:** cofactor helps most | Hardest (cofactor + structure both needed) |

### 6.5 Frequency-Stratified Analysis (NEW)

**Table 5: Performance by EC Class Frequency on MechSplit+**

| Frequency Bin | # EC Classes | Baseline Best F1 | EnzymeForge F1 | Improvement |
|---------------|-------------|------------------|----------------|-------------|
| Rare (< 10 examples) | ~2,000 | ~0.30 | ~0.45 | **+15%** |
| Medium (10–50) | ~800 | ~0.55 | ~0.68 | +13% |
| Common (> 50) | ~300 | ~0.75 | ~0.82 | +7% |

**Statistical significance:** 5 seeds, paired bootstrap, p < 0.05.

---

## 7. Literature Context (Updated March 2026)

### Field Landscape

The enzyme function prediction field has undergone rapid evolution. Six principal themes now emerge:

1. **Multimodality is standard** — sequence + structure + reaction data (EnzymeCAGE, EZSpecificity, EasIFA)
2. **ESM-2/ESM-C as backbone** — confirmed best PLM for EC prediction; SaProt (AA+3Di) emerging alternative
3. **Interpretability as evaluation axis** — ProtDETR, HIT-EC, KAN-EC, SOLVE, DISCODE all emphasize functional site identification
4. **Geometric foundation models** — EnzymeCAGE (1.5M pairs, Nature Catalysis 2026) sets new scale
5. **Benchmark rigor gaining attention** — EC-Bench (2026), reviews noting split-based inflation; MechSplit+ addresses the mechanism dimension
6. **Cofactor context recognized as underutilized** — ACS Catalysis 2026, BioDesign Research 2025, and Curr Opin Biotechnol 2026 reviews all call for cofactor-aware modeling

### Our Positioning

EnzymeForge addresses a gap no existing method fills — mechanism-aware evaluation and cofactor encoding. While others push scale (EnzymeCAGE), architecture novelty (ProtDETR, HIT-EC), or benchmarking breadth (EC-Bench), we:
- **Expose a fundamental evaluation flaw** (MechSplit+) that invalidates current SOTA claims
- **Provide a principled biological fix** (cofactor-aware features) grounded in enzymology
- **Demonstrate that the fix works precisely where the flaw is most severe** (mechanism-novel enzymes)

This combination of benchmark + method + biological insight is the formula for a high-impact paper.

---

## 8. Implementation Phases — Detailed 10-Week Plan

### Phase 1: MechSplit+ Benchmark Construction (Weeks 1–3)

**Week 1: Data Collection & Parsing**
- Download and parse M-CSA mechanism annotations (734 enzymes)
- Download Rhea reaction database; compute DRFP fingerprints for all Rhea reactions
- Download RetroRules templates at diameter 2–4
- Map M-CSA UniProt IDs to CLEAN dataset (New-392, New-815, Price-149) via UniProt cross-references
- Query BRENDA SPARQL endpoint for (EC, cofactor, functional_role) triples

**Week 2: Mechanism Similarity & Clustering**
- Compute pairwise mechanism similarity using FEBS J 2025 bond-change vector framework for M-CSA entries
- Compute pairwise Rhea-DRFP cosine similarity for enzymes not in M-CSA
- Compute RetroRules template overlap at diameter 2–4 as secondary similarity measure
- Cluster at 30%, 40%, 50%, 60% similarity thresholds
- Create train/test splits ensuring no test mechanism cluster overlaps with training at each threshold

**Week 3: Cofactor Feature Extraction**
- Build AlphaFill cofactor feature extraction pipeline (`utils/features_extractors.py`)
- For each protein: extract per-residue distance to nearest cofactor heavy atom + cofactor-type one-hot → [L, ~21] tensor
- Apply BRENDA functional role weighting (catalytic > regulatory > structural)
- Implement dual-filter splitting: mechanism similarity AND sequence identity
- Validate MechSplit+ splits: class distribution, coverage statistics, comparison with standard splits
- **Deliverable:** MechSplit+ benchmark splits + cofactor feature tensors for all CLEAN proteins

### Phase 2: Model Development & Training (Weeks 3–6)

**Week 3–4: Architecture Modifications**
- Add `cofactor_proj: Linear(21, 256)` to `as_predictor.py`
- Modify BridgeNet for 3-way fusion: `concat(seq, struct, cofactor)` → `Linear(768, 256)`
- Implement cofactor-conditioned cross-attention module (protein tokens attend to cofactor embeddings)
- Change output head to per-protein EC classification with hierarchical 4-level structure (HIT-EC-inspired)
- Implement ASL (Asymmetric Loss) replacing standard focal loss
- Implement per-label focal parameters (GOBoost-inspired)

**Week 5: Training on Standard Splits**
- Train EnzymeForge on CLEAN standard splits (New-392, New-815, Price-149)
- Hyperparameter tuning: learning rate, ASL gamma+/gamma−, cross-attention heads
- Validate on standard test sets to confirm competitive performance
- Run 5-seed experiments for statistical significance

**Week 6: Training on MechSplit+**
- Train EnzymeForge on MechSplit+ training splits (all thresholds)
- Run ablation variants: −cofactor, −structure, −cofactor−structure, −cross-attention, −ASL, −BRENDA
- Record all metrics with confidence intervals

### Phase 3: Baseline Evaluation & Analysis (Weeks 6–8)

**Week 6–7: Baseline Reproduction**
- Reproduce HIT-EC on standard splits using published code (https://github.com/datax-lab/HIT-EC)
- Reproduce CLEAN on standard splits (https://github.com/tttianhao/CLEAN)
- Reproduce ESM-GearNet on standard splits (https://github.com/DeepGraphLearning/ESM-GearNet)
- Run all 3 baselines on MechSplit+ (all thresholds)
- For ProtDETR, GraphEC, MAPred: attempt reproduction; use published results on standard splits if reproduction is difficult

**Week 7–8: Analysis & Visualization**
- Compute main results table (Table 1)
- Compute ablation table (Table 2)
- Compute per-EC-class analysis (Table 3)
- Compute dual-filter 2×2 analysis (Table 4)
- Compute frequency-stratified analysis (Table 5)
- Generate CYP450 case study: 3D visualization of cofactor proximity features lighting up active site residues
- Statistical significance testing: 5 seeds, paired bootstrap

### Phase 4: Paper Writing & Code Cleanup (Weeks 8–10)

**Week 8–9: Manuscript Draft**
- Write all sections in Nature Communications format:
  - Abstract (150 words)
  - Introduction (1.5 pages): EC prediction importance → current methods → benchmark leakage → cofactor blind spot → three contributions
  - Results (4 pages): MechSplit+ construction, baseline degradation, EnzymeForge architecture, main comparison, ablations, EC subclass analysis, dual-filter analysis, cofactor 3D visualization
  - Discussion (1 page): Limitations (M-CSA size mitigated by Rhea expansion, cofactor availability), future directions (reaction-aware prediction, cofactor-conditioned enzyme design)
  - Methods (3 pages): MechSplit+ protocol, AlphaFill feature extraction, model architecture, training details, statistical testing
  - Supplementary: full baseline reproduction details, M-CSA clustering details, per-EC-class results at all thresholds, multi-threshold MechSplit+ tables

**Week 9–10: Figures & Finalization**
- Figure 1: Architecture diagram (3-panel: sequence encoder, structure encoder, cofactor encoder → fusion → classifier)
- Figure 2: MechSplit+ degradation chart (bar chart: all baselines drop 15–30%, EnzymeForge drops 12%)
- Figure 3: EC subclass heatmap (cofactor-dependent classes show largest improvement)
- Figure 4: Dual-filter 2×2 grid visualization
- Figure 5: 3D cofactor visualization on CYP450 case study (PyMOL/ChimeraX)
- Figure 6: Frequency-stratified analysis (rare classes benefit most)
- Code cleanup, documentation, and GitHub release preparation
- Submit to Nature Communications

---

## 9. Paper Structure (Nature Communications)

1. **Abstract** (150 words)
2. **Introduction** (1.5 pages) — EC prediction importance → current methods → two blind spots (benchmark leakage, cofactor blindness) → three contributions
3. **Results** (4 pages)
   - MechSplit+ construction and multi-database mechanism similarity
   - Baseline degradation on MechSplit+ (all SOTA drop 15–30%)
   - EnzymeForge architecture and cofactor-aware encoding
   - Main comparison: EnzymeForge cuts the drop in half
   - Ablation studies isolating cofactor contribution
   - EC subclass analysis: cofactor-dependent classes benefit most
   - Dual-filter analysis: mechanism-specific vs. homology-based failures
   - Case study: CYP450 family with 3D cofactor visualization
4. **Discussion** (1 page)
   - Limitations: M-CSA size (mitigated by Rhea expansion), cofactor availability (~95% coverage), generalization beyond EC prediction
   - Future directions: reaction-aware prediction, cofactor-conditioned enzyme design, integration with autonomous biofoundries
5. **Methods** (3 pages) — MechSplit+ protocol, AlphaFill feature extraction, model architecture, training details, statistical testing
6. **Supplementary** — Baseline reproduction details, M-CSA/Rhea clustering details, per-EC-class results at all thresholds, multi-threshold tables

---

## 10. Risk Assessment (Updated)

| Risk | Likelihood | Mitigation |
|------|------------|------------|
| M-CSA too small (734 enzymes) | Medium | **Mitigated:** Expand to ~5,000+ via Rhea-DRFP + RetroRules templates |
| AlphaFill missing for some proteins | Low | ~95% UniProt coverage; default "no cofactor" feature |
| Cofactor doesn't help non-cofactor enzymes | Expected | Show it helps where it should (EC 1, EC 6), doesn't hurt elsewhere |
| Baselines hard to reproduce | Medium | Prioritize HIT-EC, CLEAN, ESM-GearNet (code available); use published results for others |
| Standard-split improvement is modest | Medium | **Mitigated:** MechSplit+ story carries the paper; dual-filter + frequency-stratified analyses add depth |
| Cross-attention doesn't beat concat | Low-Medium | Include as ablation; BridgeNet concat is the default; cross-attention is bonus |
| Reviewer questions dual-filter validity | Low | Methodology validated by PPI cold-split literature (Bernett 2024) and scaffold split literature (Gorantla 2024) |

---

## 11. Key References

1. M-CSA: https://www.ebi.ac.uk/thornton-srv/m-csa/
2. AlphaFill: Hekkelman et al., Nature Methods 2023
3. CLEAN: Yu et al., Science 2023
4. HIT-EC: Nature Communications 2026
5. ProtDETR: Yang et al., ICLR 2025
6. EC-Bench: Davoudi et al., Bioinformatics Advances 2026
7. ESM-GearNet: AAAI 2025
8. EnzymeCAGE: Nature Catalysis 2026
9. EZSpecificity: Cui et al., Nature 2025
10. RFdiffusion2: Nature Methods 2025
11. DISCODE: Kim et al., Metabolic Engineering 2025
12. Ribeiro et al., FEBS Journal 2025 (mechanism similarity framework)
13. Rhea: Bansal et al., NAR 2022
14. RetroRules 2026: NAR 2026
15. BRENDA 2026.1: NAR 2026
16. GOBoost: Cao et al., Bioinformatics 2025
17. ASL: Ridnik et al., ICCV 2021
18. LABind: Zhang et al., Nature Communications 2025
19. EasIFA: Wang et al., Nature Communications 2024
20. GraphEC: Song et al., Nature Communications 2024

---

## 12. Repository Structure

```
ai-researcher/
├── EnzymeML/                          # Main git repo (HySonLab/EnzymeML)
│   ├── models/
│   │   ├── as_predictor.py            # ActiveSitePredictor → EnzymeForge model
│   │   ├── gearnet/                   # GearNet layers and model
│   │   └── sequence_encoder.py        # BERT-based sequence encoder
│   ├── train/
│   │   ├── train_as_predictor.py      # Training loop
│   │   ├── data_loader.py            # Dataset and collate functions
│   │   └── losses.py                 # ASL, per-label focal, BCE
│   ├── benchmark/
│   │   ├── mechsplit_construction.py  # MechSplit+ benchmark builder      [NEW]
│   │   ├── mechanism_similarity.py    # M-CSA + Rhea-DRFP similarity      [NEW]
│   │   ├── dual_filter_split.py       # Mechanism × sequence dual filter  [NEW]
│   │   └── frequency_stratified.py    # Frequency-binned evaluation       [NEW]
│   ├── utils/
│   │   ├── features_extractors.py     # AlphaFill cofactor features       [NEW]
│   │   ├── brenda_query.py            # BRENDA SPARQL cofactor roles      [NEW]
│   │   └── drfp_utils.py             # DRFP fingerprint computation      [NEW]
│   ├── configs/configs.yaml          # Hyperparameters and paths
│   ├── data_processing.ipynb         # Data pipeline notebook
│   └── train.ipynb                   # Training notebook
├── PROJECT_OVERVIEW.md                # This file (revised)
├── literature_review_2024_2026.md    # Literature review
├── mechanism_cofactor_innovations.md  # Mechanism & cofactor innovations
├── literature_review_UPDATE_2026_03.md # March 2026 update addendum       [NEW]
├── Project_proposal.md               # Project proposal (revised)
└── CLAUDE.md                         # Claude Code guidance
```

---

*Revised: 2026-03-19*
