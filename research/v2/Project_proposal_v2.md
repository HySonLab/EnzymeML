# EnzymeForge: Cofactor-Aware Enzyme Function Prediction with Mechanism-Grounded Evaluation

**Han Le Hoang Ngoc**
hanlehngoc080601@gmail.com
+84 918 817 826

**Date:** 2026-03-19 (Revised)
**Target Venue:** Nature Communications

---

## I. Introduction

Enzymes are crucial biological molecules that catalyze chemical reactions, enabling life-sustaining processes. Predicting enzyme function via Enzyme Commission (EC) number classification is essential for understanding metabolic pathways, discovering drug targets, and advancing synthetic biology.

Despite remarkable progress in the field—with 50+ computational methods published between 2019 and 2026—two fundamental problems remain unsolved:

**Problem 1: Benchmark Leakage via Shared Mechanisms.** All current EC benchmarks (CLEAN splits, EC-Bench 2026, PFMBench 2025) split datasets by sequence identity (30–50%) or structure similarity. This means enzymes that catalyze reactions through identical or highly similar mechanisms can appear in both training and test sets. Models then memorize mechanism-specific patterns rather than learning to generalize to novel catalytic chemistry. Multiple 2025–2026 reviews have flagged this as a limitation (ACS Catalysis 2026, Curr Opin Biotechnol 2026), and the problem has been documented in analogous settings: PPI cold-splits (Bernett, Brief Bioinform 2024), drug scaffold splits (Gorantla, ICANN 2024), and GO rare-term evaluations (Gu, Brief Bioinform 2024).

**Problem 2: Cofactor Blindness.** Approximately 25% of characterized enzymes are cofactor-dependent. For oxidoreductases (EC 1)—the largest and most industrially important enzyme class—cofactor identity (NAD+, FAD, heme, FMN, etc.) is near-deterministic of EC subclass. Yet no existing EC predictor encodes cofactor information as an input feature. DISCODE (Kim et al., Metabolic Engineering 2025) predicts cofactor preference from sequence but does not use cofactor identity for EC prediction. EasIFA and LABind use reaction/ligand SMILES but not transplanted 3D cofactor coordinates.

### Challenges in Enzyme Function Prediction

1. **Limited multimodal exploitation:** most methods use only sequence, or sequence + structure, but not cofactors
2. **Out-of-distribution generalization:** novel enzyme families with unseen mechanisms
3. **Enzyme promiscuity:** one enzyme → multiple EC numbers
4. **Misclassification:** highly similar sequences (>90% identity) with different functions
5. **Class imbalance:** severe long-tail distribution across EC categories
6. **Interpretability:** deep models lack transparency

---

## II. Objectives & Contributions

We propose **EnzymeForge**, a cofactor-aware enzyme function prediction model evaluated on a novel mechanism-grounded benchmark. Our three main contributions:

### Contribution 1: MechSplit+ — Multi-Database Mechanism-Aware Benchmark

A novel evaluation protocol that clusters enzymes by catalytic mechanism similarity using multiple databases (M-CSA bond-change vectors, Rhea-DRFP reaction fingerprints, RetroRules templates), ensuring test-set mechanisms are truly unseen during training. Includes multi-threshold reporting (30/40/50/60%), dual-filter evaluation (mechanism × sequence identity), and frequency-stratified analysis.

**Expected result:** All SOTA models degrade 15–30% F1 on MechSplit+, proving current benchmarks inflate performance.

### Contribution 2: Cofactor-Aware Structural Encoding

Per-residue cofactor features extracted from AlphaFill (distance to nearest cofactor atom + cofactor type one-hot, weighted by BRENDA functional roles), integrated into a three-way fusion architecture (sequence + structure + cofactor) with cofactor-conditioned cross-attention.

**Expected result:** The cofactor-aware model cuts the MechSplit+ performance drop in half (12% vs. 22–24% for baselines), with +15% improvement on EC 1 (oxidoreductases).

### Contribution 3: Empirical Analysis of Cofactor-Mechanism Interaction

Comprehensive experiments demonstrating that cofactor features specifically help on mechanism-novel enzymes: ablation studies, dual-filter analysis, per-EC-class breakdown, frequency-stratified evaluation, and a CYP450 case study.

**Expected result:** Cofactor features help most in the "novel mechanism" regime, providing biological insight into why current models fail.

---

## III. Existing Methods (Updated 2019–2026)

### A. EC Number Prediction — Single Modal

| # | Method | Year | Venue | Key Innovation |
|---|--------|------|-------|----------------|
| 1 | DeepEC | 2019 | PNAS | CNN on protein sequences |
| 2 | CLEAN | 2023 | Science | Contrastive learning |
| 3 | EnzBert | 2023 | Bioinformatics | Attention on sequences |
| 4 | EnzymeNet | 2023 | Bioinf Adv | Residual neural networks |
| 5 | BEC-Pred | 2024 | J Cheminform | BERT on reaction SMILES |
| 6 | EnzHier | 2024 | ISBRA 2025 | Hierarchical contrastive loss |
| 7 | ProtDETR | 2025 | ICLR | Residue-level DETR detection |
| 8 | HIT-EC | 2026 | Nature Comms | 4-level hierarchical transformer + evidential DL |
| 9 | KAN-EC | 2026 | npj AI | Kolmogorov-Arnold Networks |
| 10 | SOLVE | 2025 | Chem Sci | Ensemble + Shapley interpretability |
| 11 | Squidly | 2025 | eLife | Contrastive per-token PLM embeddings |

### B. EC Prediction — Multi-Modal

| # | Method | Year | Venue | Modalities |
|---|--------|------|-------|------------|
| 12 | MAPred | 2025 | BIB | Seq + 3Di (multi-scale) |
| 13 | GraphEC | 2024 | Nature Comms | Seq + structure (GNN) + label diffusion |
| 14 | CLEAN-Contact | 2024 | Commun Biol | Seq + contact maps |
| 15 | TopEC | 2025 | Nature Comms | 3D GNN + localized descriptors |
| 16 | EnzymeCAGE | 2026 | Nature Catal | Structure + reaction + evolution (1.5M pairs) |
| 17 | EZSpecificity | 2025 | Nature | Seq + SE(3)-GNN + substrate graph |
| 18 | EasIFA | 2024 | Nature Comms | PLM + 3D + reaction cross-attention |
| 19 | Horizyn-1 | 2025 | bioRxiv | Dual-encoder contrastive (8.9M pairs) |
| 20 | RC-GNN | 2026 | bioRxiv | Reaction center graph augmentation |

### C. Cofactor-Related Methods

| # | Method | Year | Venue | Relevance |
|---|--------|------|-------|-----------|
| 21 | DISCODE | 2025 | Metab Eng | Predicts NAD/NADP preference (does NOT use cofactor for EC) |
| 22 | LABind | 2025 | Nature Comms | Ligand-aware binding site (cross-attention, generalizes to unseen ligands) |
| 23 | GPred | 2024 | CSBJ | Metal-binding site prediction (geometry-aware GNN) |
| 24 | PRIME | 2025 | JMB | Metal-binding (ESM + physics) |

### D. Structure-Aware PLMs

| # | Method | Year | Venue | Key Innovation |
|---|--------|------|-------|----------------|
| 25 | SaProt | 2024 | ICLR | AA + Foldseek 3Di tokens |
| 26 | S-PLM | 2025 | Adv Sci | Swin-Transformer + ESM2 contrastive |
| 27 | ESM-GearNet | 2025 | AAAI | Serial fusion of ESM-2 + GearNet |
| 28 | ESM-C | 2024 | EvolutionaryScale | 300M/600M/6B, matches ESM-2 15B |

### E. Protein Foundation Models & Enzyme Design

| # | Method | Year | Venue | Key Innovation |
|---|--------|------|-------|----------------|
| 29 | ESM3 | 2025 | Science | 98B params, joint seq-struct-function |
| 30 | DPLM-2 | 2025 | ICLR | Multimodal diffusion PLM |
| 31 | PoET-2 | 2025 | NeurIPS | Retrieval-augmented, 182M params |
| 32 | RFdiffusion2 | 2025 | Nature Methods | Atom-level active site scaffolding |
| 33 | Riff-Diff | 2025 | Nature | Rotamer-based catalytic motif scaffolding |

### F. Mechanism Databases & Analysis

| # | Resource | Year | Relevance |
|---|----------|------|-----------|
| 34 | M-CSA | ongoing | 734 step-by-step mechanisms; basis for MechSplit |
| 35 | Rhea + DRFP | 2022/2023 | Reaction fingerprints for mechanism similarity expansion |
| 36 | RetroRules 2026 | 2026 | 1.17M templates, 5,796 EC numbers |
| 37 | BRENDA 2026.1 | 2026 | 8,698 EC classes, cofactor functional roles |
| 38 | KEGG RDM | 2025 | Reaction center transformation patterns |
| 39 | Mechanism similarity (FEBS J) | 2025 | Bond-change vector framework |
| 40 | MechFind | 2025 | De novo mechanism prediction (14,199 entries) |

### G. Benchmarks

| # | Benchmark | Year | What It Evaluates |
|---|-----------|------|-------------------|
| 41 | CLEAN splits | 2023 | New-392, Price-149, New-815 (sequence identity splits) |
| 42 | EC-Bench | 2026 | Unified EC evaluation: exact, completion, recommendation |
| 43 | PFMBench | 2025 | 38 tasks across 17 protein foundation models |
| 44 | ReactZyme | 2024 | Enzyme-reaction prediction (time, enzyme, reaction splits) |
| 45 | **MechSplit+ (ours)** | **2026** | **Mechanism-aware EC eval with dual filter** |

---

## IV. Approaches & Strategy

### Training Strategy Components

1. **Asymmetric Loss (ASL):** replaces focal loss for better long-tail EC class handling (Ridnik et al., ICCV 2021)
2. **Per-label focal parameters:** GOBoost-inspired frequency-dependent gamma values (Cao et al., Bioinformatics 2025)
3. **Hierarchical 4-level EC output head:** mirrors EC hierarchy (HIT-EC-inspired)
4. **Cross-attention fusion:** cofactor-conditioned attention between protein tokens and cofactor embeddings (EasIFA/LABind-inspired)
5. **Label diffusion at test time:** optional post-processing using mechanism similarity as edge weights (GraphEC/SPROF-GO)

### Evaluation Strategy

1. **Standard splits:** New-392, New-815, Price-149 (for comparability)
2. **MechSplit+ (multi-threshold):** 30%, 40%, 50%, 60% mechanism similarity
3. **Dual-filter:** mechanism similarity × sequence identity (2×2)
4. **Frequency-stratified:** rare (< 10), medium (10–50), common (> 50)
5. **Per-EC-class:** EC 1 through EC 7 breakdown
6. **Metrics:** Micro-F1, Macro-F1, Precision, Recall, per-class F1

---

## V. Datasets & Benchmarks

### Datasets Used

| Dataset | Purpose | Source |
|---------|---------|--------|
| CLEAN splits | Standard EC benchmarks | Google Drive |
| M-CSA | MechSplit core mechanisms | EBI |
| Rhea + DRFP | MechSplit expansion | rhea-db.org, GitHub |
| RetroRules 2026 | MechSplit expansion | retrorules.org |
| AlphaFill | Cofactor binding sites | alphafill.eu |
| BRENDA 2026.1 | Cofactor functional roles | brenda-enzymes.org |
| EC-Bench | Optional standardized evaluation | GitHub |

### Key Baselines (Ranked by Priority)

**Must-have:** HIT-EC, CLEAN, ESM-GearNet
**High priority:** ProtDETR, GraphEC
**Medium priority:** MAPred, PARSE (zero-shot baseline)

### Updated Rankings (2025–2026)

HIT-EC > ProtDETR > EnzymeCAGE > GraphEC > CLEAN > others (on standard splits)

ESM-2 confirmed as best PLM for EC prediction (BMC Bioinformatics 2025); BLASTp + PLM complementary.

EC-Bench (2026) provides first unified benchmark, but does NOT address mechanism-based splitting.

---

## VI. Field Trends (March 2026)

1. **Multimodality is standard.** Sequence-only models are being superseded (EnzymeCAGE, EZSpecificity, EasIFA).
2. **ESM-2 remains dominant;** ESM-C offers matching quality at lower cost; SaProt (AA+3Di) is emerging.
3. **Interpretability is a major theme.** ProtDETR, HIT-EC, KAN-EC, SOLVE, DISCODE all provide site identification.
4. **Diffusion models transform enzyme design.** RFdiffusion2, Riff-Diff achieve atom-level precision.
5. **Geometric foundation models are emerging.** EnzymeCAGE (1.5M pairs) sets new scale.
6. **Benchmark rigor gaining traction.** EC-Bench, multiple reviews noting split inflation. MechSplit+ fills the mechanism gap.
7. **Cofactor context recognized as underutilized.** ACS Catalysis 2026, BioDesign Research 2025 reviews explicitly call for cofactor-aware modeling.
8. **LLM-based protein understanding** (ProteinGPT, Prot2Chat) enables NL interaction but not high-throughput prediction.

---

## VII. Timeline (10 Weeks)

| Week | Phase | Key Deliverables |
|------|-------|-----------------|
| 1 | Data collection | M-CSA parsed, Rhea-DRFP computed, AlphaFill pipeline started |
| 2 | MechSplit+ construction | Mechanism similarity computed, clusters at 4 thresholds, train/test splits |
| 3 | Feature extraction + model setup | Cofactor features extracted, architecture modified, BRENDA queried |
| 4 | Model training (standard) | EnzymeForge trained on CLEAN standard splits |
| 5 | Model training (MechSplit+) | EnzymeForge trained on all MechSplit+ splits, ablations started |
| 6 | Baseline reproduction | HIT-EC, CLEAN, ESM-GearNet on standard + MechSplit+ |
| 7 | Analysis | All tables computed, dual-filter analysis, frequency-stratified analysis |
| 8 | Paper writing | Methods + Results drafted, figures started |
| 9 | Paper writing | Introduction + Discussion drafted, all figures completed |
| 10 | Finalization | Paper polished, code cleaned, supplementary completed, submission |

---

## VIII. Key References

1. Yu T et al. Enzyme function prediction using contrastive learning. Science. 2023;379:1358-1363.
2. Trustworthy prediction of enzyme commission numbers using a hierarchical interpretable transformer (HIT-EC). Nat Commun. 2026.
3. Yang Z et al. Interpretable Enzyme Function Prediction via Residue-Level Detection (ProtDETR). ICLR 2025.
4. Song Y et al. Accurately predicting enzyme functions through geometric graph learning (GraphEC). Nat Commun. 2024.
5. Hekkelman ML et al. AlphaFill: enriching AlphaFold models with ligands and cofactors. Nat Methods. 2023.
6. Ribeiro AJM et al. Measuring catalytic mechanism similarity. FEBS J. 2025.
7. Davoudi S et al. EC-Bench: a benchmark for enzyme commission number prediction. Bioinf Adv. 2026.
8. EnzymeCAGE: A geometric foundation model for enzyme retrieval. Nat Catalysis. 2026.
9. Cui H et al. Enzyme specificity prediction (EZSpecificity). Nature. 2025.
10. Kim J et al. DISCODE: Deep learning for NAD/NADP cofactor prediction. Metab Eng. 2025.
11. Wang X et al. Multi-modal active site annotation (EasIFA). Nat Commun. 2024.
12. Zhang Y et al. LABind: ligand-aware binding site prediction. Nat Commun. 2025.
13. Ridnik T et al. Asymmetric Loss For Multi-Label Classification. ICCV 2021.
14. Cao X et al. GOBoost: per-label focal parameters. Bioinformatics. 2025.
15. Bansal P et al. Rhea, the reaction knowledgebase. NAR. 2022.
16. RetroRules 2026. NAR. 2026.
17. BRENDA in 2026. NAR. 2026.
18. ESM-GearNet: Joint seq-struct representation. AAAI 2025.
19. Machine Learning-Driven Enzyme Mining. ACS Catal. 2026;16(1):12-30.
20. From machine learning to multimodal models: The AI revolution in enzyme engineering. BioDesign Res. 2025.

---

*Revised: 2026-03-19*
