# Paper Positioning: EnzymeForge in the 2024-2026 Landscape

## Table of Contents

1. [5-Axis Landscape Analysis](#5-axis-landscape-analysis)
2. [EnzymeForge Positioning Statements](#enzymeforge-positioning-statements)
3. [Related Work Section Outline](#related-work-section-outline)

---

## 5-Axis Landscape Analysis

### Axis 1: Input Representations (4 Generations)

| Generation | Representation | Example Papers | Strengths | Weaknesses |
|-----------|---------------|----------------|-----------|------------|
| **Gen 1** (pre-2022) | Hand-crafted features (AAC, dipeptide, PSSM) | DEEPre, ECPred | Interpretable, fast | Low capacity, no structural info |
| **Gen 2** (2022-2023) | PLM embeddings (ESM-2, ProtTrans) | CLEAN, ProteInfer | Rich learned features, transfer learning | Sequence-only, miss 3D context |
| **Gen 3** (2023-2024) | PLM + predicted structures | CLEAN-Contact, GraphEC, **EnzymeForge** | Multi-modal, structural grounding | Expensive, structure prediction errors propagate |
| **Gen 4** (2024-2026) | Multi-track foundation models | ESM3, S-PLM, ProstT5 | End-to-end learned, massive scale | Compute-heavy, black-box, eval gaps |

**EnzymeForge position:** Gen 3 with a unique Gen 3.5 element (cofactor integration). Our cofactor features add catalytic context that pure structure-based Gen 3 methods lack. We bridge Gen 3 and the emerging active-site-focused approach.

### Axis 2: Evaluation Rigor (5 Benchmarks)

| Benchmark | Split Strategy | What It Tests | Papers Using It | Difficulty |
|-----------|---------------|---------------|-----------------|------------|
| CLEAN (standard) | Random 70/30 | Interpolation within known EC space | Most papers (15/20) | Easy |
| CLEAN NEW-392 | Temporal (post-2023 enzymes) | Generalization to new annotations | CLEAN, GraphEC, CLEAN-Contact | Medium |
| Price-149 | Expert-curated novel enzymes | Function on truly novel enzymes | CLEAN, CLEAN-Contact | Hard |
| CARE | Multi-protocol (identity, time, taxonomy) | Systematic robustness | CARE benchmark paper | Variable |
| **MechSplit** | Mechanism-clustered (M-CSA) | Generalization across mechanisms | **EnzymeForge (ours)** | Hard |
| ReactZyme | Reaction-stratified | Generalization to new reactions | ReactZyme paper | Very Hard |

**EnzymeForge position:** MechSplit is the **only** benchmark that explicitly tests mechanism generalization. CARE tests sequence identity splits but does not cluster by catalytic mechanism. ReactZyme tests reaction novelty. These three are complementary, and MechSplit fills a unique gap.

### Axis 3: Structural Representation

| Method | Papers | Compute Cost | Expressiveness | MechSplit Robustness |
|--------|--------|-------------|----------------|---------------------|
| Contact maps (binary) | CLEAN-Contact | Low | Low (topology only) | Low (fold-dependent) |
| GearNet (CA-CA message passing) | **EnzymeForge** | Medium | Medium (local geometry) | Medium (some overfitting) |
| Multi-relational GNN | GraphEC | Medium-High | High (multi-scale) | Unknown |
| SE(3)-Transformer | DPFunc, EnzymeCAGE | High | Very High (equivariant) | Unknown |
| 3Di structural alphabet | MAPred, ProstT5 | Very Low | Medium-High (fold-level) | Expected: High |
| Persistent homology | TopEC | High | Medium (topological) | Unknown |
| Voxelized 3D | ESM3 | Very High | Very High (volumetric) | Unknown |

**EnzymeForge position:** GearNet occupies a middle ground -- more expressive than contact maps but less principled than SE(3)-equivariant methods. Our GearNet shows overfitting on MechSplit (structure encodes fold, which correlates with mechanism in standard splits). **3Di is the most promising replacement:** comparable expressiveness at 100x lower compute, and naturally more robust to fold variation because it captures local structural motifs rather than global fold.

### Axis 4: Catalytic Context Integration

| Approach | Papers | Signal Source | Coverage | Reliability | MechSplit Expected Impact |
|----------|--------|--------------|----------|-------------|--------------------------|
| None (sequence/structure only) | CLEAN, GraphEC, TopEC | N/A | 100% | N/A | Baseline |
| **Cofactor features (AlphaFill)** | **EnzymeForge** | AlphaFill templates | ~60% | Medium (template-dependent) | +5-8% F1 (observed) |
| Active site masks (M-CSA) | EasIFA | M-CSA database | ~40% direct, ~90% with transfer | High (experimentally curated) | **+10% F1 (reported)** |
| Active site geometry (local 3D) | EnzymeCAGE | Catalytic residue coords | ~40% | High | +8-12% F1 (reported) |
| Reaction SMILES | EZSpecificity, CatPred | BRENDA, Rhea | ~30% | High | Unknown |
| Homolog consensus | EZpred | MMseqs2 | ~85% | Medium-High | +4-10% F1 (reported) |

**EnzymeForge position:** Our cofactor features were the **first** attempt to integrate catalytic context into EC prediction. The 2025 papers (EasIFA, EnzymeCAGE) validate our thesis but show that direct active site annotations are more reliable. We propose upgrading from cofactor proxy to active site annotations in EnzymeForge v2.

**Key insight:** Cofactors work because they bind near active sites. The information flow is: **active site geometry -> cofactor binding -> cofactor features -> EC prediction**. By going directly to active site geometry, we skip two noisy intermediate steps.

### Axis 5: Classification Architecture

| Architecture | Papers | Multi-label | Hierarchical | Scalability |
|-------------|--------|-------------|-------------|-------------|
| Flat MLP + softmax/sigmoid | CLEAN, GraphEC, **EnzymeForge** | No (softmax) or weak (sigmoid) | No | Limited by class count |
| Contrastive + kNN | CLEAN, CLEAN-Contact | Yes (naturally) | No | Scales with database |
| Hierarchical classifiers | HIT-EC | Yes | Yes (tree-structured) | Good |
| Detection transformer | ProtDETR | Yes (by design) | Partial | Flexible |
| KAN | KAN-EC | No | No | Better param efficiency |

**EnzymeForge position:** Our flat softmax classifier is the simplest approach. The contrastive approach (CLEAN) is better for open-set EC prediction (new EC numbers). Hierarchical classification (HIT-EC) improves consistency. For our paper, the flat classifier is sufficient, but hierarchical consistency could be added with minimal effort.

---

## EnzymeForge Positioning Statements

### For the Abstract

> "We introduce MechSplit, a mechanism-clustered evaluation benchmark that exposes 15-30% F1 drops in state-of-the-art models, and demonstrate that cofactor-aware encoding from AlphaFill halves this performance gap by implicitly capturing active site context."

### For the Introduction

> "While recent work has leveraged foundation models (ESM3), contrastive learning (CLEAN-Contact), and multi-modal fusion (MMPFP, MAPred) to improve EC prediction on standard benchmarks, evaluation on mechanism-aware splits reveals that these gains largely reflect memorization of fold-function correlations rather than learning of catalytic principles."

### For the Related Work (positioning paragraph)

> "Our work differs from prior approaches in two key aspects. First, MechSplit provides a complementary evaluation protocol to CARE's sequence-identity splits and ReactZyme's reaction-stratified splits by explicitly clustering enzymes by catalytic mechanism, testing whether models learn catalytic principles rather than sequence or fold similarity. Second, our cofactor-aware encoding is, to our knowledge, the first integration of catalytic co-factor information into EC prediction, motivated by the same hypothesis that concurrent work (EasIFA, EnzymeCAGE) validates: that catalytic context is more informative than global fold for function prediction."

### For the Discussion

> "The success of our cofactor features and the concurrent emergence of active-site-focused methods (EasIFA, EnzymeCAGE) point to a paradigm shift from fold-based to mechanism-based enzyme function prediction. Our MechSplit benchmark quantifies this shift and our cofactor encoding provides a first step; direct active site annotations represent the natural next step."

---

## Related Work Section Outline

### Suggested Structure (for EnzymeForge paper)

#### 2.1 Protein Language Models for Function Prediction
- ESM-2, ProtTrans as backbone encoders (background)
- CLEAN and contrastive learning approaches (CLEAN-Contact)
- Foundation models (ESM3, S-PLM, ProstT5) as the performance ceiling
- *Our position:* We use ProtTrans/ESM-C as encoders; our contribution is downstream architecture and features, not the backbone.

#### 2.2 Structure-Aware Enzyme Classification
- Contact map approaches (CLEAN-Contact)
- GNN approaches (GraphEC, TopEC, GearNet)
- Equivariant methods (DPFunc, EnzymeCAGE)
- 3Di structural alphabet (MAPred, ProstT5)
- *Our position:* GearNet provides local structural context; 3Di is a promising lightweight alternative.

#### 2.3 Catalytic Context in Function Prediction
- Cofactor integration (EnzymeForge -- ours, first to do this)
- Active site attention (EasIFA -- concurrent, validates our thesis)
- Active site geometry (EnzymeCAGE -- concurrent, stronger version)
- Reaction-aware prediction (EZSpecificity, CatPred)
- Homolog consensus (EZpred)
- *Our position:* Cofactor features are a novel proxy for catalytic context; active site annotations are the natural evolution.

#### 2.4 Evaluation Benchmarks for Enzyme Function
- Standard CLEAN benchmark limitations
- CARE multi-protocol evaluation
- ReactZyme reaction-stratified benchmark
- MechSplit mechanism-clustered benchmark (ours)
- *Our position:* MechSplit uniquely tests mechanism generalization, complementing CARE (identity) and ReactZyme (reaction).

#### 2.5 Multi-modal Fusion for Protein Tasks
- MMPFP (sequence + structure + text)
- MAPred (multi-scale alignment)
- DPFunc (dual-path with modality dropout)
- *Our position:* BridgeNet provides 3-way fusion (sequence + structure + cofactor); gated variant learns modality importance.
