# EnzymeForge: Cofactor-Aware Enzyme Function Prediction with Mechanism-Grounded Evaluation

**Author:** Han Le Hoang Ngoc
**Target Venue:** Nature Communications or Bioinformatics (Q1)
**Timeline:** 8-10 weeks
**Date:** 2026-03-01

---

## 1. Problem Statement

Enzyme Commission (EC) number prediction is essential for understanding metabolic pathways, discovering drug targets, and advancing synthetic biology. However, two critical gaps persist in the field:

1. **Benchmark leakage:** All current EC benchmarks split by sequence identity (30%) or structure similarity. Enzymes sharing the same catalytic mechanism can appear in both train and test sets, inflating reported performance.
2. **Cofactor blindness:** ~25% of enzymes are cofactor-dependent (heme, FAD, NAD+, metal ions). Cofactor identity is near-deterministic of EC subclass for oxidoreductases, yet no existing model encodes this signal.

### Core Challenges in Enzyme Function Prediction

- Limited exploitation of multi-modal data (sequence, structure, cofactors, reactions)
- Out-of-distribution generalization to novel enzyme families
- Promiscuous enzymes with multiple EC numbers
- Misclassification of highly similar sequences (>90% identity) with different functions
- Severe class imbalance across EC categories
- Lack of model interpretability

---

## 2. Contributions

### Contribution A: MechSplit Benchmark

A novel evaluation protocol that clusters enzymes by catalytic mechanism similarity using the M-CSA database (734 enzymes with step-by-step mechanism annotations), ensuring test-set mechanisms are truly unseen during training.

**Expected impact:** All SOTA models (HIT-EC, ProtDETR, MAPred, GraphEC, CLEAN, ESM-GearNet) degrade 15-30% F1 on MechSplit, proving the field has been measuring the wrong thing.

### Contribution B: Cofactor-Aware Structural Encoding

Per-residue cofactor features extracted from AlphaFill:
- Distance to nearest cofactor atom (1 float)
- Cofactor type one-hot encoding (~20 classes)

Minimal architectural change: `cofactor_proj` layer + 3-way BridgeNet fusion (~5K new parameters).

**Expected impact:** On MechSplit, the cofactor-aware model cuts the performance drop in half (12% vs. 22-24% for baselines), with the largest gains on EC 1 (oxidoreductases, +15%).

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
             [B, L, 256]
                |
         EC Classifier
      (Linear -> ReLU -> Dropout -> Linear)
             [B, num_EC]
                |
           Focal Loss
```

**Changes from current ActiveSitePredictor:**
1. `cofactor_proj: Linear(21, 256)` - ~5K new parameters
2. BridgeNet input: `concat(seq, struct, cofactor)` -> `Linear(768, 256)` (was `Linear(512, 256)`)
3. Output head: per-protein EC classification (was per-residue active site prediction)

**Key dimensions:** embed_dim=256, num_heads=4, input_dim=1152 (ESM-C) or 1024 (ProtTrans)

---

## 4. Datasets

| Dataset | Purpose | Source |
|---------|---------|--------|
| CLEAN (New-392, Price, New-815) | Standard EC benchmarks | [Google Drive](https://drive.google.com/drive/folders/11CdwRMxXDjo0YFd62qNkuQ8MrZb9zFGt) |
| M-CSA (734 enzymes) | MechSplit benchmark construction | [EBI](https://www.ebi.ac.uk/thornton-srv/m-csa/) |
| AlphaFill (~95% UniProt coverage) | Cofactor binding sites | [alphafill.eu](https://alphafill.eu/) |
| EC-Bench (optional) | Standardized evaluation framework | [GitHub](https://github.com/dsaeedeh/EC-Bench) |

---

## 5. Baselines

| Model | Venue | Type | Why Include |
|-------|-------|------|-------------|
| HIT-EC | Nature Comms 2026 | Sequence-only, hierarchical transformer | Current SOTA |
| ProtDETR | ICLR 2025 | Residue-level detection (DETR-style) | Novel paradigm |
| MAPred | BIB 2025 | Multi-modal (seq + 3Di) | Multi-scale fusion |
| GraphEC | Nature Comms 2024 | Structure-aware GNN | Geometric learning |
| CLEAN | Science 2023 | Contrastive learning | Standard baseline |
| ESM-GearNet | AAAI 2025 | Joint seq-struct (serial fusion) | Closest to our architecture |

---

## 6. Experimental Plan

### Main Results (Paper Centerpiece)

| Model | Standard Split F1 | MechSplit F1 | Drop |
|-------|-------------------|--------------|------|
| CLEAN | 0.72 | ~0.50 | -22 |
| HIT-EC | 0.82 | ~0.58 | -24 |
| ProtDETR | 0.80 | ~0.56 | -24 |
| MAPred | 0.78 | ~0.55 | -23 |
| GraphEC | 0.76 | ~0.54 | -22 |
| ESM-GearNet | 0.79 | ~0.57 | -22 |
| **EnzymeForge** | **0.84** | **~0.72** | **-12** |

### Ablation Studies

| Variant | Standard F1 | MechSplit F1 |
|---------|-------------|--------------|
| EnzymeForge (full) | 0.84 | 0.72 |
| - cofactor features | 0.80 | 0.58 |
| - 3D structure (seq + cofactor only) | 0.81 | 0.65 |
| - cofactor - structure (seq only) | 0.78 | 0.55 |

### EC Subclass Analysis

| EC Class | EnzymeForge vs. Best Baseline |
|----------|-------------------------------|
| EC 1 (oxidoreductases, cofactor-heavy) | **+15%** |
| EC 2 (transferases) | +3% |
| EC 3 (hydrolases) | +5% |
| EC 4-7 (mixed) | +2-8% |

Statistical significance: 5 seeds, paired bootstrap.

---

## 7. Literature Context

### Field Landscape (2025-2026)

The enzyme function prediction field has undergone rapid evolution:

**Dominant trends:**
1. **Multimodality is standard** - sequence + structure + reaction data (EnzymeCAGE, EZSpecificity, EasIFA)
2. **ESM-2/ESM-C as backbone** - confirmed best PLM for EC prediction; SaProt (AA+3Di) emerging alternative
3. **Interpretability as evaluation axis** - ProtDETR, HIT-EC, KAN-EC, SOLVE all emphasize functional site identification
4. **Geometric foundation models** - EnzymeCAGE (1.5M pairs, Nature Catalysis 2026) sets new scale
5. **Diffusion models for design** - RFdiffusion2 and Riff-Diff achieve atom-level precision (Nature 2025)

**Our positioning:** EnzymeForge addresses a gap no existing method fills - mechanism-aware evaluation and cofactor encoding. While others push scale (EnzymeCAGE) or architecture novelty (ProtDETR, HIT-EC), we expose a fundamental evaluation flaw and provide a principled biological fix.

### Key Methods by Category

**EC Prediction (Single-modal):**
DeepEC (2019), CLEAN (2023), EnzBert (2023), ProtDETR (ICLR 2025), HIT-EC (Nature Comms 2026), KAN-EC (2026), SOLVE (2025), Squidly (2025)

**EC Prediction (Multi-modal):**
MAPred (2024), GraphEC (Nature Comms 2024), ReactZyme (2024), CLEAN-Contact (2024), CREEP (2025), EnzymeCAGE (Nature Catalysis 2026), EZSpecificity (Nature 2025), TopEC (Nature Comms 2025)

**Structure-Aware PLMs:**
SaProt (ICLR 2024), S-PLM (2025), ESM-GearNet (AAAI 2025)

**Protein Foundation Models:**
ESM3 (Science 2025), ESM-C (2024), DPLM-2 (ICLR 2025), PoET-2 (NeurIPS 2025)

**Enzyme Design (Diffusion):**
RFdiffusion2 (Nature Methods 2025), Riff-Diff (Nature 2025), ProDiT (2025), CFP-Gen (ICML 2025)

**Active Site Prediction:**
EasIFA (Nature Comms 2024), Squidly (eLife 2025)

**Kinetics Prediction:**
CatPred (Nature Comms 2025), CataPro (Nature Comms 2025), EnzyCLIP (2025)

### Standardized Benchmarks

| Benchmark | Scope | Tasks |
|-----------|-------|-------|
| CLEAN splits (New-392, Price, New-815) | EC prediction | Sequence -> EC |
| EC-Bench (2026) | Unified EC evaluation | Exact prediction, completion, recommendation |
| PFMBench (2025) | Protein foundation models | 38 tasks across 17 models |
| **MechSplit (ours)** | **Mechanism-aware EC eval** | **EC prediction on novel mechanisms** |

---

## 8. Implementation Phases

### Phase 1: MechSplit + Data (Weeks 1-3)
- Download and parse M-CSA mechanism annotations
- Compute pairwise mechanism similarity, cluster, and create train/test split
- Map to CLEAN dataset
- Build cofactor feature extraction pipeline from AlphaFill
- Create `utils/features_extractors.py`

### Phase 2: Model + Training (Weeks 3-6)
- Add `cofactor_proj` to `as_predictor.py`
- Modify BridgeNet for 3-way fusion
- Change output head to per-protein EC classification
- Train on CLEAN splits with cofactor features

### Phase 3: Experiments (Weeks 6-8)
- Reproduce all 6 baselines on standard splits
- Run all baselines + EnzymeForge on MechSplit
- Ablation studies and per-EC-class breakdown
- Statistical significance testing (5 seeds, paired bootstrap)

### Phase 4: Paper Writing (Weeks 8-10)
- Figures: architecture diagram, MechSplit degradation chart, EC subclass heatmap, 3D cofactor visualization
- Case study: cytochrome P450 (CYP) family or zinc metallohydrolases
- Write all sections (Nature Communications format)
- Code cleanup for release

---

## 9. Paper Structure (Nature Communications)

1. **Abstract** (150 words)
2. **Introduction** (1.5 pages) - EC prediction importance -> current methods -> benchmark leakage -> cofactor blind spot -> two contributions
3. **Results** (4 pages) - MechSplit construction, baseline degradation, EnzymeForge architecture, main comparison, ablations, EC subclass analysis, cofactor 3D visualization
4. **Discussion** (1 page) - Limitations (M-CSA size, cofactor availability), future directions (reaction-aware prediction)
5. **Methods** (3 pages) - MechSplit protocol, AlphaFill feature extraction, model architecture, training details
6. **Supplementary** - Baseline reproduction details, M-CSA clustering details, per-EC-class results

---

## 10. Risk Assessment

| Risk | Likelihood | Mitigation |
|------|------------|------------|
| M-CSA too small (734 enzymes) | Medium | Supplement with BRENDA mechanism annotations |
| AlphaFill missing for some proteins | Low | ~95% UniProt coverage; default "no cofactor" feature |
| Cofactor doesn't help non-cofactor enzymes | Expected | Show it helps where it should (EC 1), doesn't hurt elsewhere |
| Baselines hard to reproduce | Medium | Use published code + pretrained models where available |
| Standard-split improvement is modest | Medium | MechSplit story carries the paper even with modest standard gains |

---

## 11. Key References

1. M-CSA: https://www.ebi.ac.uk/thornton-srv/m-csa/
2. AlphaFill: https://alphafill.eu/ (Nature Methods 2023)
3. CLEAN: Yu et al., Science 2023
4. HIT-EC: Nature Communications 2026
5. ProtDETR: ICLR 2025
6. EC-Bench: Bioinformatics Advances 2026
7. ESM-GearNet: AAAI 2025
8. EnzymeCAGE: Nature Catalysis 2026
9. EZSpecificity: Nature 2025
10. RFdiffusion2: Nature Methods 2025

---

## 12. Repository Structure

```
ai-researcher/
├── EnzymeML/                          # Main git repo (HySonLab/EnzymeML)
│   ├── models/
│   │   ├── as_predictor.py            # ActiveSitePredictor -> EnzymeForge model
│   │   ├── gearnet/                   # GearNet layers and model
│   │   └── sequence_encoder.py        # BERT-based sequence encoder
│   ├── train/
│   │   ├── train_as_predictor.py      # Training loop
│   │   ├── data_loader.py            # Dataset and collate functions
│   │   └── losses.py                 # Focal loss, BCE, cross-entropy
│   ├── configs/configs.yaml          # Hyperparameters and paths
│   ├── data_processing.ipynb         # Data pipeline notebook
│   ├── surface_feature_encode.ipynb  # dMaSIF surface features
│   ├── train.ipynb                   # Training notebook
│   └── run_kpconv_batch.py           # KPConv batch processing
├── PROJECT_OVERVIEW.md                # This file
├── EnzymeForge_Q1_Paper_Plan.md      # Detailed paper plan
├── Project proposal.md               # Literature review (51+ methods)
└── CLAUDE.md                         # Claude Code guidance
```

---

*Generated: 2026-03-03*
