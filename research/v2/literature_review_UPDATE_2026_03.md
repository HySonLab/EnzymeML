# Literature Review Update — March 2026 Addendum

**Project:** EnzymeForge (HySonLab/EnzymeML)
**Date:** 2026-03-19
**Scope:** New papers and insights since the March 7, 2026 literature review, plus consolidated gap analysis driving the revised 3-contribution strategy.

---

## 1. Newly Identified Papers (Not in Previous Reviews)

### 1.1 DISCODE: Deep Learning for NAD/NADP Cofactor Prediction (Metabolic Engineering, Jan 2025)

**Reference:** Kim J, Woo J, Park JY, Kim KJ, Kim D. Deep learning for NAD/NADP cofactor prediction and engineering using transformer attention analysis in enzymes. Metab Eng. 2025;87:86-94. doi:10.1016/j.ymben.2024.11.007

**Architecture:**
- Transformer-based classifier trained on 7,132 NAD(P)-dependent enzyme sequences
- Input: full-length protein sequences (no structural or cofactor coordinate features)
- Output: binary classification of NAD vs. NADP preference
- Interpretability: attention layer analysis identifies residues interacting with NAD(P)

**Performance:** 97.4% accuracy and 97.3% F1 for cofactor preference classification.

**Key Innovation:** Attention weights align with structurally important residues near cofactor binding sites. Integrated into a cofactor-switching design pipeline (DISCODE) that automates identification of residues to mutate for changing cofactor specificity.

**Critical Gap Relative to EnzymeForge:**
- DISCODE predicts WHICH cofactor an enzyme prefers, but does NOT use cofactor identity/proximity as a feature for EC number prediction
- DISCODE is sequence-only; it does not use 3D cofactor coordinates from AlphaFill
- DISCODE covers only NAD/NADP-dependent oxidoreductases; EnzymeForge covers all cofactor types (~20 classes)
- **EnzymeForge's novelty is complementary:** we use cofactor identity and spatial proximity as INPUT features to improve EC prediction, while DISCODE uses sequence attention to PREDICT cofactor preference

### 1.2 Recent Review: Deep Learning and Generative AI in Enzyme Engineering (Curr Opin Biotechnol, 2026)

**Reference:** Current Opinion in Biotechnology, "Chemical Biotechnology (2026)" collection. Published Dec 2025.

**Key finding directly relevant to EnzymeForge:**
- The review explicitly notes that GraphEC and CLEAN use permissive sequence identity cutoffs (40% and 50% respectively), which "increases the likelihood of homologous proteins occurring in the training and test sets, artificially boosting the models' prediction performance"
- Notes that simple MLP models on ESM2/ProTrek/OneProt embeddings can outperform CLEAN and TopEC, suggesting that embeddings matter more than architecture
- This supports EnzymeForge's strategy: the primary contribution is better EVALUATION (MechSplit) and better FEATURES (cofactors), not architectural novelty alone

### 1.3 ACS Catalysis Review: ML-Driven Enzyme Mining (ACS Catal, 2026)

**Reference:** ACS Catal. 2026;16(1):12-30. doi:10.1021/acscatal.5c04814

**Key insight for EnzymeForge:**
- Explicitly identifies that "enzyme kinetics are context-dependent and modulated by cofactors, temperature, pH... most ML models lack access to such metadata or fail to incorporate it systematically"
- This validates EnzymeForge's core thesis: cofactor context is underutilized in current EC prediction models
- The review calls for "multitask learning, integration of multimodal data, and explainable AI" as emerging strategies

### 1.4 BioDesign Research Review: AI Revolution in Enzyme Engineering (2025)

**Reference:** Cui H, Meng S. From machine learning to multimodal models: The AI revolution in enzyme engineering. BioDesign Research. 2025;8:100044. doi:10.1016/j.bidere.2025.100044

**Key insight for EnzymeForge:**
- Proposes encoding "key contextual variables—pH, temperature, solvent composition, substrate and product identities, and cofactor availability" at the single-enzyme scale
- Explicitly calls for "cofactor-specific prediction and regeneration/recycling optimization" as a distinct task
- This frames cofactor-aware EC prediction as part of a broader movement toward condition-aware enzyme modeling

### 1.5 Nature Microbiology: Accelerating Gene Function Discovery with AI (Feb 2026)

**Reference:** Palsson BO, Lee SY, Kim GB. Approaches for accelerating microbial gene function discovery using artificial intelligence. Nat Microbiol. 2026;11(2):350-358. doi:10.1038/s41564-025-02214-1

**Relevance:** Highlights the practical need for accurate EC prediction in microbial genome annotation and metabolic modeling — a direct application domain for EnzymeForge.

---

## 2. Consolidated Research Gap Analysis

Based on the complete literature survey (51+ methods, 2019–2026), the following table identifies all major gaps and maps them to existing methods and EnzymeForge's contributions:

### 2.1 Gap Map

| Gap ID | Gap Description | Who Partially Addresses It | What's Still Missing | EnzymeForge Contribution |
|--------|----------------|---------------------------|---------------------|-------------------------|
| **G1** | Benchmark leakage via shared mechanisms between train/test | ReactZyme (reaction-similarity split), EC-Bench (sequence-based only) | No benchmark uses M-CSA mechanism similarity or Rhea-DRFP reaction similarity for splitting on standard EC benchmarks | **MechSplit+**: multi-database, multi-threshold mechanism-aware benchmark |
| **G2** | Cofactor blindness in EC prediction | DISCODE (predicts cofactor preference, not EC), EasIFA (uses reaction SMILES), EZSpecificity (uses substrate graphs) | No EC predictor uses per-residue cofactor distance + type features from AlphaFill | **Cofactor-aware encoding**: AlphaFill-derived [L, 21] per-residue features |
| **G3** | No evaluation separates mechanism-specific failure from homology-based leakage | PPI cold-splits (Bernett 2024), scaffold splits (Gorantla 2024) | No enzyme benchmark uses dual filtering (mechanism similarity AND sequence identity) | **Dual-filter evaluation**: 2×2 analysis of mechanism × sequence similarity |
| **G4** | No frequency-stratified evaluation on mechanism splits | GO rare-term stratification (Gu 2024), GOBoost (Cao 2025) | EC prediction not reported by class frequency bins on mechanism-aware splits | **Frequency-stratified MechSplit reporting** |
| **G5** | Simple fusion for multi-modal enzyme features | BridgeNet concat (current), EasIFA cross-attention (reaction-conditioned) | No cross-attention between protein tokens and cofactor embeddings | **Cofactor-conditioned cross-attention** (ablation) |
| **G6** | Training losses don't handle extreme EC class imbalance well | Focal loss (standard), GOBoost (per-label gamma), ASL (asymmetric) | ASL/per-label focal not applied to EC prediction on mechanism-aware splits | **ASL + per-label focal loss** for MechSplit |

### 2.2 Novelty Verification Against Latest Literature

| Claim | Status (March 2026) | Evidence |
|-------|---------------------|----------|
| AlphaFill per-residue cofactor features as input to EC classifier | **NOVEL** — no published method does this | DISCODE uses attention to find cofactor-relevant residues but doesn't input cofactor features; EasIFA/LABind use reaction/ligand SMILES, not transplanted 3D coordinates |
| MechSplit benchmark using M-CSA mechanism similarity | **NOVEL** — no existing benchmark uses this | EC-Bench (2026) uses sequence-based splits only; ReactZyme uses reaction-similarity but at reaction level, not mechanism step level, and not mapped to CLEAN benchmarks |
| Dual-filter evaluation (mechanism × sequence) | **NOVEL** — no enzyme benchmark does this | Drug discovery has scaffold splits; PPI has cold-splits; no EC prediction benchmark combines both |
| Showing cofactor features specifically help on mechanism-novel enzymes | **NOVEL** — pending experimental confirmation | No prior work correlates cofactor-aware features with mechanism-based generalization |

---

## 3. Field Trends Update (March 2026)

### 3.1 Trends Reinforcing EnzymeForge's Strategy

1. **Evaluation rigor is now a publishable contribution.** EC-Bench (Bioinformatics Advances, 2026) was published solely as a benchmarking framework. MechSplit+ adds a dimension (mechanism-awareness) that EC-Bench explicitly lacks.

2. **Cofactor context is recognized as underutilized.** Multiple 2025–2026 reviews (ACS Catalysis, BioDesign Research, Current Opinion in Biotechnology) call for incorporating cofactor metadata. EnzymeForge is the first to act on this.

3. **Simple models + better features beats complex architectures.** The Curr Opin Biotechnol review notes that MLP on ESM2/ProTrek embeddings outperforms CLEAN and TopEC. This supports EnzymeForge's strategy: the cofactor feature addition (~5K parameters) matters more than architectural complexity.

4. **Hierarchical prediction is standard.** HIT-EC (Nature Comms 2026) established four-level hierarchical transformers. EnzymeForge should adopt hierarchical output heads.

### 3.2 Potential Competitive Threats

| Threat | Assessment | Mitigation |
|--------|-----------|------------|
| Another group creates a mechanism-aware benchmark | Low probability (niche intersection of M-CSA + ML) | Publish MechSplit+ as a preprint early; expand to Rhea-DRFP for broader coverage |
| EnzymeCAGE adds cofactor features | Medium (they have the infrastructure) | EnzymeCAGE uses reaction SMILES, not cofactor coordinates; our AlphaFill approach is orthogonal |
| HIT-EC team adds structural/cofactor modalities | Low (their focus is interpretability, not multi-modality) | Our contribution is benchmark + cofactor; even if HIT-EC adds structure, MechSplit remains novel |

---

## 4. Updated Reference List (New Citations)

52. Kim J, Woo J, Park JY, Kim KJ, Kim D. Deep learning for NAD/NADP cofactor prediction and engineering using transformer attention analysis in enzymes. Metab Eng. 2025;87:86-94. doi:10.1016/j.ymben.2024.11.007

53. Deep learning and generative artificial intelligence methods in enzyme and cell engineering. Curr Opin Biotechnol. 2026 (Chemical Biotechnology collection). doi:10.1016/j.copbio.2025.103273

54. Machine Learning-Driven Enzyme Mining: Opportunities, Challenges, and Future Perspectives. ACS Catal. 2026;16(1):12-30. doi:10.1021/acscatal.5c04814

55. Cui H, Meng S. From machine learning to multimodal models: The AI revolution in enzyme engineering. BioDesign Research. 2025;8:100044. doi:10.1016/j.bidere.2025.100044

56. Palsson BO, Lee SY, Kim GB. Approaches for accelerating microbial gene function discovery using artificial intelligence. Nat Microbiol. 2026;11(2):350-358. doi:10.1038/s41564-025-02214-1

57. Machine learning in predictive biocatalysis: A comparative review of methods and applications. Biotechnol Bioeng. 2025. doi:10.1016/S0734-9750(25)00184-3

58. Advances in Machine Learning Models for Predicting Enzyme Kinetic Parameters. J Chem Inf Model. 2026. doi:10.1021/acs.jcim.5c02428

---

*End of March 2026 addendum. This document supplements `literature_review_2024_2026.md` and `mechanism_cofactor_innovations.md`.*
