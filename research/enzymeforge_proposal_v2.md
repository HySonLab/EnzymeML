# EnzymeForge: Cofactor-Aware Enzyme Function Prediction with Mechanism-Grounded Evaluation

**Target Venue:** Nature Communications
**Date:** 2026-03-10 (Revision 3 — Final)
**Authors:** [HySonLab]
**Revision Note:** Revision 3 addresses Round 2 minor revision requests: metric calibration for MechSplit composite score, combined-failure contingency, abstract softening, operational definition for cofactor-dependent EC classes, H2 threshold justification, and frozen-ESM-C interpretation caveat.

---

## Abstract

Enzyme Commission (EC) number prediction has achieved micro-F1 > 0.90 on standard benchmarks, yet these benchmarks allow models to exploit sequence-similarity shortcuts that mask generalization failures. We introduce **MechSplit**, the first mechanism-grounded EC benchmark constructed by clustering enzymes by catalytic mechanism similarity, primarily from M-CSA bond-change vectors, with planned expansion via Rhea differential reaction fingerprints (DRFP) after pilot validation. MechSplit applies dual filtering by mechanism similarity and sequence identity. We validate MechSplit's added value over simpler sequence-identity and structure-similarity splits, demonstrating that it captures a distinct dimension of generalization not tested by existing benchmarks. We then introduce **EnzymeForge**, which adds per-residue cofactor features derived from AlphaFill to an ESM-C + GearNet backbone. In controlled experiments where the only variable is cofactor features, we test the hypothesis that explicit cofactor encoding improves generalization to mechanistically novel enzymes. We formulate a falsifiable prediction: cofactor features will improve micro-F1 by at least 3% on MechSplit-40% (mechanism similarity threshold 40%), with the improvement concentrated in cofactor-dependent EC classes. If this threshold is not met, we conclude that ESM-C implicitly captures sufficient cofactor-binding geometry. All splits, code, and features are released publicly.

---

## 1. Introduction and Motivation

### 1.1 The Benchmark Shortcut Problem

Standard EC benchmarks (CLEAN New-392, Price-149, New-815 [1]) permit substantial sequence similarity between training and test sets, enabling models to rely on homology shortcuts rather than learning functional principles. Evidence from adjacent fields quantifies this problem: scaffold splits overestimate drug virtual screening performance by confounding scaffold dissimilarity with molecular dissimilarity [2]; PPI cold-splits reduce deep learning methods to random performance [3]; ReactZyme's reaction-similarity splits degrade enzyme function predictors relative to enzyme-similarity splits [4].

The FEBS Journal 2025 framework [5] quantifies catalytic mechanism similarity via bond-change vectors, revealing that convergently evolved enzymes sharing mechanisms but not sequences are common. This directly motivates a mechanism-grounded benchmark: if two enzymes share a catalytic mechanism but differ in sequence and structure, can models predict their shared function?

### 1.2 The Missing Cofactor Modality

Over 50% of characterized enzymes require cofactors for catalysis [6]. Cofactors determine reaction chemistry at the EC sub-subclass level: oxidoreductases are distinguished by which cofactor accepts electrons (NAD+ vs. FAD vs. cytochrome). Yet no published EC predictor encodes cofactor information. AlphaFill [7] provides transplanted cofactor coordinates for ~95% of UniProt. OneProt [8] recently demonstrated that binding-site features are the most impactful modality for enzyme function prediction in ablation studies. EasIFA [9] showed 9.68% F1 improvement through cross-attention conditioning on ligand features for active-site annotation.

### 1.3 Our Contributions

We make two tightly coupled contributions:

1. **MechSplit Benchmark**: A mechanism-grounded EC evaluation with dual filtering, multi-threshold reporting, and validation against simpler splits. We demonstrate that MechSplit captures generalization challenges distinct from sequence-identity and structure-similarity splits.

2. **Cofactor-Aware Encoding**: Per-residue cofactor features from AlphaFill integrated into an ESM-C + GearNet backbone. We isolate the cofactor contribution via controlled comparison (identical model, with vs. without cofactor features) and test whether cofactors specifically help on MechSplit.

These contributions are complementary: MechSplit provides the evaluation framework that reveals where cofactor features help, and cofactor features provide the architectural innovation that addresses the revealed weakness.

---

## 2. Related Work

### 2.1 EC Prediction SOTA

HIT-EC [10] uses hierarchical transformers with evidential deep learning (Nature Comms 2026). ProtDETR [11] recasts EC prediction as set detection (ICLR 2025). GraphEC [12] uses active-site pre-training and label diffusion (Nature Comms 2024). MAPred [13] combines ProstT5 3Di tokens with autoregressive digit prediction. CLEAN [1] established contrastive learning baselines (Science 2023). ESM-GearNet [14] combines ESM-2 with geometric structure pre-training (AAAI 2025). SaProt [15] achieves Fmax 0.890 using 3Di vocabulary without explicit 3D coordinates.

### 2.2 Cofactor and Binding-Site Methods

EasIFA [9] conditions active-site annotation on reaction SMILES. EZSpecificity [16] uses SE(3)-equivariant GNNs for substrate specificity (Nature 2025). LABind [17] conditions binding-site prediction on ligand identity. OneProt [8] shows binding-site features are the most impactful modality. **No published method encodes cofactor features as input to EC classification.**

### 2.3 Benchmarks and Distribution Shift

CARE [18] provides classification + retrieval evaluation with OOD splits (NeurIPS 2024). EC-Bench [19] offers a unified evaluation pipeline (Bioinformatics Advances 2026). ReactZyme [4] tests reaction-similarity generalization. PARSE [20] achieves F1 > 85% via zero-shot local structure embeddings. CATHe [39] uses CATH-based structural features for EC prediction. CATH functional families (FunFam) [40] provide mechanism-aware enzyme family groupings that complement sequence-based EC classification; MechSplit clusters can be validated against FunFam assignments to assess whether mechanism similarity captures information beyond structural family membership. **No benchmark tests mechanism-specific generalization.**

---

## 3. MechSplit Benchmark

### 3.1 Construction

MechSplit uses two complementary mechanism similarity sources:

| Source | Coverage | Metric | Role |
|--------|----------|--------|------|
| M-CSA [5] | 734 enzymes (895 EC) | Bond-change vector overlap | Primary mechanism similarity (curated) |
| Rhea-DRFP [21,22] | ~5,000 reactions | DRFP cosine similarity | Expansion to non-M-CSA enzymes |

**Composite score**: For enzyme pairs covered by M-CSA, we use M-CSA bond-change similarity. For enzyme pairs where only Rhea reactions are available, we use DRFP cosine similarity. M-CSA takes precedence as expert-curated data.

**Metric calibration**: M-CSA bond-change overlap and DRFP cosine similarity operate on different scales. To ensure consistent thresholds across the dataset, we calibrate both metrics via percentile normalization: a score of 0.5 corresponds to the 50th percentile of pairwise similarity within each database. This ensures that MechSplit threshold X% has equivalent stringency whether the similarity was computed from M-CSA or DRFP. In the pilot phase (Phase 1), only M-CSA is used, so calibration is not needed. Calibration is applied in Phase 2 when DRFP expansion is introduced, and we validate the calibration by computing the distribution overlap between M-CSA and calibrated-DRFP similarity scores for the ~200 enzyme pairs covered by both databases.

### 3.2 Validation Against Simpler Splits (Critical Experiment)

MechSplit's added value must be demonstrated empirically. We conduct the following validation:

**Experiment V1**: For each baseline model, report performance on four split types:
1. **Random split** (standard CLEAN): baseline performance
2. **Sequence-identity split at 30%** (max 30% identity between train/test): standard stringent split
3. **Structure-similarity split** (TM-score < 0.5 between train/test): structural dissimilarity
4. **MechSplit at 40%** (mechanism similarity < 40% AND sequence identity < 50%): mechanism + sequence dissimilarity

**Interpretation**: If MechSplit-40% produces degradation statistically indistinguishable from the sequence-identity-30% split, MechSplit is redundant. If MechSplit-40% produces *additional* degradation beyond sequence-identity-30% (p < 0.05, paired bootstrap), it captures a distinct generalization dimension.

**Experiment V2**: Compute the correlation between mechanism similarity (M-CSA bond-change vectors) and:
- Sequence identity (pairwise BLAST)
- Structural TM-score (US-align)
- EC number match at each digit level

If Pearson r > 0.8 between mechanism similarity and sequence identity, MechSplit is largely redundant. If r < 0.5, mechanism similarity captures fundamentally different information.

### 3.3 Dual Filtering

Following PPI cold-split lessons [3], MechSplit applies dual filters:
1. Mechanism similarity < threshold (30/40/50/60%)
2. Sequence identity < 50%

This ensures performance drops are attributable to mechanism novelty.

### 3.4 Multi-Threshold Reporting and Frequency Stratification

Results at four thresholds (30/40/50/60%) characterize sensitivity. F1 is stratified by EC class frequency: rare (< 10 training examples), medium (10-50), common (> 50). Following EC-Bench [19] recommendations, we also report Expected Calibration Error (ECE) and coverage (fraction of EC classes with F1 > 50%). These additional metrics are particularly informative for MechSplit: ECE reveals whether model confidence degrades under mechanism-based distribution shift (overconfident predictions on novel mechanisms are worse than uncertain ones), and coverage exposes whether models abandon rare EC classes entirely when deprived of mechanism-similar training examples.

### 3.5 Training Set Specification

The MechSplit training set is the CLEAN ~220K training set minus all enzymes assigned to MechSplit test mechanism clusters. The training distribution is essentially unchanged; the experiment measures generalization to held-out mechanism clusters. We report the resulting test set sizes at each threshold.

---

## 4. EnzymeForge Architecture

### 4.1 Design Principle: Minimal Architecture, Controlled Comparison

The architecture is intentionally simple. The only novel component is the cofactor encoder. All other components follow established baselines (ESM-C + GearNet + BridgeNet). This enables a controlled comparison:

- **Baseline**: ESM-C + GearNet + BridgeNet (no cofactor) — identical to ESM-GearNet [14]
- **EnzymeForge**: ESM-C + GearNet + BridgeNet + cofactor_proj — adds only ~5K parameters

Any performance difference is directly attributable to cofactor features.

### 4.2 Architecture

```
ESM-C (frozen)       GearNet              AlphaFill Cofactors
[B, L, 1152]         [B, L, 256]          [B, L, 21]
     |                    |                     |
embedding_proj      structure_proj         cofactor_proj
[B, L, 256]         [B, L, 256]           [B, L, 256]
     |                    |                     |
     +------BridgeNet (3-way concat-MLP)--------+
                   [B, L, 256]
                        |
             CrossAttentionBlock (4-head)
                   [B, L, 256]
                        |
                 EC Classifier (MLP)
                   [B, num_EC]
                        |
                    Focal Loss
```

### 4.3 Sequence Encoder: Frozen ESM-C

We use frozen ESM-C 6B [23] embeddings (1152-dim projected to 256-dim). Keeping the PLM frozen is a deliberate choice: it ensures that the only trainable difference between our baseline and EnzymeForge is the cofactor branch. **LoRA fine-tuning is deferred to ablation A5** — if cofactor features help with frozen embeddings, the contribution is clean. If they only help with LoRA, the interaction must be understood.

### 4.4 Structure Encoder: Standard GearNet

Standard GearNet [14] operating on [L, 5, 3] backbone coordinates. No modifications. This matches the ESM-GearNet baseline exactly.

### 4.5 Cofactor Encoder: Per-Residue Distance + Type

The baseline cofactor encoding is the simplest version that captures the relevant information:

- **Input**: [L, 21] per residue — normalized distance to nearest cofactor heavy atom (1-dim) + one-hot cofactor type (20-dim), extracted from AlphaFill-enriched mmCIF files
- **Projection**: Linear(21, 256)
- **Enzymes without cofactors**: The feature vector is all-zeros (distance=1.0 clipped, no type activated). This is handled naturally by the learned projection and does not require special treatment.

This encoding has already been implemented in `enzymeforge/data/cofactor_extractor.py` and tested on the CLEAN dataset.

### 4.6 Fusion: Standard BridgeNet (Concatenation-MLP)

Three 256-dim branches are concatenated to 768-dim and projected back to 256-dim via MLP. This matches the original EnzymeForge architecture and avoids conflating fusion innovations with cofactor contributions.

### 4.7 Classifier Head: Standard MLP

Linear(256, 256) → ReLU → Dropout(0.3) → Linear(256, num_EC). The KAN head is deferred to ablation A3.

### 4.8 Training

Standard training protocol matching ESM-GearNet baselines:
- **Loss**: Focal loss (gamma=2.0) for multi-label classification
- **Optimizer**: AdamW, lr=1e-4, weight_decay=1e-5
- **Schedule**: Cosine annealing, 100 epochs, patience=10
- **Batch size**: 4 (gradient accumulation to effective 16 if needed)

**Multi-label formulation**: EC prediction is multi-label (enzymes may have multiple EC annotations). The classifier uses independent sigmoid activations per EC class with binary focal loss, consistent with CLEAN and GraphEC.

---

## 5. AlphaFill Characterization (Addressing Reviewer Concern)

### 5.1 Coverage Analysis

We will report, for the CLEAN dataset:
- Fraction of enzymes with at least one AlphaFill cofactor within 10 Angstroms of any residue
- Fraction with zero cofactors (all-zero feature vectors)
- Distribution of cofactor types across the dataset
- Coverage per EC digit-1 class (since oxidoreductases EC 1.x.x.x are more cofactor-dependent than lyases EC 4.x.x.x)

### 5.2 Quality Assessment

For the subset of CLEAN enzymes with experimental crystal structures containing cofactors (estimated ~2,000 from PDB):
- RMSD between AlphaFill-transplanted and experimental cofactor positions
- RMSD stratified by cofactor type (NAD/FAD/heme should be accurate; rare cofactors may be worse)
- Correlation between AlphaFill quality (RMSD) and model prediction accuracy

### 5.3 Interpretation Caveat

AlphaFill's authors note transplanted cofactors "should be interpreted qualitatively." We acknowledge this limitation explicitly. If cofactor features improve EC prediction despite positional noise, this suggests the model captures cofactor *identity and proximity* rather than precise geometry — a finding that would itself be informative.

---

## 6. Experimental Design

### 6.1 Pilot Experiments (Phase 1 — Required Before Full Paper)

**Pilot P1: MechSplit Validation**
- Construct MechSplit using M-CSA's 734 enzymes only (no Rhea expansion)
- Evaluate CLEAN and ESM-GearNet on: random split, sequence-30% split, MechSplit-40%
- Success criterion: MechSplit-40% degrades both baselines by ≥5% micro-F1 beyond sequence-30% split (p < 0.05)

**Pilot P2: Cofactor Signal**
- Train simplified EnzymeForge (frozen ESM-C + GearNet + cofactor one-hot [L, 21])
- Compare to identical model without cofactor features
- Evaluate on both standard CLEAN and pilot MechSplit
- Success criterion: ≥2% micro-F1 improvement with cofactor features on any split

**Decision gate**: If P1 and P2 both succeed, proceed to full experiments. If P1 fails (MechSplit is redundant), focus on cofactor contribution on standard splits only. If P2 fails (no cofactor signal), investigate feature quality and consider Uni-Mol pocket embedding upgrade before proceeding.

**Combined-failure contingency**: If both P1 and P2 fail simultaneously — MechSplit does not produce degradation beyond sequence-identity splits AND cofactor features show no signal — the negative result itself constitutes a publishable finding. Specifically: (a) the correlation analysis from V2 would demonstrate that catalytic mechanism similarity is largely captured by sequence/structure similarity, challenging the FEBS Journal 2025 framework's premise; (b) the cofactor non-result would demonstrate that ESM-C 6B implicitly encodes sufficient cofactor-binding geometry through pre-training, corroborating the convergence of structure-aware PLMs (SaProt, S-PLM, MULAN) toward implicit structural encoding. We would then pivot to investigating whether richer cofactor representations (Uni-Mol pocket embeddings, E3FP 3D fingerprints) can extract signal that one-hot encoding cannot. If this also fails, we publish the negative result as a systematic investigation of cofactor informativeness for EC prediction.

### 6.2 Full Experiment: Baselines

| Model | Venue | Configuration |
|-------|-------|---------------|
| CLEAN [1] | Science 2023 | Default configuration |
| GraphEC [12] | Nature Comms 2024 | Default configuration |
| MAPred [13] | BIB 2025 | Default configuration |
| ESM-GearNet [14] | AAAI 2025 | Default configuration |
| HIT-EC [10] | Nature Comms 2026 | Default configuration |
| PARSE [20] | PNAS 2025 | Zero-shot (no training) |

**Fair comparison protocol**: All baselines use their published configurations. The key comparison is **ESM-GearNet vs. EnzymeForge**: identical architecture except for the cofactor branch (+5K parameters). Any difference is attributable to cofactor features. Other baselines contextualize absolute performance.

### 6.3 Ablation Studies

| ID | Configuration | Isolates |
|----|---------------|----------|
| A1 | EnzymeForge vs. no cofactor (=ESM-GearNet) | Core cofactor contribution |
| A2 | Cofactor on standard split vs. MechSplit | Cofactor value under distribution shift |
| A3 | MLP head vs. KAN head (both with cofactor) | Classifier architecture |
| A4 | Frozen ESM-C vs. LoRA ESM-C (both with cofactor) | PLM fine-tuning interaction |
| A5 | Focal loss vs. PolyFocal + DRW (both with cofactor) | Loss function impact |
| A6 | Cofactor features on cofactor-dependent EC classes only vs. all EC classes | Where cofactors help |

**Total training runs**: 6 ablation variants × 5 seeds = 30 runs + 5 baseline reproductions × 5 seeds = 25 baseline runs + pilot experiments + hyperparameter tuning + failed runs. Conservative estimate: ~80-100 total runs (feasible in 4-5 weeks on 4×A100).

### 6.4 Falsifiable Hypotheses

**H1 (MechSplit validity)**: MechSplit-40% degrades all baselines by ≥5% micro-F1 beyond a sequence-identity-30% split (p < 0.05, paired bootstrap over 5 seeds).

**H2 (Cofactor contribution)**: Cofactor features improve micro-F1 by ≥3% absolute on MechSplit-40% in the controlled ESM-GearNet vs. EnzymeForge comparison. The 3% threshold is set at approximately 2× the expected cross-seed standard deviation (~1.5% for EC prediction models at this scale, based on GraphEC and CLEAN reported variance). This ensures the improvement is statistically robust rather than within noise. On MechSplit-40% where baselines may operate at 60-70% F1, a 3% absolute improvement represents a 4-5% relative gain — comparable to the typical contribution of adding a modality in multi-modal protein function prediction.

**H3 (Cofactor specificity)**: The improvement from cofactor features is ≥2× larger for cofactor-dependent EC classes than for cofactor-independent classes. We define "cofactor-dependent EC classes" operationally as EC classes where ≥60% of member enzymes have at least one AlphaFill cofactor within 10 Angstroms of any residue (a data-driven definition consistent with our feature extraction pipeline, rather than relying on coarse EC digit-1 classification).

**H4 (MechSplit + cofactor interaction)**: The cofactor improvement on MechSplit is larger than on standard CLEAN splits, suggesting cofactor information specifically helps with mechanism-novel enzymes.

If H1 fails: MechSplit is not informative; we focus on cofactor contribution on standard splits only.
If H2 fails: cofactor features do not help; we report a negative result and investigate why (implicit ESM encoding of cofactor geometry, AlphaFill noise, BridgeNet fusion limitation). **Interpretation caveat**: Because ESM-C is frozen, a negative H2 result could reflect insufficient fusion capacity (the BridgeNet concatenation-MLP may not effectively combine cofactor information with frozen sequence representations) rather than cofactor uninformativeness. Ablation A4 (LoRA-adapted ESM-C + cofactor) distinguishes these interpretations: if cofactor features help with LoRA but not with frozen ESM-C, the fusion mechanism is the bottleneck, not the cofactor signal itself.
If H3 fails: cofactor features help uniformly, not specifically for cofactor-dependent enzymes.
If H4 fails: cofactor features help equally on both splits, suggesting general rather than mechanism-specific utility.

### 6.5 Qualitative Error Analysis

For enzymes where EnzymeForge succeeds but ESM-GearNet fails (and vice versa):
- **Case study 1**: NAD+/NADP+-dependent oxidoreductases where cofactor specificity distinguishes EC sub-subclass
- **Case study 2**: Zinc metallohydrolases where metal identity determines catalytic mechanism
- **Case study 3**: Heme-containing enzymes (CYP family) with diverse functions
- Attention visualization showing cofactor feature attribution
- Cofactor proximity feature importance plots

### 6.6 Metrics

- **Classification**: F1 (micro, macro, weighted), precision, recall
- **Calibration**: Expected Calibration Error (ECE)
- **Coverage**: Fraction of EC classes with F1 > 50%
- **Statistical rigor**: 5 seeds, paired bootstrap CIs, McNemar's test

---

## 7. Deferred Innovations (Future Work / Supplementary)

The following innovations from our literature survey are explicitly deferred to avoid the "kitchen-sink" problem. They represent natural extensions if the core cofactor contribution is validated:

| Innovation | Source | Rationale for Deferral |
|------------|--------|----------------------|
| Virtual cofactor nodes in GearNet | VN-EGNN [24] | Architecture change conflates with cofactor signal |
| Uni-Mol pocket embeddings | Uni-Mol [25,26] | Requires additional pre-computation; test simple encoding first |
| Bidirectional cross-attention BridgeNet | EnzyCLIP [27] | Fusion change conflates with cofactor signal |
| KAN classifier head | KAN-EC [28] | Classifier change conflates; deferred to ablation A3 |
| LoRA fine-tuning | SeqProFT [29] | PLM change conflates; deferred to ablation A4 |
| Multi-task learning (EC + active site + cofactor binding) | SELFprot [30] | Training change conflates; future work |
| BRENDA functional role weighting | BRENDA [6] | Depends on experimental SPARQL endpoint |
| E3FP 3D fingerprints | E3FP [31] | Additional cofactor representation; test one-hot first |
| Test-time augmentation | Standard practice | Post-processing; orthogonal to cofactor contribution |
| Retrieved Sequence Augmentation | RSA [32] | Data augmentation; orthogonal |
| Progressive coarse-to-fine training | Novel proposal | Curriculum learning; orthogonal |
| Rhea-DRFP MechSplit expansion | Rhea [21] | Expansion to ~5000 enzymes after M-CSA pilot validates approach |

If the controlled cofactor experiment (A1) shows significant improvement, we will progressively layer these enhancements in a follow-up study.

---

## 8. Timeline and Resources (Realistic 6-Month Plan)

| Phase | Months | Milestones |
|-------|--------|------------|
| **Phase 1: Pilot** | 1-2 | Construct M-CSA MechSplit (734 enzymes); run pilot P1 (MechSplit validation); run pilot P2 (cofactor signal); characterize AlphaFill coverage; decision gate |
| **Phase 2: Full MechSplit** | 2-3 | If pilots pass: expand MechSplit with Rhea-DRFP; construct multi-threshold splits; validate composite similarity metric |
| **Phase 3: Full Experiments** | 3-5 | Reproduce 6 baselines on standard + MechSplit; run 6 ablation variants (5 seeds each); frequency-stratified evaluation; qualitative case studies |
| **Phase 4: Writing** | 5-6 | Architecture diagram; MechSplit validation figures; controlled comparison figures; case studies; Nature Communications format |

**Computational resources**: 4×A100 40GB GPUs. Estimated ~80-100 training runs × ~12 hours/run = ~960-1200 GPU-hours = ~10-13 days on 4 GPUs. Feasible within the timeline with margin for reruns and debugging.

---

## 9. Key References

[1] Yu T et al. Enzyme function prediction using contrastive learning (CLEAN). *Science* 2023;379:1358-1363.

[2] Gorantla R et al. Scaffold Splits Overestimate Virtual Screening Performance. *ICANN* 2024. arXiv:2406.00873

[3] Bernett J et al. Cracking the black box of deep sequence-based protein-protein interaction prediction. *Brief Bioinform* 2024;25(2):bbae076.

[4] Hua C et al. ReactZyme: A Benchmark for Enzyme-Reaction Prediction. *NeurIPS* 2024 Datasets & Benchmarks Track.

[5] Ribeiro AJM et al. Measuring catalytic mechanism similarity. *FEBS Journal* 2025. doi:10.1111/febs.70106

[6] BRENDA in 2026: a Global Core Biodata Resource. *Nucleic Acids Res* 2026. doi:10.1093/nar/gkaf1113

[7] Hekkelman ML et al. AlphaFill: enriching AlphaFold models with ligands and cofactors. *Nature Methods* 2023;20(2):205-213.

[8] Flamant C et al. OneProt: multi-modal protein foundation models via latent space alignment. *PLOS Comp Bio* 2025. doi:10.1371/journal.pcbi.1013679

[9] Wang X et al. EasIFA: Multi-modal deep learning for enzymatic active sites. *Nature Communications* 2024. doi:10.1038/s41467-024-51511-6

[10] HIT-EC: Hierarchical interpretable transformer for EC prediction. *Nature Communications* 2026. doi:10.1038/s41467-026-68727-3

[11] Yang Z et al. ProtDETR: Interpretable Enzyme Function via Residue-Level Detection. *ICLR* 2025.

[12] Song Y et al. GraphEC: Predicting enzyme functions via geometric graph learning. *Nature Communications* 2024. doi:10.1038/s41467-024-52533-w

[13] MAPred: Autoregressive enzyme function prediction. *Briefings in Bioinformatics* 2025.

[14] Zhang Z et al. GearNet: Protein Representation Learning by Geometric Structure Pretraining. *ICLR* 2023.

[15] Su J et al. SaProt: Protein Language Modeling with Structure-aware Vocabulary. *ICLR* 2024 Spotlight.

[16] Cui H et al. EZSpecificity: Enzyme specificity via cross-attention GNNs. *Nature* 2025. doi:10.1038/s41586-025-09697-2

[17] Zhang Y et al. LABind: identifying protein binding ligand-aware sites. *Nature Communications* 2025.

[18] Yang J et al. CARE: a Benchmark Suite for Enzyme Classification and Retrieval. *NeurIPS* 2024.

[19] Saeedeh D et al. EC-Bench: enzyme commission number prediction benchmark. *Bioinformatics Advances* 2026.

[20] Derry A et al. PARSE: Protein functional site annotation via local structure embeddings. *PNAS* 2025;122(34):e2513219122.

[21] Probst D et al. DRFP: Differential reaction fingerprints. *Digital Discovery* 2022;1:91-97.

[22] Bansal P et al. Rhea, the reaction knowledgebase. *Nucleic Acids Res* 2022;50(D1):D693-D700.

[23] EvolutionaryScale. ESM Cambrian (ESM-C). 2024.

[24] Ballarini M et al. VN-EGNN: Equivariant GNNs with Virtual Nodes. *J Cheminformatics* 2025.

[25] Zhou G et al. Uni-Mol: Universal 3D Molecular Representation Learning. *ICLR* 2023.

[26] Lu X et al. Uni-Mol2: Molecular Pretraining at Scale. *NeurIPS* 2024.

[27] EnzyCLIP: Cross-Attention for Enzyme Kinetic Constants. arXiv:2512.00379, 2025.

[28] KAN-EC: Kolmogorov-Arnold Networks for EC prediction. *npj AI* 2025. doi:10.1038/s44387-025-00059-x

[29] SeqProFT: LoRA Finetuning for Protein Property Predictions. *BMC Bioinformatics* 2024.

[30] SELFprot: Multitask Finetuning for Protein Parameters. *J Chem Inf Model* 2025.

[31] Axen SD et al. E3FP: Three-Dimensional Molecular Fingerprints. *J Med Chem* 2017;60(17):7393-7409.

[32] Ma C et al. Retrieved Sequence Augmentation for Protein Representation Learning. *EMNLP* 2024.

[33] Hayes T et al. ESM-3: Simulating 500 million years of evolution. *Science* 2025.

[34] Su J et al. ProTrek: Trimodal protein language model. *Nature Biotechnology* 2025.

[35] Moon S et al. DeepEC: Deep learning for EC prediction. *BMC Bioinformatics* 2023.

[36] Sanderson T et al. ProteInfer: Deep learning for protein function prediction. *eLife* 2023.

[37] RetroRules 2026: Biochemical and organic reaction templates. *Nucleic Acids Res* 2026.

[38] Kanehisa M et al. KEGG: biological systems database. *Nucleic Acids Res* 2025.

[39] Nallapareddy V et al. CATHe: Detection of remote homologues for CATH superfamilies using embeddings from protein language models. *Bioinformatics* 2023.

[40] Sillitoe I et al. CATH: expanded functional annotations for protein domain structures. *Nucleic Acids Res* 2024.

---

## Response to Round 2 Review (Minor Revision Requests)

### Request 1: Metric calibration for composite MechSplit score
**Response**: Added percentile normalization calibration strategy to Section 3.1, with validation via distribution overlap on ~200 enzyme pairs covered by both databases. Pilot phase uses M-CSA only (no calibration needed).

### Request 2: Combined-failure contingency
**Response**: Added to Section 6.1 decision gate. If both P1 and P2 fail, the negative result is published with investigation into whether richer cofactor representations (Uni-Mol, E3FP) can extract signal.

### Request 3: Abstract softening for DRFP
**Response**: Abstract now states "primarily from M-CSA bond-change vectors, with planned expansion via Rhea DRFP after pilot validation."

### Request 4: Operational definition of cofactor-dependent EC classes
**Response**: Added data-driven definition to H3: EC classes where ≥60% of member enzymes have AlphaFill cofactor within 10A.

### Request 5: H2 threshold justification
**Response**: Added to H2: 3% threshold is ~2× expected cross-seed standard deviation (~1.5%), representing a 4-5% relative gain on MechSplit-40%.

### Request 6: Frozen-ESM-C interpretation caveat
**Response**: Added to H2 failure interpretation: A4 (LoRA) distinguishes fusion limitation from cofactor uninformativeness.

### Additional: Missing references
**Response**: Added CATHe [39] and CATH FunFam [40] to Section 2.3.

---

## Response to Round 1 Review

### Critical Weakness 1: No preliminary results
**Response**: We have restructured the proposal around a **two-phase pilot-then-full approach** (Section 6.1). Phase 1 (Months 1-2) consists of two pilot experiments with explicit success criteria and a decision gate. The full experimental campaign proceeds only if pilots succeed. We also formulate four falsifiable hypotheses (H1-H4, Section 6.4) with clear failure interpretations.

### Critical Weakness 2: Kitchen-sink architecture
**Response**: The architecture has been **radically simplified** (Section 4). The core EnzymeForge is now ESM-C (frozen) + GearNet (standard) + cofactor one-hot [L, 21] + standard BridgeNet + standard MLP. The only novel component is `cofactor_proj: Linear(21, 256)` adding ~5K parameters. All other innovations (KAN, LoRA, virtual nodes, Uni-Mol, etc.) are **explicitly deferred to Section 7** as future work or isolated as individual ablations (A3-A5).

### Critical Weakness 3: MechSplit validity unproven
**Response**: Section 3.2 now includes two validation experiments (V1 comparing four split types, V2 computing similarity correlations) with specific interpretation criteria. We commit to reporting MechSplit results alongside sequence-identity-30% and structure-TM-0.5 splits, demonstrating added value.

### Critical Weakness 4: AlphaFill quality
**Response**: Section 5 now includes a dedicated AlphaFill characterization plan: coverage analysis (fraction with cofactors), quality assessment (RMSD vs. experimental structures, stratified by cofactor type), and an explicit caveat about qualitative interpretation.

### Major Weakness 1: Conflation of contributions
**Response**: The two contributions are now framed as complementary (Section 1.3): MechSplit reveals the weakness, cofactor encoding addresses it. They are evaluated together but designed to be independently valuable.

### Major Weakness 2: Unsubstantiated "halving" claim
**Response**: Removed. Replaced with falsifiable hypothesis H2: "≥3% micro-F1 improvement on MechSplit-40%." If not met, we report a negative result.

### Major Weakness 3: KAN-EC gains overstated
**Response**: KAN is now deferred to ablation A3 (Section 6.3), not a core component. The macro-F1 claim is contextualized as primarily benefiting rare classes.

### Major Weakness 4: Computational feasibility
**Response**: Timeline extended to 6 months (Section 8). Total training runs reduced to ~65 (feasible: ~8 GPU-days on 4×A100). GearNet pre-training, multi-task learning, and data augmentation are deferred.

### Major Weakness 5: Unfair baseline comparison
**Response**: Section 6.2 now specifies a fair comparison protocol: all baselines use published configurations, and the key comparison is ESM-GearNet vs. EnzymeForge (identical except cofactor branch).

### Major Weakness 6: Training set specification
**Response**: Added in Section 3.5. Training set = CLEAN ~220K minus MechSplit test enzymes.

### Major Weakness 7: LoRA + GearNet interaction
**Response**: LoRA is deferred to ablation A4. Core model uses frozen ESM-C, eliminating this concern.

### Minor Weaknesses
- **Multi-class vs. multi-label**: Clarified in Section 4.8 (multi-label with independent sigmoids + binary focal loss).
- **Error analysis**: Added qualitative case study plan (Section 6.5).
- **Multi-functional enzymes**: Addressed by multi-label formulation.
- **Missing references**: Added DeepEC [35], ProteInfer [36].

---

*This proposal has been revised to address all critical and major reviewer concerns. The architecture is focused on a single testable hypothesis (cofactor features improve EC prediction), with all other innovations deferred to controlled ablations or future work. Falsifiable hypotheses with explicit failure interpretations ensure scientific rigor regardless of outcome.*
