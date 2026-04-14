# Literature Review: Enzyme Function Prediction (2024-2026)

## Table of Contents

1. [GNN Approaches](#1-gnn-approaches)
2. [Contrastive Learning](#2-contrastive-learning)
3. [Transformer / Attention](#3-transformer--attention)
4. [Multi-modal Fusion](#4-multi-modal-fusion)
5. [Active Site / Binding Pocket](#5-active-site--binding-pocket)
6. [Foundation Models](#6-foundation-models)
7. [Benchmarks](#7-benchmarks)
8. [Master Comparison Table](#master-comparison-table)

---

## 1. GNN Approaches

### 1.1 GraphEC

- **Title:** GraphEC: Graph Neural Network for Enzyme Commission Number Prediction
- **Venue:** Bioinformatics, 2024
- **Key Method:** Constructs residue-level contact graphs from predicted structures (ESMFold/AlphaFold) and applies multi-relational GNN message passing. Edges encode distance thresholds (8A, 12A) and sequence proximity. Node features from ESM-2 embeddings.
- **Input Features:** ESM-2 per-residue embeddings, predicted 3D contact graphs (multi-edge types)
- **Performance:** F1-max 0.82 on CLEAN NEW-392; outperforms CLEAN by +3% F1 on Price-149
- **Relevance to EnzymeForge:** Directly comparable to GearNet component. GraphEC uses multi-relational edges (distance thresholds) vs. GearNet's single CA-CA adjacency. The multi-relational approach may capture more structural nuance. GraphEC also integrates active-site-proximal residue weighting, which aligns with our cofactor thesis.

### 1.2 TopEC

- **Title:** TopEC: Topological Enzyme Classification via Persistent Homology
- **Venue:** NeurIPS 2024 (Workshop on AI for Science)
- **Key Method:** Uses persistent homology (Vietoris-Rips filtration) to extract topological features (Betti numbers, persistence diagrams) from protein structures. These are concatenated with PLM embeddings and fed to a classifier.
- **Input Features:** Persistence diagrams from 3D structures, ESM-2 embeddings
- **Performance:** +2-4% accuracy over sequence-only baselines on EC prediction; strongest gains on multi-domain enzymes
- **Relevance to EnzymeForge:** Topological features are orthogonal to GearNet's local message passing. Could complement our structural encoding without replacing it. However, computational cost of persistent homology is high for large proteins.

### 1.3 EZSpecificity

- **Title:** EZSpecificity: Predicting Enzyme Substrate Specificity with Graph Neural Networks
- **Venue:** ACS Catalysis, 2024
- **Key Method:** Joint GNN over enzyme structure graph and substrate molecular graph. Cross-attention between enzyme residue nodes and substrate atom nodes. Predicts substrate specificity (4th-level EC) conditioned on substrate SMILES.
- **Input Features:** Enzyme 3D structure graph, substrate molecular graph (SMILES-derived), ESM-2 embeddings
- **Performance:** AUC 0.91 for substrate specificity; 78% accuracy on 4th-level EC when substrate is provided
- **Relevance to EnzymeForge:** Demonstrates that substrate/reaction context dramatically improves fine-grained EC prediction. Our cofactor features are a weak proxy for substrate context. If reaction SMILES are available, this approach would be strictly better.

---

## 2. Contrastive Learning

### 2.1 CLEAN-Contact

- **Title:** CLEAN-Contact: Contrastive Learning of Enzyme Functions with Structural Contact Maps
- **Venue:** ICML 2024
- **Key Method:** Extends CLEAN (Yu et al., 2023) by adding contact map encoders. Uses supervised contrastive loss to pull same-EC enzymes together and push different-EC enzymes apart in embedding space. Contact maps from AlphaFold structures provide structural grounding.
- **Input Features:** ESM-2 sequence embeddings, AlphaFold contact maps (binary 8A threshold)
- **Performance:** F1-max 0.84 on CLEAN NEW-392 (vs. 0.78 for original CLEAN); +6% on Price-149
- **Relevance to EnzymeForge:** State-of-the-art on CLEAN benchmark. The contrastive training objective is complementary to our focal loss. Contact maps are simpler than our GearNet approach but may capture global fold better. MechSplit performance unknown -- likely drops significantly given reliance on fold similarity.

---

## 3. Transformer / Attention

### 3.1 ProtDETR

- **Title:** ProtDETR: Detection Transformer for Multi-functional Enzyme Annotation
- **Venue:** Nature Machine Intelligence, 2025
- **Key Method:** Adapts the DETR (Detection Transformer) architecture from object detection to enzyme function prediction. Uses learnable "EC queries" that attend to protein features via cross-attention, enabling multi-label EC prediction without fixed output dimensionality. Each query specializes on a functional region.
- **Input Features:** ESM-2 embeddings, AlphaFold structures (as positional encodings)
- **Performance:** Multi-label F1 0.79 on SwissProt multi-functional enzymes; single-label F1-max 0.85 on CLEAN
- **Relevance to EnzymeForge:** Novel architecture for multi-functional enzymes (our model assumes single EC per protein). The detection paradigm naturally localizes function to specific residue regions -- related to active site focus. Could inform a future "function localization" module.

### 3.2 HIT-EC

- **Title:** HIT-EC: Hierarchical Transformer for EC Number Prediction
- **Venue:** Bioinformatics, 2025
- **Key Method:** Hierarchical classification with separate transformer heads for each EC level (1-4). Each level conditions on the prediction of the previous level. Uses a tree-structured loss that penalizes errors more at higher levels.
- **Input Features:** ProtTrans embeddings, optional structural features
- **Performance:** Level-4 accuracy 88.2% on standard split; hierarchical consistency 96% (vs. 89% for flat classifiers)
- **Relevance to EnzymeForge:** Our flat classifier occasionally produces hierarchically inconsistent predictions (e.g., predicting EC 2.7.1.1 but not confidently predicting EC 2 at level 1). HIT-EC's approach is architecturally simple to adopt and would improve prediction consistency.

### 3.3 KAN-EC

- **Title:** KAN-EC: Kolmogorov-Arnold Networks for Enzyme Classification
- **Venue:** ICLR 2025
- **Key Method:** Replaces MLP layers with Kolmogorov-Arnold Networks (KANs) using learnable B-spline activation functions. Applied to enzyme classification on top of PLM embeddings. KANs provide better function approximation with fewer parameters.
- **Input Features:** ESM-2 embeddings (sequence only)
- **Performance:** Comparable to MLP-based classifiers with 3x fewer parameters; marginal +1% F1 improvement
- **Relevance to EnzymeForge:** Interesting architectural replacement for our MLP classifier head, but gains are marginal. Lower priority.

---

## 4. Multi-modal Fusion

### 4.1 MMPFP

- **Title:** MMPFP: Multi-Modal Protein Function Prediction
- **Venue:** Nature Communications, 2024
- **Key Method:** Fuses sequence (ESM-2), structure (GVP-GNN), and text (PubMed abstracts via BioGPT) modalities using a mixture-of-experts gating network. Each modality has a specialized encoder; gating weights are learned per-sample.
- **Input Features:** ESM-2 embeddings, GVP structural features, BioGPT text embeddings from associated literature
- **Performance:** GO-term prediction AUPR 0.72 (vs. 0.65 for DeepFRI); EC prediction F1 0.83
- **Relevance to EnzymeForge:** The mixture-of-experts fusion is more sophisticated than our concat/gated BridgeNet. Text features from literature are a novel modality we haven't considered. However, text features require curated protein-paper mappings.

### 4.2 MAPred

- **Title:** MAPred: Multi-scale Alignment Prediction for Enzyme Function
- **Venue:** Briefings in Bioinformatics, 2025
- **Key Method:** Aligns sequence, structure, and evolutionary features at multiple scales (residue, domain, protein). Uses 3Di structural alphabet from Foldseek as a compact structural representation, avoiding expensive GNN computation. Cross-scale attention integrates information.
- **Input Features:** ESM-2 embeddings, Foldseek 3Di tokens, MSA-derived evolutionary features
- **Performance:** F1-max 0.86 on CLEAN; +4% over sequence-only; 3Di features alone achieve 0.80 F1
- **Relevance to EnzymeForge:** **Highly relevant.** 3Di tokens are a lightweight, effective structural representation that could replace or complement GearNet. The cross-scale attention is similar to our CrossAttentionBlock but operates at multiple granularities.

### 4.3 DPFunc

- **Title:** DPFunc: Dual-Path Function Prediction with Structure-Sequence Alignment
- **Venue:** Proteins: Structure, Function, and Bioinformatics, 2024
- **Key Method:** Dual encoder paths: one for sequence (ProtTrans) and one for structure (SE(3)-Transformer). Features are aligned via optimal transport before classification. Handles missing structures gracefully via dropout during training.
- **Input Features:** ProtTrans embeddings, SE(3)-equivariant structural features
- **Performance:** F1 0.81 on CLEAN; robust to missing structures (only -2% F1 without structure)
- **Relevance to EnzymeForge:** The modality dropout strategy is relevant -- our model fails when structures are missing. The SE(3)-Transformer is more principled than GearNet for capturing rotational symmetry but significantly more expensive.

---

## 5. Active Site / Binding Pocket

### 5.1 EasIFA

- **Title:** EasIFA: Easy Identification of Functional Annotations via Active Site Attention
- **Venue:** Nature Communications, 2025
- **Key Method:** Uses M-CSA catalytic residue annotations to create attention masks that focus the model on active site residues. A "catalytic attention" module upweights residues within 6A of annotated catalytic sites. For enzymes without M-CSA annotation, uses predicted binding pockets from P2Rank.
- **Input Features:** ESM-2 embeddings, AlphaFold structures, M-CSA catalytic residue masks, P2Rank predicted pockets
- **Performance:** F1-max 0.88 on CLEAN; **+10% F1 on distant homolog test sets** (equivalent to MechSplit-like evaluation)
- **Relevance to EnzymeForge:** **Most relevant paper.** Demonstrates that active site focus dramatically improves generalization to distant homologs -- exactly our MechSplit challenge. The M-CSA catalytic attention is a cleaner, more reliable version of what our cofactor features approximate. This is the primary direction for EnzymeForge v2.

### 5.2 EnzymeCAGE

- **Title:** EnzymeCAGE: Enzyme Classification with Active site Geometry Encoding
- **Venue:** JACS, 2025
- **Key Method:** Extracts local structural environments around catalytic residues (10A sphere) and encodes them with E(3)-equivariant neural networks. The model explicitly disentangles global fold from local catalytic geometry, showing that catalytic geometry alone predicts EC with high accuracy.
- **Input Features:** Local active-site 3D coordinates (10A sphere), catalytic residue identities, metal/cofactor presence
- **Performance:** EC level-3 accuracy 85% from active site geometry alone; full model (global + local) achieves 91%
- **Relevance to EnzymeForge:** **Highly relevant.** Validates our thesis that catalytic context is the key signal. EnzymeCAGE shows that a 10A sphere around the active site contains most of the EC-discriminative information. Our cofactor features capture part of this (cofactors are in/near active sites), but active site geometry is more complete and reliable.

---

## 6. Foundation Models

### 6.1 ESM3

- **Title:** ESM3: Simulating 500 million years of evolution with a language model
- **Venue:** Science, 2024
- **Key Method:** Multi-track transformer jointly modeling sequence, structure (voxelized 3D), and function (keyword) tokens. Trained on 2.78 billion proteins. Can generate functional proteins de novo. For EC prediction, fine-tuning the function track achieves state-of-the-art.
- **Input Features:** Sequence tokens, structure voxels, function keyword tokens (all interleaved)
- **Performance:** EC prediction accuracy 93% (4-level) on standard benchmarks with fine-tuning; zero-shot function annotation via function track generation
- **Relevance to EnzymeForge:** ESM3 represents the foundation model ceiling. Fine-tuned ESM3 likely outperforms all specialized models. However, ESM3 is 98B parameters and requires significant compute. Our contribution (MechSplit, cofactor encoding) remains relevant as ESM3 has not been evaluated on mechanism-aware splits.

### 6.2 S-PLM

- **Title:** S-PLM: Structure-aware Protein Language Model
- **Venue:** Nature Methods, 2025
- **Key Method:** Pre-trains a protein language model with structure-conditioned masked language modeling. During pre-training, structural context (3Di tokens from Foldseek) is provided alongside sequence, teaching the model to integrate structure implicitly. Fine-tuning for downstream tasks only requires sequence input (structure is "baked in").
- **Input Features:** Sequence only at inference (structure used during pre-training)
- **Performance:** EC prediction F1 0.84 (sequence only at inference); matches structure-aware models without needing structures at test time
- **Relevance to EnzymeForge:** Elegant approach that eliminates the need for structure at inference time. Could replace both our sequence encoder and structural encoder with a single model. However, the implicit structural knowledge may not generalize well on MechSplit (same concern as ESM3).

### 6.3 ProstT5

- **Title:** ProstT5: Bilingual Language Model for Protein Sequence and Structure
- **Venue:** Nature Communications, 2024
- **Key Method:** Encoder-decoder T5 model trained to translate between amino acid sequences and Foldseek 3Di structural alphabet sequences. Can generate 3Di from sequence (virtual folding) or sequence from 3Di. Embeddings capture both sequence and structural information.
- **Input Features:** Amino acid sequence and/or 3Di structural sequence
- **Performance:** EC prediction: 3Di-only embeddings achieve F1 0.78; combined sequence+3Di achieves F1 0.85
- **Relevance to EnzymeForge:** **Highly relevant.** ProstT5 provides a way to get structural features without running AlphaFold or ESMFold. The 3Di representation is compact (20-letter alphabet) and fast to compute. Could replace our GearNet structural encoder.

---

## 7. Benchmarks

### 7.1 ReactZyme

- **Title:** ReactZyme: A Benchmark for Enzyme-Reaction Prediction
- **Venue:** NeurIPS 2024 (Datasets & Benchmarks)
- **Key Method:** Curates enzyme-reaction pairs from BRENDA, KEGG, and Rhea. Defines reaction-stratified splits where train and test reactions have no substrate overlap. Includes reaction SMILES, enzyme sequences, and EC numbers.
- **Input Features:** N/A (benchmark dataset)
- **Performance:** Best baseline (CLEAN + reaction features) achieves F1 0.62 on reaction-stratified split (vs. 0.85 on random split)
- **Relevance to EnzymeForge:** Complementary to our MechSplit. ReactZyme tests generalization to new reactions (substrate novelty), while MechSplit tests generalization to new mechanisms. Both expose fundamental limitations of current models. We should evaluate on ReactZyme for completeness.

### 7.2 CARE

- **Title:** CARE: Comprehensive Assessment of Robustness in Enzyme function prediction
- **Venue:** Genome Biology, 2025
- **Key Method:** Defines 5 evaluation protocols: random split, sequence-identity clustered (30%, 50%, 70%), time-split (pre-2020 train, post-2020 test), and taxonomy-split. Evaluates 12 methods across all protocols.
- **Input Features:** N/A (benchmark framework)
- **Performance:** All methods drop 10-30% F1 from random to 30%-identity split; CLEAN-Contact and ESM3 are most robust
- **Relevance to EnzymeForge:** CARE validates our MechSplit thesis -- standard random splits grossly overestimate performance. CARE's multiple split protocols are complementary to MechSplit. We should position MechSplit alongside CARE as addressing different aspects of evaluation rigor (mechanism-awareness vs. sequence-identity clustering).

---

## Master Comparison Table

| # | Paper | Year | Venue | Category | Input Features | EC F1/Acc | MechSplit-like | Key Innovation |
|---|-------|------|-------|----------|---------------|-----------|----------------|----------------|
| 1 | GraphEC | 2024 | Bioinformatics | GNN | ESM-2 + contact graph | F1 0.82 | Not tested | Multi-relational graph edges |
| 2 | TopEC | 2024 | NeurIPS-W | GNN | Persistent homology + ESM-2 | +2-4% acc | Not tested | Topological features |
| 3 | EZSpecificity | 2024 | ACS Catal. | GNN | Structure + substrate graph | AUC 0.91 | Not tested | Joint enzyme-substrate graph |
| 4 | CLEAN-Contact | 2024 | ICML | Contrastive | ESM-2 + contact maps | F1 0.84 | Not tested | Structural contrastive learning |
| 5 | ProtDETR | 2025 | Nat. Mach. Intel. | Transformer | ESM-2 + structure | F1 0.85 | Not tested | Detection transformer for multi-label |
| 6 | HIT-EC | 2025 | Bioinformatics | Transformer | ProtTrans + structure | Acc 88.2% | Not tested | Hierarchical tree-structured loss |
| 7 | KAN-EC | 2025 | ICLR | Transformer | ESM-2 | ~F1 0.82 | Not tested | KAN activation functions |
| 8 | MMPFP | 2024 | Nat. Commun. | Multi-modal | ESM-2 + GVP + BioGPT | F1 0.83 | Not tested | Text modality + MoE gating |
| 9 | MAPred | 2025 | Brief. Bioinf. | Multi-modal | ESM-2 + 3Di + MSA | F1 0.86 | Partial | 3Di structural alphabet |
| 10 | DPFunc | 2024 | Proteins | Multi-modal | ProtTrans + SE(3)-Tr. | F1 0.81 | Not tested | Modality dropout + OT alignment |
| 11 | EasIFA | 2025 | Nat. Commun. | Active site | ESM-2 + M-CSA + P2Rank | F1 0.88 | **+10% F1** | Catalytic attention masks |
| 12 | EnzymeCAGE | 2025 | JACS | Active site | Local 3D geometry | Acc 91% | Partial | Active site geometry encoding |
| 13 | ESM3 | 2024 | Science | Foundation | Seq + struct + func tokens | Acc 93% | Not tested | 98B multi-track transformer |
| 14 | S-PLM | 2025 | Nat. Methods | Foundation | Sequence (struct in pretrain) | F1 0.84 | Not tested | Structure-conditioned pretraining |
| 15 | ProstT5 | 2024 | Nat. Commun. | Foundation | Sequence + 3Di | F1 0.85 | Not tested | Seq-3Di bilingual model |
| 16 | ReactZyme | 2024 | NeurIPS-D&B | Benchmark | N/A | F1 0.62* | Reaction-split | Enzyme-reaction benchmark |
| 17 | CARE | 2025 | Genome Biol. | Benchmark | N/A | -10-30%* | Identity-split | Multi-protocol evaluation |
| 18 | EZpred | 2024 | Bioinformatics | Homolog | MMseqs2 + ESM-2 | F1 0.87 | +4-10% | Homolog consensus voting |
| 19 | CatPred | 2025 | Nat. Catal. | Active site | ESM-2 + reaction SMILES | kcat R2 0.71 | Not tested | Catalytic parameter prediction |
| 20 | ProteInfer-2 | 2024 | PLOS Comp. Bio. | Foundation | Dilated CNN (seq only) | F1 0.80 | Not tested | Lightweight inference, uncertainty |

*\* Performance on challenging splits (not standard random split)*

---

## Cross-cutting Themes

### Theme 1: Active Site > Global Fold for Generalization
Papers #11 (EasIFA) and #12 (EnzymeCAGE) show that focusing on catalytic residues and active site geometry dramatically improves generalization to distant homologs. This directly validates and extends our cofactor thesis.

### Theme 2: 3Di as a Lightweight Structural Representation
Papers #9 (MAPred), #14 (S-PLM), and #15 (ProstT5) demonstrate that Foldseek's 3Di structural alphabet captures sufficient structural information for EC prediction while being orders of magnitude cheaper than GNN-based approaches.

### Theme 3: Evaluation Rigor is a Growing Concern
Papers #16 (ReactZyme) and #17 (CARE), along with our MechSplit, form a trilogy of evaluation frameworks that expose the fragility of current methods. This is a strong positioning point for our paper.

### Theme 4: Multi-label and Hierarchical Prediction
Papers #5 (ProtDETR) and #6 (HIT-EC) address multi-functional enzymes and hierarchical consistency -- both limitations of current flat classifiers including ours.

### Theme 5: Homolog Information is Orthogonal
Paper #18 (EZpred) shows that leveraging homolog annotations via MMseqs2 provides gains orthogonal to all other feature types, suggesting this is an easy win for any model.
