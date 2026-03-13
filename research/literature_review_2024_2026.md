# Literature Review: Cofactor-Aware Enzyme Function Prediction and Mechanism-Based Analysis (2024-2026)

**Prepared for:** EnzymeForge Project (HySonLab/EnzymeML)
**Date:** 2026-03-07
**Scope:** Methods published or posted 2024-2026 relevant to MechSplit benchmark construction,
cofactor-aware encoding, EC number prediction, and training strategy innovations.

---

## Executive Summary

The enzyme function prediction landscape has undergone rapid evolution since 2024. Four principal
themes emerge:

1. Enzyme-reaction and cofactor-aware modeling is becoming mainstream, driven by EasIFA, EZSpecificity,
   and ReactZyme, all of which encode substrate/cofactor identity alongside protein structure.
2. Hierarchical and residue-grounded EC prediction (HIT-EC, ProtDETR, MAPred, TopEC) has largely
   supplanted flat multi-label classifiers, exploiting the four-level EC hierarchy as an inductive bias.
3. Catalytic mechanism similarity is now quantifiable via the FEBS Journal 2025 framework and
   MechFind, creating the scientific foundation for a principled MechSplit benchmark.
4. Training-strategy innovations -- hierarchical contrastive loss (EnzHier), residue-level detection
   framing (ProtDETR), asymmetric focal variants (GOBoost), and label diffusion at test time
   (GraphEC, SPROF-GO) -- address the central challenge of EC-class imbalance.

---

## 1. Cofactor and Ligand-Aware Methods

### 1.1 AlphaFill: Current State and Downstream ML Usage

**Reference:** Hekkelman et al. (2022, Nature Methods). Scale validated: 12,029,789 transplants across
995,411 AlphaFold models. AlphaFill.eu serves enriched models publicly.

**Current relevance (2024-2026):** AlphaFill remains the primary source for cofactor placement in
AlphaFold structures. No successor algorithm has displaced it as of early 2026. Downstream ML usage is
still nascent:

- The Space-Filling Curves (SFC) paper (PubMed 36802628) used AlphaFold2 structures of SDRs
  (short-chain dehydrogenases/reductases) and SAM-methyltransferases with explicit cofactor/substrate
  selectivity tasks, though it did not ingest AlphaFill cofactor coordinates directly.
- AlphaFold3 (Google DeepMind, 2024) now co-generates protein-ligand complexes ab initio, partially
  reducing the need for transplantation for common cofactors. However, for rare or novel cofactors,
  AlphaFill's transplantation approach on existing experimental complexes remains superior.

**Gap for EnzymeForge:** No published method has yet used AlphaFill's per-residue distance-to-cofactor
features (i.e., the [L, 21] vector encoding distance + cofactor-type one-hot) as a direct input
modality to an EC classifier. This is a genuine novelty claim.

**Recommended feature encoding strategy (supported by literature):**

Based on GPred (Comput Struct Biotechnol J, 2024) and PRIME (2024), metal-ion binding site methods
encode per-residue features as:
  - Minimum distance from residue to ion center (Angstroms, continuous or binned)
  - Ion type one-hot (Zn2+, Ca2+, Mg2+, Mn2+, Fe2+, etc.)
  - Coordination geometry descriptors (angles between coordinating atoms)

For cofactors (larger molecules), AlphaFill already provides the transplanted ligand coordinates.
A natural encoding for EnzymeForge is: distance from each residue's C-alpha to the nearest cofactor
heavy atom, concatenated with a cofactor-class one-hot (NAD+, FAD, heme, PLP, metal, etc.).
This yields approximately 21 features per residue, matching the current implementation.

### 1.2 EasIFA: Multi-Modal Cross-Attention for Active Site Annotation

**Reference:** Wang et al., Nature Communications, August 2024.
DOI: 10.1038/s41467-024-51511-6. GitHub: wangxr0526/EasIFA.

**Architecture:**
- Protein encoder: ESM-GearNet (ESM-2 embeddings as node features in a GearNet message-passing GNN)
- Reaction encoder: reaction SMILES processed via a dedicated chemical encoder
- Cross-attention fusion: protein representations attend to reaction representations to identify
  residues relevant to the specific catalytic chemistry
- Output: per-residue active site labels

**Key innovation:** Reaction SMILES (the chemical transformation) is used as a conditioning signal
during protein encoding. This is analogous to using cofactor identity to condition residue
representations, rather than simply appending cofactor distance features.

**Performance:** 7.57% recall improvement, 13.08% precision improvement, 9.68% F1 improvement over
BLASTp. 650-1400x faster than homology-based tools.

**Relevance to EnzymeForge:** The cross-attention design (protein attends to cofactor/reaction
representation) is the most principled way to incorporate cofactor information. EnzymeForge currently
uses a simpler concatenation-then-MLP (BridgeNet). An upgrade to cross-attention between protein
tokens and cofactor embeddings could substantially improve performance.

### 1.3 LABind: Ligand-Aware Binding Site Prediction via Cross-Attention

**Reference:** Zhang et al., Nature Communications, 2025.
DOI: 10.1038/s41467-025-62899-0. GitHub: ljquanlab/LABind.

**Architecture:**
- Protein encoder: Ankh protein language model (sequence) + graph transformer on protein structure graph
- Ligand encoder: MolFormer (SMILES-based molecular pre-training)
- Cross-attention: protein tokens attend to ligand tokens to compute ligand-conditioned binding site
  probabilities
- Handles arbitrary ligands including metal ions

**Key innovation:** Ligand generalization -- LABind predicts binding sites for unseen ligands by
conditioning on their SMILES encoding, avoiding the need for a separate model per ligand type.

**Relevance to EnzymeForge:** If cofactors are encoded as SMILES strings processed by MolFormer
(or similar), the model gains the ability to generalize to cofactors not seen during training.
This is more powerful than one-hot cofactor-type encoding.

### 1.4 EZSpecificity: Cross-Attention SE(3)-Equivariant GNN for Substrate Specificity

**Reference:** Cui et al., Nature, October 2025. DOI: 10.1038/s41586-025-09697-2.

**Architecture:**
- Enzyme encoder: ESM-2 sequence + SE(3)-equivariant GNN on active site structural environment
- Substrate encoder: Message-passing neural network (MPNN) on molecular graph
- Cross-attention layer: multi-head attention where enzyme amino acid tokens attend to substrate atom
  tokens, capturing geometric interaction patterns
- Training: binary classification (enzyme-substrate compatible or not)

**Performance:** 91.7% accuracy on 8 halogenases x 78 substrates (vs. 58.3% for prior SOTA ESP).
Validated experimentally.

**Relevance to EnzymeForge:** The SE(3)-equivariant treatment of the active site environment (not the
full protein) is key: it ensures that relative positions of catalytic residues and cofactor atoms are
captured in a rotation/translation-invariant manner. EnzymeForge's GearNet is not strictly equivariant;
upgrading the active site representation to an SE(3)-equivariant module (e.g., EGNN or SchNet) around
cofactor atoms could be a meaningful ablation.

### 1.5 Metal Binding Site Methods: GPred and PRIME (2024)

**GPred Reference:** Predicting the location of coordinated metal ion-ligand binding sites using
geometry-aware GNNs. Comput Struct Biotechnol J, 2024.
- Converts 3D structure to point cloud, uses geometry-aware GNN
- Predicts binding sites for Zn2+, Ca2+, Mg2+, Mn2+, Fe2+ with >19% AUPR improvement over SOTA
- Works equally well on AlphaFold2-predicted structures

**PRIME Reference:** Predicting Metal-binding Proteins and Structures Through Integration of
Evolutionary-scale and Physics-based Modeling. J Mol Biol, 2025.
- Combines ESM protein language model with physics-based structural modeling
- Achieves superior accuracy for both abundant (Zn2+, Ca2+) and rare (K+, Na+) metal ions

**MBGNN Reference:** Co-Evolution-Based Metal-Binding Residue Prediction. arXiv 2502.16189, 2025.
- Exploits co-evolutionary signals across the full protein graph
- F1 improvement of 2.5% for binding residue identification and 3.3% for metal type classification
  vs. MetalNet2

**Relevance to EnzymeForge:** For enzymes with metal cofactors (metallohydrolases, CYP450s, etc.),
using GPred or PRIME predictions as an additional per-residue feature (binary metal-binding probability)
could complement AlphaFill distance features.

---

## 2. Catalytic Mechanism Representation

### 2.1 Measuring Catalytic Mechanism Similarity (FEBS Journal 2025)

**Reference:** Ribeiro et al., FEBS Journal, 2025. PMC: PMC12366284.
Based on M-CSA data from EBI (1003 hand-curated entries, 734 with detailed mechanisms; 895 EC numbers).

**Method:**
- Represents each mechanistic step as a vector of bond changes and electron transfers
- Defines mechanism similarity as overlap between step-level vectors (multiple scoring schemes:
  "One away - ordered", "One away - unordered", etc.)
- Clusters enzymes with mechanism similarity >= 50% into mechanistic families
- Enables comparison of mechanisms across different folds and EC classes

**Key finding:** Convergent evolution (same mechanism, different fold) and divergent evolution (related
fold, different mechanism) are both detectable and common. This directly motivates MechSplit: a split
based on mechanism similarity will expose generalization failures that sequence- or structure-similarity
splits miss.

**Relevance to EnzymeForge - MechSplit construction:**
The scoring framework from this paper should be used directly to build the MechSplit benchmark:
1. Compute pairwise mechanism similarity for all 734 M-CSA entries with detailed mechanisms
2. Cluster at >= 50% similarity threshold (or experiment with 40%, 60%)
3. Map M-CSA entries to CLEAN dataset sequences via UniProt cross-references
4. Assign train/test split ensuring no test enzyme mechanism is >= 50% similar to any training enzyme
   mechanism (analogous to sequence identity cutoffs in standard splits)

### 2.2 MechFind: De Novo Enzyme Mechanism Prediction (2025)

**Reference:** Hartley et al., bioRxiv, September 2025. PMC: PMC12485929.

**Method:**
- Encodes reactions by moiety counts (products minus substrates), decomposed into elementary steps
- Generates mechanistic hypotheses from reaction SMARTS patterns
- Successfully analyzed 63.2% of MetaNetX database (14,199 entries), > 20-fold increase over prior
  mechanistic coverage

**Relevance to EnzymeForge:** MechFind demonstrates that reaction-level mechanistic encoding (rather
than sequence or structure) captures functionally relevant information. Its moiety-count encoding of
elementary steps is a compact and learnable representation that could supplement M-CSA annotations
for enzymes not in M-CSA.

### 2.3 SCREEN: Graph Contrastive Learning for Catalytic Residue Prediction (2024)

**Reference:** Genomics, Proteomics & Bioinformatics, Vol. 22, Issue 6, December 2024.
PMC: PMC11961199. GitHub: BioColLab/SCREEN.

**Architecture:**
- GCN on protein structure graphs (nodes = residues, edges = spatial proximity)
- Node features: structural descriptors + ESM sequence embeddings + evolutionary information from
  BLAST/HMMER
- Contrastive training with Triplet Margin Loss: anchors enzymes with same EC number closer,
  separates different-EC enzymes in latent space
- Output: per-residue catalytic probability

**Performance:** Consistently outperforms prior catalytic residue predictors; generalizes to enzymes
with < 30% sequence identity to training data.

**Relevance to EnzymeForge:** SCREEN's contrastive pre-training objective is directly applicable to
EnzymeForge. Pre-training the GearNet + BridgeNet encoder with EC-class-supervised triplet loss before
fine-tuning on full EC classification could improve generalization on MechSplit. The key insight is
that contrastive objectives enforce functional clustering in latent space, which should reduce the
MechSplit performance drop.

### 2.4 Squidly: Biology-Informed Contrastive Learning for Catalytic Residues (2025)

**Reference:** Mora et al., eLife (reviewed preprint), 2025. bioRxiv: 2025.06.13.659624.

**Architecture:**
- Input: per-token ESM-2 embeddings (sequence-only, no structure)
- Contrastive framework with a biology-informed hierarchical pairing scheme
- Pair selection: positive pairs share same catalytic mechanism annotation; negatives selected from
  different mechanism classes at varying distances (hard negatives from similar-mechanism classes)
- Best model: ESM-2 15B embeddings, F1 = 0.86 for in-distribution; F1 = 0.64 for < 30% identity

**Key innovation:** The pairing scheme uses M-CSA mechanistic annotations (not just EC numbers) to
define positives/negatives. This is the most mechanism-aware contrastive approach to date.

**Relevance to EnzymeForge:** Squidly's pairing scheme should be adopted for EnzymeForge's contrastive
pre-training. Using mechanism similarity scores (from the FEBS Journal 2025 method) to define hard
negatives (mechanisms that are close but not identical) would produce a more nuanced embedding space.

### 2.5 ReactZyme: Enzyme-Reaction Prediction Benchmark (NeurIPS 2024)

**Reference:** Hua et al., NeurIPS 2024 Datasets and Benchmarks Track.
178,463 positive enzyme-reaction pairs; 178,327 unique enzymes; 7,726 unique reactions.
DOI: 10.5555/3737916.3738748. Zenodo: 11494913.

**Architecture:**
- Reaction encoder: encodes SMILES into fixed-size embedding
- Enzyme encoder: protein language model representations
- Decoder: 4-layer MLP on concatenated enzyme-reaction embedding
- Framing: retrieval (rank enzymes for a given reaction query) rather than classification

**Dataset splits:** Time-based, enzyme similarity-based, reaction similarity-based -- three orthogonal
generalization challenges.

**Relevance to EnzymeForge:** The reaction-similarity split in ReactZyme is conceptually analogous to
MechSplit. EnzymeForge could adopt a similar split construction for its benchmark, and the
ReactZyme dataset itself could be used for pre-training (enzyme-reaction compatibility as an auxiliary
objective).

---

## 3. EC Number Prediction: State-of-the-Art Models (2024-2026)

### 3.1 HIT-EC: Hierarchical Interpretable Transformer (Nature Communications 2026)

**Reference:** Nature Communications, 2026. DOI: 10.1038/s41467-026-68727-3.
bioRxiv: 2025.02.01.635810. GitHub: datax-lab/HIT-EC.

**Architecture:**
- Four-level transformer architecture, one level per EC digit (class, subclass, sub-subclass, serial)
- Level k+1 conditions on the output distribution of level k (hierarchical conditioning)
- Evidential deep learning head: outputs Dirichlet parameters rather than softmax probabilities,
  enabling calibrated uncertainty estimates
- Handles incomplete EC annotations (15.4% of SwissProt as of 2022): masked-level training strategy
  where partially annotated examples contribute to appropriate levels

**Performance:**
- Micro-F1 improvement: +6% over prior SOTA in cross-validation
- Macro-F1 improvement: +4% over prior SOTA
- F1 improvement for underrepresented classes (< 25 sequences): +6%
- Identifies conserved sequence motifs aligned with known functional regions

**Key innovations for EnzymeForge:**
1. The four-level hierarchical transformer is the strongest available baseline; EnzymeForge must
   compare against it.
2. The evidential deep learning head could replace EnzymeForge's current Linear -> ReLU -> Dropout ->
   Linear head to produce uncertainty estimates alongside predictions.
3. The incomplete-annotation training strategy is important: many enzymes in CLEAN and SwissProt have
   partially specified EC numbers (e.g., 1.1.-.-).

### 3.2 ProtDETR: Residue-Level Detection Framework (ICLR 2025)

**Reference:** Yang et al., ICLR 2025. arXiv: 2501.05644. GitHub: yangzhao1230/ProtDETR.

**Architecture:**
- Input: ESM-1b residue-level embeddings
- Encoder: standard transformer encoder over residue sequence
- Decoder: 10 learnable functional query tokens (justified because max annotated functions per enzyme < 10)
- Set prediction: bipartite matching (Hungarian algorithm) between query predictions and GT EC numbers
- No fixed output dimension: architecture naturally handles multi-label prediction

**Performance:**
- New-392 dataset: Precision 0.5943, Recall 0.6083 (+25% over CLEAN's 0.4811)
- Price-149 dataset: Precision comparable to CLEAN, Recall 0.5066 vs. 0.4671

**Key innovations for EnzymeForge:**
1. The DETR-style set prediction framing eliminates the need for thousands of binary classifiers
   (one per EC leaf node).
2. The 10-query decoder naturally handles multifunctionality without explicit multi-label machinery.
3. Cross-attention between queries and residues provides inherent interpretability (which residues
   support each predicted function).
4. EnzymeForge could add cofactor tokens as additional input to the encoder, allowing the functional
   queries to attend to both sequence residues and cofactor representations.

### 3.3 GraphEC: Geometric Graph Learning with Active Site Pre-task (Nature Communications 2024)

**Reference:** Song et al., Nature Communications, September 2024. DOI: 10.1038/s41467-024-52533-w.
PMC: PMC11411130. GitHub: YidongSong/GraphEC.

**Architecture:**
- Structure: ESMFold-predicted; graph where nodes = residues, edges = spatial proximity
- Node features: ProtTrans sequence embeddings augmenting structure graph nodes
- Task decomposition: (1) predict active site residues first; (2) use active site representation to
  predict EC number
- Label diffusion at test time: propagates EC predictions to unlabeled sequences via homology graph
- Secondary task: predict optimum pH (reaction-chemistry signal)

**Performance:** State-of-the-art on New-392 and New-815 datasets at time of publication.

**Key innovations for EnzymeForge:**
1. The two-stage pipeline (active site -> EC) is exactly what EnzymeForge should formalize as an
   ablation. Is cofactor-aware encoding more important at the active site stage or the EC stage?
2. Label diffusion at inference time is a cheap but effective improvement; it exploits the fact that
   homologous enzymes tend to share EC numbers.
3. The pH prediction auxiliary task provides a reaction-chemistry training signal that the model
   cannot derive from sequence alone.

### 3.4 MAPred: Autoregressive Multi-Modal EC Prediction (Briefings in Bioinformatics 2025)

**Reference:** Briefings in Bioinformatics, 2025. DOI from Oxford Academic. arXiv: 2408.06391.
PMC: PMC12448393.

**Architecture:**
- Dual-pathway feature extraction:
  - Global Feature Extraction (GFE): full-sequence transformer for overall fold context
  - Local Feature Extraction (LFE): convolutional features over local windows
- Multi-modal inputs:
  - ESM embeddings (sequence)
  - ProstT5-derived 3Di tokens (structural alphabet from sequence, no structure prediction needed)
- Autoregressive EC prediction: predicts digit 1, then 2|1, then 3|1,2, then 4|1,2,3 sequentially
- 3Di tokens are predicted from sequence alone using ProstT5, eliminating need for structure

**Key innovations for EnzymeForge:**
1. The autoregressive EC digit prediction enforces the hierarchical EC constraint (digit 2 must be
   valid given digit 1) without requiring a hand-engineered hierarchy like HIT-EC.
2. 3Di tokens provide structural information without AlphaFold/ESMFold inference at test time.
3. The dual-pathway (global + local) architecture captures both fold-level and active-site-level
   information.

### 3.5 TopEC: 3D Localized Protein Descriptor + GNN (Nature Communications 2025)

**Reference:** Hensen et al., Nature Communications, March 2025.
DOI: 10.1038/s41467-025-57324-5. PMC: PMC11923149. GitHub: IBG4-CBCLab/TopEC.

**Architecture:**
- Localized 3D protein descriptor: computes inter-atomic distances and angles within local neighborhoods
  around each residue, including distances to nearby heavy atoms
- Graph neural network over the localized descriptor (not full protein graph)
- Key property: localizes around putative active site residues, reducing noise from distal regions
- F-score: 0.72 across > 800 EC classes

**Key innovations for EnzymeForge:**
1. The localized descriptor philosophy (focus on active-site neighborhood) aligns with EnzymeForge's
   cofactor-proximity encoding: residues near cofactors should receive amplified features.
2. Distance + angle encoding within local neighborhoods is directly analogous to how cofactor features
   should be encoded: distance to cofactor plus geometric orientation.

### 3.6 EnzHier: Hierarchical Contrastive Learning (ISBRA 2025)

**Reference:** Duan et al., ISBRA 2025 proceedings. bioRxiv: 2024.07.07.602424.
GitHub: duanHY-26/EnzHier.

**Architecture:**
- Protein encoder: ESM sequence embeddings + structural information
- U-Net style multi-scale feature integration (local + global features)
- Hierarchical triplet loss:
  - Margin is proportional to EC level distance between triplet anchor and negative
  - Same-EC-class negatives have smaller margin than cross-class negatives
  - Enforces a graded EC hierarchy in embedding space

**Performance:** +23% F1 on benchmark cross-validation vs. SOTA.

**Key innovations for EnzymeForge:**
1. The margin-adaptive triplet loss is the most principled contrastive approach for EC prediction,
   directly exploiting the four-level EC hierarchy.
2. It can be combined with the MechSplit benchmark: enzymes with high mechanism similarity (different
   EC but similar chemistry) should have small margin, while mechanistically distant enzymes should
   have large margin.
3. The U-Net multi-scale architecture captures both local (active site) and global (fold) context,
   complementary to EnzymeForge's CrossAttentionBlock.

### 3.7 CLEAN-Contact: Contrastive Learning with Contact Map Structural Inference (Comm. Bio. 2024)

**Reference:** Communications Biology, December 2024. DOI: 10.1038/s42003-024-07359-z.
PMC: PMC11666736. GitHub: PNNL-CompBio/CLEAN-Contact.

**Architecture:**
- Extension of CLEAN (Science 2023) with structural modality
- Sequence encoder: ESM-2 (same as CLEAN)
- Structure encoder: ResNet50 on 2D contact map (derived from AlphaFold2 or predicted)
- Late fusion: sequence and structure embeddings concatenated
- Contrastive training: same EC = positive pair; different EC = negative pair

**Applied to:** Predicting unknown enzyme functions in Prochlorococcus marinus MED4 proteome.

**Key innovations for EnzymeForge:**
1. Contact maps are a compact structural representation that encodes long-range interactions
   relevant to active site geometry.
2. Using a ResNet on 2D contact maps is computationally lighter than full 3D GNN processing.

---

## 4. Multi-Label Classification and Training Strategy Innovations

### 4.1 GOBoost: Multi-Granularity Focal Loss for Long-Tail Labels (Bioinformatics 2025)

**Reference:** Cao et al., Bioinformatics, 2025. bioRxiv: 2024.11.16.623961.
GitHub: Cao-Labs/GOBoost.

**Architecture:**
- Three complementary base models targeting different frequency regimes:
  - GOBoostHead: trained on high-frequency GO labels (head classes)
  - GOBoostTail: trained on medium/low-frequency labels (tail classes)
  - GOBoostAll: trained on all labels
- Multi-granularity focal loss: per-label gamma+ and gamma- parameters (rather than global gamma)
  - High-frequency labels: lower gamma (less down-weighting of easy negatives)
  - Low-frequency labels: higher gamma (stronger focus on hard positives)
- Global label graph (GCN) for co-occurrence modeling + local individual label graph for rare labels

**Performance:** +10.71% MF-AUPR, +35.91% BP-AUPR, +22.71% CC-AUPR over HEAL on PDB test set.

**Relevance to EnzymeForge:**
The per-label focal parameter is directly applicable to EC number prediction, where EC subclasses
(digit 3 and 4 levels) are extremely long-tailed. Rather than a single focal loss hyperparameter,
EnzymeForge should assign per-EC-class gamma values inversely proportional to class frequency.
This alone could account for a meaningful fraction of the underrepresented-class performance gap.

### 4.2 Asymmetric Loss (ASL) for Multi-Label Classification

**Reference:** Ridnik et al., ICCV 2021. arXiv: 2009.14119. GitHub: Alibaba-MIIL/ASL.

**Core mechanism:**
- Positive samples (enzyme does have EC label): standard focal loss weighting
- Negative samples (enzyme does not have EC label): separate, larger gamma- for aggressive
  down-weighting and hard thresholding (probability shift p_m = max(p - m, 0))
- Rationale: In multi-label settings, negatives vastly outnumber positives; aggressive negative
  down-weighting shifts focus to informative positives

**Relevance to EnzymeForge:** For EC prediction, each protein is labeled positive for 1-10 EC numbers
out of thousands. ASL is more appropriate than standard focal loss because the positive/negative
imbalance is extreme and asymmetric. The hard thresholding also acts as an implicit label denoising
mechanism, discarding possibly mislabeled negative examples.

### 4.3 Distribution-Balanced Loss for Long-Tailed Multi-Label

**Reference:** Wu et al., ECCV 2020 Spotlight. GitHub: wutong16/DistributionBalancedLoss.

**Core mechanism:**
- Rebalances loss weights accounting for label co-occurrence: rare labels that co-occur with common
  labels receive adjusted weights
- Negative tolerant regularization: prevents over-suppression of negatives in the presence of label
  co-occurrence

**Relevance to EnzymeForge:** EC numbers exhibit strong co-occurrence patterns (e.g., an enzyme with
EC 1.1.1.x is unlikely to also have EC 3.x.x.x). Distribution-Balanced Loss can exploit this
structure, unlike standard per-label focal losses.

### 4.4 Hierarchical Contrastive Loss (from EnzHier)

The margin-adaptive triplet loss from EnzHier (Section 3.6) is the recommended contrastive objective
for EnzymeForge pre-training:

```
L_triplet = max(0, d(anchor, positive) - d(anchor, negative) + margin(EC_distance))
margin(EC_distance) = base_margin * (1 + alpha * EC_tree_distance(anchor, negative))
```

Where EC_tree_distance counts the number of levels at which anchor and negative differ (1-4).

For MechSplit: replace EC_tree_distance with mechanism_similarity_distance computed from the
FEBS Journal 2025 scoring framework. This creates a continuous margin that is smaller for
mechanistically similar enzymes.

### 4.5 Label Diffusion at Test Time (GraphEC, SPROF-GO)

**Core algorithm:**
1. At test time, construct a k-NN graph over all proteins (training + test) based on sequence identity
   or structural similarity
2. Initialize test node predictions with model output probabilities
3. Run label diffusion: test node predictions are updated as weighted average of neighbor predictions
4. Neighbors can include annotated training proteins (strong signal) and other test proteins

This is a non-parametric post-processing step with no additional training cost.

**Relevance to EnzymeForge:** Label diffusion on the MechSplit test set could be applied using
mechanism similarity as the edge weight: enzymes with similar mechanisms in the test set could share
prediction probability mass. This would be an interesting MechSplit-specific analysis.

---

## 5. Reaction-Aware Representation Methods

### 5.1 BEC-Pred: Reaction SMILES for EC Prediction (Journal of Cheminformatics 2024)

**Reference:** J Cheminformatics, 2024. DOI: 10.1186/s13321-024-00827-y. PMC: PMC10983695.

**Architecture:**
- Input: reaction SMILES (not protein sequence)
- Encoding: DRFP (Differential Reaction Fingerprint) -- symmetric difference of circular n-gram
  molecular descriptors from substrate and product SMILES
- Model: BERT-based multiclassification with transfer learning on reaction SMILES
- Use case: predict EC number from the reaction chemistry alone (reaction-to-function direction)

**Relevance to EnzymeForge:** BEC-Pred represents the complementary paradigm (reaction -> EC rather
than sequence -> EC). EnzymeForge could use BEC-Pred predictions as a soft label or auxiliary feature
for training. If the reaction SMILES for a training enzyme is known, DRFP features provide a
reaction-chemistry prior that is orthogonal to sequence/structure features.

### 5.2 ReactZyme Benchmark (NeurIPS 2024, detailed)

**Architecture of evaluated models:**
- Enzyme encoder: ESM-2 embeddings (256-dim projection)
- Reaction encoder: reaction SMILES fingerprints or chemical language model
- Scoring: 4-layer MLP on concatenated enzyme-reaction embedding
- Evaluation: Mean Reciprocal Rank (MRR) and NDCG for retrieval

**Three split regimes:**
- Time split: enzymes/reactions added after cutoff date as test (simulates real prospective setting)
- Enzyme similarity split: test enzymes have < 30% sequence identity to training (structure
  generalization test)
- Reaction similarity split: test reactions are chemically distinct from training (mechanism
  generalization test -- closest analogue to MechSplit)

**Relevance to EnzymeForge:** The reaction-similarity split of ReactZyme is the closest existing
benchmark to MechSplit. EnzymeForge should report results on ReactZyme alongside MechSplit to
demonstrate that the MechSplit drop is indeed a mechanism-specific phenomenon and not merely a
reaction-chemistry-distribution-shift phenomenon.

---

## 6. Synthesis: Direct Implications for EnzymeForge

### 6.1 MechSplit Benchmark Construction

Based on the literature, the recommended protocol for MechSplit construction is:

1. **Mechanism similarity scoring:** Use the bond-change + electron-transfer similarity framework
   from Ribeiro et al. (FEBS J 2025) applied to M-CSA's 734 mechanistically annotated entries.
2. **Clustering threshold:** 50% similarity (validated in the FEBS J 2025 paper as capturing
   convergent/divergent evolution boundaries).
3. **CLEAN dataset mapping:** Match M-CSA UniProt IDs to CLEAN dataset (New-392, New-815, Price-149)
   via UniProt cross-references.
4. **Split assignment:** Ensure no test mechanism cluster overlaps with training mechanism cluster
   at >= 40% similarity.
5. **Expected performance drop:** Literature implies 15-30% F1 drop for current SOTA under
   mechanism-based splits (analogous to reaction-similarity drops seen in ReactZyme).

### 6.2 Cofactor-Aware Encoding Improvements

Ranked by evidence of effectiveness and implementation feasibility:

| Priority | Enhancement | Evidence Source | Estimated Complexity |
|----------|------------|-----------------|----------------------|
| High | Per-label focal parameters (GOBoost) | GOBoost Bioinformatics 2025 | Low |
| High | ASL replacing standard focal loss | ASL ICCV 2021 | Low |
| High | Label diffusion at test time | GraphEC, SPROF-GO | Low |
| Medium | Cross-attention (cofactor -> protein) replacing BridgeNet concat | EasIFA, LABind 2024-2025 | Medium |
| Medium | Hierarchical triplet loss pre-training (EnzHier) | EnzHier ISBRA 2025 | Medium |
| Medium | Mechanism-aware contrastive pairing (Squidly scheme) | Squidly eLife 2025 | Medium |
| Low | SMILES-encoded cofactors via MolFormer (LABind) | LABind NatComm 2025 | High |
| Low | SE(3)-equivariant active site encoder (EZSpecificity) | EZSpecificity Nature 2025 | High |

### 6.3 Baselines for Paper Comparison

The MechSplit paper must compare against (in addition to CLEAN):

| Model | Publication | Dataset | Metric |
|-------|------------|---------|--------|
| HIT-EC | Nature Comms 2026 | New-392, New-815 | Micro/Macro F1 |
| ProtDETR | ICLR 2025 | New-392, Price-149 | Precision, Recall, F1 |
| MAPred | Briefings Bioinformatics 2025 | New-392, New-815 | F1 |
| GraphEC | Nature Comms 2024 | New-392, New-815, Price-149 | F1 |
| CLEAN-Contact | Comm. Biology 2024 | Standard CLEAN benchmarks | F1 |
| TopEC | Nature Comms 2025 | EC class F-score | F-score |
| EnzHier | ISBRA 2025 | Cross-validation | F1 |

### 6.4 Novelty Assessment for EnzymeForge

Based on the 2024-2026 literature survey, EnzymeForge's core claims remain novel:

1. **MechSplit benchmark:** No existing benchmark uses M-CSA mechanism similarity for train/test
   splitting. ReactZyme's reaction-similarity split is the closest analogue but operates at reaction
   level (not mechanism step level) and is not mapped to standard EC benchmarks (New-392, etc.).
   **Novelty: HIGH.**

2. **AlphaFill-derived per-residue cofactor features as direct input modality:** No published EC
   predictor uses AlphaFill distance+type features as a residue-level input to a GNN encoder.
   EasIFA and LABind use reaction SMILES or ligand SMILES but not transplanted cofactor coordinates.
   **Novelty: HIGH.**

3. **GearNet + BridgeNet + CrossAttention architecture:** The specific three-way fusion (sequence +
   structure + cofactor) with CrossAttention is not replicated in any published method.
   ESM-GearNet is the closest but has no cofactor modality and uses a simpler output head.
   **Novelty: MEDIUM** (the component-wise novelty is moderate; the combination is novel).

4. **Demonstrating that cofactor-aware encoding cuts MechSplit performance drop in half:** This
   empirical finding (if confirmed) would be the key contribution. No prior work has shown that
   cofactor features specifically help on mechanism-based splits (as opposed to standard splits).
   **Novelty: HIGH** (pending experimental confirmation).

---

## 7. Formal Citations

1. Hekkelman ML, de Vries I, Vriend G, Perrakis A. AlphaFill: enriching AlphaFold models with
   ligands and cofactors. Nat Methods. 2023;20(2):205-213. doi:10.1038/s41592-022-01685-y

2. Wang X, Jiang Y, et al. Multi-modal deep learning enables efficient and accurate annotation of
   enzymatic active sites. Nat Commun. 2024;15:7348. doi:10.1038/s41467-024-51511-6

3. Zhang Y, et al. LABind: identifying protein binding ligand-aware sites via learning interactions
   between ligand and protein. Nat Commun. 2025;16:7712. doi:10.1038/s41467-025-62899-0

4. Cui H, Su Y, Dean TJ, et al. Enzyme specificity prediction using cross-attention graph neural
   networks. Nature. 2025;647:639-647. doi:10.1038/s41586-025-09697-2

5. Song Y, et al. Accurately predicting enzyme functions through geometric graph learning on
   ESMFold-predicted structures. Nat Commun. 2024;15:8180. doi:10.1038/s41467-024-52533-w

6. Hensen U, et al. TopEC: prediction of Enzyme Commission classes by 3D graph neural networks and
   localized 3D protein descriptor. Nat Commun. 2025. doi:10.1038/s41467-025-57324-5

7. [HIT-EC authors]. Trustworthy prediction of enzyme commission numbers using a hierarchical
   interpretable transformer. Nat Commun. 2026. doi:10.1038/s41467-026-68727-3

8. Yang Z, et al. Interpretable Enzyme Function Prediction via Residue-Level Detection (ProtDETR).
   ICLR 2025. arXiv:2501.05644

9. [MAPred authors]. Autoregressive enzyme function prediction with multi-scale multi-modality fusion.
   Brief Bioinformatics. 2025. doi available at Oxford Academic.

10. Duan H, et al. EnzHier: Accurate Enzyme Function Prediction Through Multi-scale Feature Integration
    and Hierarchical Contrastive Learning. ISBRA 2025 Proceedings.

11. [CLEAN-Contact authors]. Improved enzyme functional annotation prediction using contrastive learning
    with structural inference. Commun Biol. 2024. doi:10.1038/s42003-024-07359-z

12. [SCREEN authors]. A Graph-based Contrastive Learning Tool to Infer Catalytic Residues and Assess
    Enzyme Mutations. Genomics Proteomics Bioinformatics. 2024;22(6):qzae094.

13. Mora A, et al. Squidly: Enzyme Catalytic Residue Prediction Harnessing a Biology-Informed
    Contrastive Learning Framework. eLife (reviewed preprint). 2025. bioRxiv:2025.06.13.659624

14. Hua C, et al. ReactZyme: A Benchmark for Enzyme-Reaction Prediction. NeurIPS 2024 Datasets &
    Benchmarks Track. doi:10.5555/3737916.3738748

15. Ribeiro AJM, et al. Measuring catalytic mechanism similarity - a new approach to study enzyme
    function and evolution. FEBS J. 2025. PMC:PMC12366284. doi:10.1111/febs.70106

16. Hartley AD, Upadhyay V, Boorla VS, Maranas CD. MechFind: A computational framework for de novo
    prediction of enzyme mechanisms. bioRxiv. 2025. PMC:PMC12485929.

17. [BEC-Pred authors]. A general model for predicting enzyme functions based on enzymatic reactions.
    J Cheminformatics. 2024. doi:10.1186/s13321-024-00827-y

18. Cao X, et al. GOBoost: leveraging long-tail gene ontology terms for accurate protein function
    prediction. Bioinformatics. 2025. doi from Oxford Academic.

19. Ridnik T, Ben-Baruch E, Zamir N, et al. Asymmetric Loss For Multi-Label Classification.
    ICCV 2021. arXiv:2009.14119

20. Wu T, Huang Q, Liu Z, et al. Distribution-Balanced Loss for Multi-Label Classification in
    Long-Tailed Datasets. ECCV 2020 Spotlight.

21. [GPred authors]. Predicting the location of coordinated metal ion-ligand binding sites using
    geometry-aware graph neural networks. Comput Struct Biotechnol J. 2024.

22. [PRIME authors]. Predicting Metal-binding Proteins and Structures Through Integration of
    Evolutionary-scale and Physics-based Modeling. J Mol Biol. 2025.

23. [MBGNN authors]. Co-Evolution-Based Metal-Binding Residue Prediction with Graph Neural Networks.
    arXiv:2502.16189. 2025.
