# SOTA Architecture Innovations for Enzyme EC Prediction (2024-2026)

**Supplementary to:** `literature_review_2024_2026.md`
**Scope:** Methods and innovations NOT already covered in the existing literature review
**Date:** 2026-03-10

---

## 1. New Protein Language Models and Representation Learning

### 1.1 ESM-3: Multimodal Generative Protein Language Model

**Reference:** Hayes et al., "Simulating 500 million years of evolution with a language model," Science, January 2025. DOI: 10.1126/science.ads0018.
**Model:** 98B parameters, trained on 2.78B proteins and 771B unique tokens (1.07e24 FLOPs).

**Architecture:**
- Jointly reasons across three modalities: sequence, structure, and function
- Generative model: can design novel proteins given partial specifications
- Active site scaffolding: can be prompted to propose enzyme active site structures
- Open-source variant: `esm3_sm_open_v1` (1.4B parameters)

**Performance:** Demonstrated ability to generate a novel functional GFP variant (esmGFP) with <58% sequence identity to any known fluorescent protein -- the first de novo protein designed by a language model with validated function.

**Relevance to EnzymeForge:**
- ESM-3's 1.4B open model could replace ProtTrans (1024-dim) or ESM-C (1152-dim) as sequence encoder
- ESM-3 natively encodes structure tokens alongside sequence, eliminating the need for separate structure encoding via GearNet for some applications
- The function token vocabulary could provide a pre-trained EC-aware representation
- **Integration path:** Use ESM-3's per-residue embeddings as input to EnzymeForge's BridgeNet, replacing the current `embedding_proj` layer. The structure information encoded in ESM-3 may partially overlap with GearNet's contribution, enabling ablation studies

### 1.2 ESM-C (Cambrian): Optimized Protein Representation

**Reference:** EvolutionaryScale, "ESM Cambrian: Revealing the mysteries of proteins with unsupervised learning," 2024.
**Model:** ESM-C 6B (6 billion parameters), successor to ESM-2.

**Architecture:**
- Pure sequence model optimized for representation quality (not generation like ESM-3)
- Information about protein structure in ESM-C representations improves predictably with increasing training compute (linear scaling)
- Available via EvolutionaryScale Forge API

**Relevance to EnzymeForge:**
- Already planned as sequence encoder (1152-dim embeddings)
- Key insight: ESM-C representations encode implicit structural information that scales with model size
- The 1152-dim embedding from ESM-C 6B is projected to 256-dim via `embedding_proj` in EnzymeForge

### 1.3 SaProt: Structure-Aware Vocabulary (AA+3Di)

**Reference:** Su et al., "SaProt: Protein Language Modeling with Structure-aware Vocabulary," ICLR 2024 Spotlight. GitHub: westlake-repl/SaProt.
**Updated:** SaProt 1.3B released December 2024. Validated by multiple wet lab experiments (January 2025).

**Architecture:**
- Extends protein language model vocabulary with Foldseek 3Di structural tokens
- Each residue represented as (amino acid, 3Di token) pair
- Pre-trained on ~40M protein sequences and structures
- Achieved #1 position on ProteinGym benchmark

**Performance on EC prediction:** Fmax 0.890 (comparable to ESM-GearNet's 0.890), achieved without explicit 3D structure input at inference.

**Relevance to EnzymeForge:**
- SaProt provides structural information implicitly through 3Di tokens, which could reduce or replace the need for explicit 3D coordinate encoding via GearNet
- **Key ablation:** Compare EnzymeForge with (SaProt embeddings + cofactor features) vs. (ESM-C + GearNet + cofactor features). If SaProt + cofactor matches full EnzymeForge performance, the architecture can be significantly simplified
- SaProt's 3Di vocabulary is derived from Foldseek, connecting to the ProstT5 3Di ecosystem

### 1.4 S-PLM: Contrastive Sequence-Structure Alignment

**Reference:** Wang et al., "S-PLM: Structure-Aware Protein Language Model via Contrastive Learning Between Sequence and Structure," Advanced Science, February 2025. DOI: 10.1002/advs.202404212. GitHub: duolinwang/S-PLM.

**Architecture:**
- Multi-view contrastive learning between sequence (ESM-2) and structure (Swin-Transformer on AlphaFold structures)
- Latent space alignment: same protein's sequence and structure representations are pulled together; different proteins are pushed apart
- **Key property:** Requires only sequence input at inference (structure knowledge is distilled into sequence encoder)

**Performance on EC prediction:** Fmax 0.888 (comparable to SaProt 0.890 and ESM-GearNet 0.890).

**Relevance to EnzymeForge:**
- S-PLM's contrastive distillation approach could be used as a pre-training strategy for EnzymeForge's sequence encoder
- At inference time, S-PLM eliminates the need for explicit structure computation, which matters for large-scale screening
- Provides LoRA and adapter-based fine-tuning recipes for downstream tasks including EC prediction

### 1.5 ProTrek: Tri-Modal Contrastive Learning (Sequence-Structure-Function)

**Reference:** Su et al., "A trimodal protein language model enables advanced protein searches," Nature Biotechnology, January 2025. DOI: 10.1038/s41587-025-02836-0. GitHub: westlake-repl/ProTrek.

**Architecture:**
- Tri-modal contrastive learning aligning protein sequence, structure, and natural language function descriptions
- Pre-computed embeddings for >5 billion proteins (ProTrek server)
- Surpasses Foldseek and MMseqs2 in speed and accuracy for finding functionally related proteins
- Enables cross-modal search: function text -> protein sequence, structure -> function, etc.

**Relevance to EnzymeForge:**
- ProTrek embeddings encode functional similarity, which is exactly what EC prediction requires
- **Novel pre-training strategy:** Use ProTrek's function-aligned embeddings as initialization for EnzymeForge's sequence encoder, providing a "warm start" with functional knowledge
- ProTrek's tri-modal alignment could be extended to a four-modal alignment including cofactor information
- The function-text modality could be used for few-shot EC prediction: describe an EC number in natural language, then retrieve matching proteins

### 1.6 ProstT5: Bilingual Sequence-Structure Translation

**Reference:** Heinzinger et al., "Bilingual language model for protein sequence and structure," NAR Genomics and Bioinformatics, December 2024. DOI: 10.1093/nargab/lqae150. GitHub: mheinzinger/ProstT5.

**Architecture:**
- T5-based encoder-decoder initialized from ProtT5, fine-tuned to translate between amino acid sequences and 3Di structural alphabet
- Generates 3Di tokens from sequence alone (no structure prediction needed)
- 3Di tokens from ProstT5 nearly match the performance of PDB-derived 3Di on SCOPe40 benchmarks

**Relevance to EnzymeForge:**
- ProstT5-generated 3Di tokens are already used by MAPred (covered in existing review) as structural input
- EnzymeForge could use ProstT5 as a lightweight structure encoder: generate 3Di from sequence, then use 3Di + sequence as dual input (similar to SaProt's approach)
- **Speed advantage:** ProstT5 inference is 3 orders of magnitude faster than Foldseek for deriving 3Di
- Avoids the computational cost of AlphaFold/ESMFold structure prediction at inference time

### 1.7 MULAN: Parameter-Efficient Structure Adapter

**Reference:** Frolova et al., "MULAN: multimodal protein language model for sequence and structure encoding," Bioinformatics Advances, 2025. DOI: 10.1093/bioadv/vbaf117. GitHub: DFrolova/MULAN.

**Architecture:**
- ESM-2 sequence encoder + lightweight Structure Adapter (processes backbone angles)
- Structure information added via element-wise sum with sequence embeddings
- Fine-tunes existing ESM-2 PLM instead of training from scratch
- Various model sizes available (from ESM-2 8M to 3B)

**Performance:** Outperforms both sequence-only ESM-2 and structure-aware SaProt on 9 downstream tasks. Main improvements on protein-protein interaction (up to +0.12 AUROC).

**Relevance to EnzymeForge:**
- The Structure Adapter concept is directly applicable: instead of a full GearNet for structure, a lightweight adapter could inject structural information into ESM-C embeddings
- **Architecture simplification ablation:** Replace GearNet with a MULAN-style angle-based Structure Adapter. If performance is maintained, this dramatically reduces model complexity and training cost
- The parameter-efficient approach aligns with EnzymeForge's goal of adding cofactor awareness without massive model complexity

---

## 2. Architecture Innovations Not in Existing Review

### 2.1 KAN-EC: Kolmogorov-Arnold Networks for EC Prediction

**Reference:** "Interpretable Kolmogorov-Arnold networks for enzyme commission number prediction," npj Artificial Intelligence, 2025. DOI: 10.1038/s44387-025-00059-x. GitHub: datax-lab/kan_ecnumber.

**Architecture:**
- Replaces standard MLPs in EC prediction models with Kolmogorov-Arnold Networks (KANs)
- KANs use learnable activation functions on edges (B-splines) rather than fixed activations on nodes
- Novel interpretation method for KAN-specific feature attribution
- Applied to state-of-the-art EC prediction architectures

**Performance:**
- Up to **15.7% increase in micro-averaged F1 score**
- Up to **34.2% increase in macro-averaged F1 score**
- Improved interpretability: identifies relevant input features (motif sites within enzyme sequences)

**Relevance to EnzymeForge:**
- The KAN replacement is a **drop-in improvement**: replace EnzymeForge's `EC Classifier (Linear -> ReLU -> Dropout -> Linear)` head with a KAN-based classifier
- The dramatic macro-F1 improvement (+34.2%) suggests KANs are particularly effective for underrepresented EC classes -- directly relevant to the long-tail problem that EnzymeForge faces
- KAN's built-in interpretability could identify which residues contribute most to EC prediction, complementing the cofactor feature analysis
- **Estimated implementation complexity: LOW** (replace final MLP layers with KAN layers)

### 2.2 OneProt: Multi-Modal Protein Foundation Model

**Reference:** Flamant et al., "OneProt: Towards multi-modal protein foundation models via latent space alignment," PLOS Computational Biology, November 2025. DOI: 10.1371/journal.pcbi.1013679. arXiv: 2411.04863.

**Architecture:**
- Aligns latent spaces of four protein modality encoders: sequence, structure, binding sites, and text
- Lightweight fine-tuning: pairwise alignment with sequence data (not full multi-modal matching)
- Mix of Graph Neural Networks and transformer architectures
- Novel **binding site encoder** (first in this model class)

**Performance:** Outperforms SOTA on metal ion binding classification, GO annotation, and enzyme function prediction.

**Key Innovation:** The binding site encoder contributes the most to predictive performance in modality ablations -- a finding that validates EnzymeForge's focus on cofactor-binding-site features.

**Relevance to EnzymeForge:**
- OneProt's finding that binding site features are the most impactful modality strongly supports EnzymeForge's cofactor encoding hypothesis
- The latent space alignment approach could be used for EnzymeForge's pre-training: align sequence, structure, and cofactor embeddings via pairwise contrastive losses before fine-tuning on EC prediction
- **Direct validation:** OneProt demonstrates that multi-modal models with binding site awareness outperform sequence-only and structure-only models for enzyme function prediction

### 2.3 ProteinGPT: Multimodal LLM for Protein Properties

**Reference:** Xiao et al., "ProteinGPT: Multimodal LLM for Protein Property Prediction and Structure Understanding," ICLR 2025 Spotlight. arXiv: 2408.11363. GitHub: OviaLabs/ProteinGPT.

**Architecture:**
- Protein sequence encoder: ESM-2 (3B)
- Protein structure encoder: ESM-IF1 (inverse folding model, 142M)
- Linear projection layers to adapt protein representations
- LLM backbone for generating natural language answers about protein properties
- Trained on 132K proteins with 20-30 property tags and 5-10 QA pairs each

**Performance:** Outperforms GPT-4, LLaMA, Mistral on protein-related tasks.

**Relevance to EnzymeForge:**
- The ESM-IF1 inverse folding model as structure encoder is a novel architecture choice -- it captures structural information from a design perspective
- **Possible ablation:** Replace GearNet with ESM-IF1 as structure encoder in EnzymeForge
- The generative LLM approach to function prediction is complementary to classification-based approaches

### 2.4 Prot2Chat: Early Fusion of Text, Sequence, and Structure

**Reference:** "Prot2Chat: protein large language model with early fusion of text, sequence, and structure," Bioinformatics, 2025. DOI: 10.1093/bioinformatics/btaf396.

**Architecture:**
- Modified ProteinMPNN encodes sequence + structure jointly (early fusion)
- Protein-text adapter compresses protein information into virtual tokens
- LLM (Qwen-based) reads virtual tokens + questions to generate answers
- Only 93M training parameters (lightweight)

**Key Innovation:** Early fusion of sequence and structure (via ProteinMPNN) outperforms models using either modality alone or late fusion of separate encoders.

**Relevance to EnzymeForge:**
- The **early fusion** finding is significant: EnzymeForge's BridgeNet performs late fusion (concatenation after separate projections). Prot2Chat suggests that encoding sequence and structure jointly from the start may be superior
- **Architecture modification:** Replace separate `embedding_proj` and `structure_proj` with a joint encoder (ProteinMPNN-style or similar) that processes sequence + coordinates together, then add cofactor features via cross-attention

### 2.5 Prot2Text-V2: Contrastive Alignment for Function Generation

**Reference:** "Prot2Text-V2: Protein Function Prediction with Multimodal Contrastive Alignment," NeurIPS 2025. arXiv: 2505.11194. GitHub: ColinFX/Prot2Text-V2.

**Architecture:**
- Protein encoder: ESM-3B (sequence encoder)
- Decoder: LLaMA-3.1-8B-Instruct
- Novel **H-SCALE** (Hybrid Sequence-level Contrastive Alignment LEarning): aligns mean- and std-pooled protein embeddings with text representations via contrastive loss
- LoRA fine-tuning on decoder

**Performance:** Consistently outperforms baselines under low-homology conditions (test sequences with low similarity to training).

**Relevance to EnzymeForge:**
- H-SCALE's contrastive alignment strategy could be adapted for EnzymeForge: align protein embeddings with EC number descriptions using contrastive learning before classification
- The low-homology evaluation is directly relevant to MechSplit benchmark evaluation
- Shows that generative function prediction (text output) can complement classification approaches

### 2.6 STELLA: ESM-3 for Protein Function Prediction via Multimodal LLM

**Reference:** "STELLA: Towards Protein Function Prediction with Multimodal LLMs Integrating Sequence-Structure Representations," arXiv: 2506.03800, June 2025.

**Architecture:**
- Uses esm3_sm_open_v1 (1.4B) as unified protein encoder (encodes both sequence and structure)
- Two-stage training: (1) align protein sequence-structure representations with text, (2) instruction tuning
- OPI-Struc dataset for multimodal instruction tuning

**Performance:** State-of-the-art on functional description prediction (FP) and enzyme-catalyzed reaction prediction (EP).

**Relevance to EnzymeForge:**
- Demonstrates that ESM-3's unified sequence+structure encoding can power enzyme function prediction without separate structure encoders
- **Simplification opportunity:** If ESM-3 replaces both ProtTrans/ESM-C and GearNet, EnzymeForge could focus model capacity entirely on the cofactor modality
- The enzyme-catalyzed reaction prediction task is closely related to MechSplit evaluation

### 2.7 MMPFP: Multimodal Protein Function Prediction Model

**Reference:** "A multimodal model for protein function prediction," Scientific Reports, March 2025. DOI: 10.1038/s41598-025-94612-y.

**Architecture:**
- Three-branch architecture: GCN (structure), CNN (local patterns), Transformer (global context)
- Each branch processes protein features independently, then fused
- Outperforms single-modal models on MF, BP, CC GO prediction tasks

**Relevance to EnzymeForge:**
- The three-branch architecture is analogous to EnzymeForge's three-way fusion (sequence + structure + cofactor)
- Validates the general approach of multi-modal fusion for protein function prediction

### 2.8 ProtHGT: Heterogeneous Graph Transformer for Protein Function

**Reference:** "ProtHGT: Heterogeneous Graph Transformers for Automated Protein Function Prediction Using Biological Knowledge Graphs and Language Models," bioRxiv, April 2025. GitHub: HUBioDataLab/ProtHGT.

**Architecture:**
- Heterogeneous Graph Transformer (HGT) operating on biological knowledge graphs
- Integrates diverse data types: protein sequences (ESM-2), GO terms, protein domains, pathways, PPIs
- Multiple stacked transformer layers refine node embeddings while preserving node-type and edge-type diversity

**Relevance to EnzymeForge:**
- The knowledge graph approach could complement EnzymeForge's feature-based approach
- **Extension idea:** Build a heterogeneous graph connecting enzymes (nodes) to their cofactors (nodes), EC numbers (nodes), and mechanisms (nodes), then use HGT for message passing
- Knowledge graphs encode relational information (enzyme X uses cofactor Y for mechanism Z) that per-residue features cannot capture

---

## 3. Equivariant and Geometric Deep Learning Innovations

### 3.1 VN-EGNN: Virtual Nodes for Binding Site Identification

**Reference:** Ballarini et al., "VN-EGNN: E(3)- and SE(3)-Equivariant Graph Neural Networks with Virtual Nodes Enhance Protein Binding Site Identification," J Cheminformatics, 2025. DOI: 10.1186/s13321-025-01127-9.

**Architecture:**
- Extends E(n)-equivariant GNNs (EGNNs) with virtual nodes
- Virtual nodes have 3D coordinates and edges to all protein atoms/residues
- Extended message passing: virtual nodes aggregate global structural context
- SE(3)-equivariant: invariant to rotation and translation

**Performance:** New SOTA on binding site center identification (COACH420, HOLO4K, PDBbind2020).

**Relevance to EnzymeForge:**
- **Key architectural idea:** Use virtual nodes at cofactor positions in the protein graph
- In EnzymeForge's GearNet, add virtual nodes at AlphaFill-predicted cofactor positions. These virtual nodes would:
  - Have 3D coordinates from AlphaFill
  - Be connected to all protein residues (or nearby residues within cutoff)
  - Aggregate cofactor-aware information through message passing
- This is a more principled way to encode cofactor information than the current `cofactor_proj: Linear(21, 256)` concatenation approach
- **Estimated complexity: MEDIUM** (modify GearNet graph construction to include virtual nodes)

### 3.2 pHoptNN: E(n)-Equivariant GNN for Enzyme pH Optimum

**Reference:** "Predicting Enzyme pH Optima from Structure Using Equivariant Graph Neural Networks," bioRxiv, January 2026. DOI: 10.64898/2026.01.18.700076.

**Architecture:**
- E(n)-equivariant GNN operating on atomic-level molecular graphs
- Features: structural, chemical, and electrostatic properties per atom
- Node and edge features iteratively updated through stacked EGNN layers
- Trained on ~12,000 enzymes with experimental pH opt values from PDB and AlphaFold3

**Relevance to EnzymeForge:**
- pH optimum is a reaction-chemistry property that, like EC number, depends on active site geometry and cofactor interactions
- pHoptNN's atomic-level representation around the active site is more fine-grained than EnzymeForge's residue-level encoding
- **Multi-task learning opportunity:** Add pH optimum prediction as an auxiliary task for EnzymeForge training (similar to GraphEC's pH prediction auxiliary task, but using equivariant architecture)
- The dataset of ~12,000 enzymes with pH values could provide additional training signal

---

## 4. Enzyme-Reaction and Kinetics Prediction Methods

### 4.1 CARE: Benchmark Suite for Enzyme Classification and Retrieval

**Reference:** Yang et al., "CARE: a Benchmark Suite for the Classification and Retrieval of Enzymes," NeurIPS 2024 Datasets and Benchmarks Track. DOI: 10.5555/3737916.3738761. GitHub: jsunn-y/CARE.

**Benchmark Design:**
- Two tasks: (1) protein -> EC classification, (2) reaction -> EC retrieval
- Multiple train-test splits for different out-of-distribution generalization scenarios
- Introduces **CREEP** (Contrastive Reaction-EnzymE Pretraining): aligns protein, reaction, and text modalities via contrastive learning
- Compares against CLIPZyme and other baselines

**Key Findings:**
- No single model dominates across all splits
- Reaction-based retrieval (a new formalization) complements sequence-based classification
- Text modality (enzyme descriptions) improves alignment between reaction and protein spaces

**Relevance to EnzymeForge:**
- CARE provides standardized evaluation beyond CLEAN/New-392/New-815
- EnzymeForge should report results on CARE splits alongside CLEAN and MechSplit
- CREEP's tri-modal alignment (protein + reaction + text) is an alternative pre-training strategy
- **The retrieval task in CARE** directly tests whether models learn functional similarity (relevant to MechSplit)

### 4.2 EC-Bench: Standardized Benchmarking Framework

**Reference:** Saeedeh et al., "EC-Bench: a benchmark for enzyme commission number prediction," Bioinformatics Advances, January 2026. DOI: 10.1093/bioadv/vbag004. GitHub: dsaeedeh/EC-Bench.

**Framework Design:**
- Unified evaluation framework: homology-based, deep learning, contrastive learning, and language model methods
- Novel accuracy and efficiency performance metrics
- Selected datasets for comprehensive comparative study
- Open-source pipeline for standardized comparison

**Relevance to EnzymeForge:**
- EC-Bench provides the first truly standardized evaluation pipeline for EC prediction
- EnzymeForge should integrate into EC-Bench for reproducible comparisons with all baselines
- **Strategic value:** Publishing EnzymeForge results through EC-Bench ensures fair comparison and increases paper credibility
- EC-Bench may also provide useful analysis of which evaluation metrics are most informative for different model types

### 4.3 FGW-CLIP: Fused Gromov-Wasserstein Contrastive Learning for Enzyme Screening

**Reference:** "Fused Gromov-Wasserstein Contrastive Learning for Effective Enzyme-Reaction Screening," arXiv: 2512.08508, December 2025.

**Architecture:**
- Extends CLIP-based enzyme-reaction alignment with Fused Gromov-Wasserstein (FGW) distance
- Multiple alignment objectives:
  - Inter-domain alignment: reactions <-> enzymes
  - Intra-domain alignment: within enzymes and within reactions
- FGW distance captures hierarchical relationships within each domain
- Regularization term minimizes Gromov-Wasserstein distance between enzyme and reaction embedding spaces

**Performance:** SOTA on EnzymeMap benchmark and all three ReactZyme splits (~4% BEDROC improvement).

**Relevance to EnzymeForge:**
- FGW-CLIP's intra-domain alignment is conceptually similar to EC hierarchy-aware contrastive learning (EnzHier)
- The Gromov-Wasserstein distance captures structural correspondence between modality spaces, which is more principled than simple InfoNCE contrastive loss
- **Advanced training strategy:** Replace EnzHier's triplet loss with FGW-based alignment for EnzymeForge's pre-training

### 4.4 CLIPZyme: Reaction-Conditioned Virtual Screening

**Reference:** Mikhael et al., "CLIPZyme: Reaction-Conditioned Virtual Screening of Enzymes," arXiv: 2402.06748, February 2024.

**Architecture:**
- Contrastive learning to align enzyme structure and reaction representations
- Enzyme encoder: 3D structure processing
- Reaction encoder: chemical graph/fingerprint processing
- Trained to rank enzymes by their suitability for a given reaction

**Relevance to EnzymeForge:**
- CLIPZyme's reaction-conditioned approach could be adapted: condition EnzymeForge on known reaction SMILES during training to improve EC prediction
- Demonstrates that reaction chemistry provides orthogonal signal to sequence/structure

### 4.5 EnzyCLIP: Cross-Attention for Enzyme Kinetics

**Reference:** "EnzyCLIP: A Cross-Attention Dual Encoder Framework with Contrastive Learning for Predicting Enzyme Kinetic Constants," arXiv: 2512.00379, November 2025.

**Architecture:**
- Dual encoder: ESM-2 (protein) + ChemBERTa (substrate)
- Bidirectional cross-attention for enzyme-substrate interaction modeling
- Combined InfoNCE contrastive loss + Huber regression loss
- Predicts kcat and Km from enzyme sequence + substrate SMILES

**Performance:** R2 = 0.593 (kcat), R2 = 0.607 (Km) on CatPred-DB (23K kcat, 41K Km measurements).

**Relevance to EnzymeForge:**
- The bidirectional cross-attention between protein and substrate representations is directly applicable to EnzymeForge's cofactor encoding
- **Design inspiration:** Replace BridgeNet's concatenation-MLP with bidirectional cross-attention between protein residues and cofactor features
- The combined contrastive + regression loss could be adapted: contrastive (EC hierarchy) + classification (EC number)

### 4.6 KcatNet: Geometric Deep Learning for Enzyme Turnover

**Reference:** Pan et al., "A geometric deep learning framework for genome-wide prediction of enzyme turnover number," Genome Biology, February 2026. DOI: 10.1186/s13059-026-03986-3. GitHub: BioColLab/KcatNet.

**Architecture:**
- Leverages large-scale protein language models for enzyme representation
- Paired enzyme sequence and substrate representations
- Geometric deep learning framework for structural characterization
- Genome-scale prediction across diverse yeast species

**Performance:** Consistently outperforms existing predictors, especially for high-efficiency enzymes and dissimilar test enzymes.

**Relevance to EnzymeForge:**
- KcatNet's finding that geometric deep learning helps with dissimilar enzymes is relevant to MechSplit generalization
- The genome-scale application demonstrates scalability of structure-aware approaches
- Could provide pre-trained enzyme representations for transfer learning

### 4.7 CataPro: Enzyme Discovery via PLM + Molecular Fingerprints

**Reference:** Wang et al., "Robust enzyme discovery and engineering with deep learning using CataPro," Nature Communications, March 2025. DOI: 10.1038/s41467-025-58038-4.

**Architecture:**
- Pre-trained protein language model for enzyme encoding
- Molecular fingerprints for substrate encoding
- Predicts kcat, Km, and kcat/Km (catalytic efficiency)
- Applied to real enzyme mining: identified enzyme with 19.53x increased activity

**Relevance to EnzymeForge:**
- CataPro's practical enzyme mining application demonstrates the downstream value of accurate enzyme function prediction
- The use of molecular fingerprints (rather than learned representations) for substrate/cofactor encoding is a simpler alternative to SMILES-based approaches
- **Practical consideration:** If EnzymeForge predictions are used for enzyme mining, CataPro-style kinetic parameter prediction could be a natural extension

---

## 5. Diffusion-Based and Generative Approaches

### 5.1 RFdiffusion2: Enzyme Design from Reaction Prompts

**Reference:** Institute for Protein Design (Baker Lab), December 2025. Published as "RFdiffusion2: efficient enzymes from prompts."

**Architecture:**
- Diffusion model that generates enzyme structures given a chemical reaction specification
- Handles non-protein small molecules (substrates, cofactors) as conditioning
- Directly positions catalytic side chains in the active site
- Solved 41/41 enzyme design challenges (vs. 16/41 for previous best)

**Performance:** Generated enzymes with catalytic proficiencies comparable to natural enzymes (first time for de novo design).

**Relevance to EnzymeForge:**
- While primarily a design tool (not prediction), RFdiffusion2 demonstrates that diffusion models understand enzyme-cofactor-substrate geometry
- **Pre-training idea:** Use RFdiffusion2-style denoising objective as pre-training for EnzymeForge's structure encoder. Train GearNet to denoise corrupted active site coordinates, forcing it to learn the geometric principles of enzyme catalysis
- RFdiffusion2's handling of non-protein molecules (cofactors, substrates) provides architectural inspiration for how cofactor features should be represented in the protein graph

---

## 6. New Benchmarks and Evaluation Frameworks

### 6.1 Summary of New Benchmarks Not in Existing Review

| Benchmark | Venue | Key Innovation | Relevance to EnzymeForge |
|-----------|-------|---------------|--------------------------|
| CARE | NeurIPS 2024 | Classification + Retrieval, OOD splits | Standardized evaluation, retrieval task |
| EC-Bench | Bioinformatics Advances 2026 | Unified evaluation pipeline | Reproducible comparisons |
| ReactZyme (expanded) | NeurIPS 2024 | 3 split regimes (already in review) | Reaction-similarity split analogous to MechSplit |

### 6.2 New Evaluation Metrics from EC-Bench

EC-Bench introduces several metrics beyond standard F1:
- **Efficiency metrics:** Training time, inference time, memory usage per prediction
- **Calibration metrics:** Expected calibration error (ECE) for prediction confidence
- **Coverage metrics:** Fraction of EC classes for which the model achieves >50% F1

**Relevance to EnzymeForge:** Reporting calibration and coverage metrics alongside F1 strengthens the paper, especially for the MechSplit benchmark where many EC classes will have few test examples.

---

## 7. Synthesis: Architectural Ideas Directly Integrable into EnzymeForge

### 7.1 High-Impact, Low-Effort Improvements

| Enhancement | Source | What to Change | Expected Benefit |
|------------|--------|---------------|-----------------|
| Replace MLP head with KAN | KAN-EC (npj AI 2025) | Final classifier layers | +15-34% F1, better interpretability |
| SaProt/ProstT5 3Di as input | SaProt (ICLR 2024), ProstT5 (2024) | Add 3Di token encoding pathway | Structure info without GearNet cost |
| Report on CARE + EC-Bench | CARE (NeurIPS 2024), EC-Bench (2026) | Evaluation only | Stronger baselines, reproducibility |

### 7.2 Medium-Effort Architecture Modifications

| Enhancement | Source | What to Change | Expected Benefit |
|------------|--------|---------------|-----------------|
| Virtual nodes at cofactor positions | VN-EGNN (J Cheminform 2025) | GearNet graph construction | More principled cofactor encoding |
| Bidirectional cross-attention (protein <-> cofactor) | EnzyCLIP, EasIFA, Prot2Chat | Replace BridgeNet concat-MLP | Better protein-cofactor interaction modeling |
| ProTrek function-aligned pre-training | ProTrek (Nature Biotech 2025) | Pre-training stage | Functional knowledge warm start |
| H-SCALE contrastive alignment | Prot2Text-V2 (NeurIPS 2025) | Add contrastive pre-training loss | Better generalization under low homology |

### 7.3 High-Effort but Potentially Transformative

| Enhancement | Source | What to Change | Expected Benefit |
|------------|--------|---------------|-----------------|
| ESM-3 as unified encoder | ESM-3 (Science 2025), STELLA | Replace ProtTrans/ESM-C + GearNet | Simplified architecture, native structure encoding |
| FGW-based contrastive alignment | FGW-CLIP (2025) | Pre-training loss function | Hierarchical domain alignment |
| Denoising pre-training (RFdiffusion2-style) | RFdiffusion2 (2025) | GearNet pre-training objective | Active site geometry understanding |
| Heterogeneous knowledge graph | ProtHGT (2025) | Add graph-level reasoning | Relational enzyme-cofactor-mechanism encoding |

### 7.4 Key Validation from Literature

**OneProt's finding that binding site features are the most impactful modality** is the strongest external validation for EnzymeForge's cofactor encoding hypothesis. This should be prominently cited in the paper.

**The KAN-EC result** (+34.2% macro-F1) suggests that the classifier head architecture matters as much as the encoder for long-tail EC prediction. This is an easy win for EnzymeForge.

**The convergence of SaProt, S-PLM, ProstT5, and MULAN** around structure-aware protein language models suggests that explicit 3D GNN processing (GearNet) may be increasingly redundant for capturing structural information. EnzymeForge's value proposition shifts from "structure-aware" to "cofactor-aware" -- the cofactor modality is the true differentiator.

---

## 8. Formal Citations (New Methods Only)

1. Hayes T, Rao R, et al. Simulating 500 million years of evolution with a language model. Science. 2025;385(6725):eads0018. doi:10.1126/science.ads0018

2. Su J, et al. SaProt: Protein Language Modeling with Structure-aware Vocabulary. ICLR 2024 Spotlight.

3. Wang D, et al. S-PLM: Structure-Aware Protein Language Model via Contrastive Learning Between Sequence and Structure. Advanced Science. 2025;12(5):2404212. doi:10.1002/advs.202404212

4. Su J, et al. A trimodal protein language model enables advanced protein searches. Nature Biotechnology. 2025. doi:10.1038/s41587-025-02836-0

5. Heinzinger M, et al. Bilingual language model for protein sequence and structure. NAR Genomics and Bioinformatics. 2024;6(4):lqae150. doi:10.1093/nargab/lqae150

6. Frolova D, et al. MULAN: multimodal protein language model for sequence and structure encoding. Bioinformatics Advances. 2025;5(1):vbaf117. doi:10.1093/bioadv/vbaf117

7. Interpretable Kolmogorov-Arnold networks for enzyme commission number prediction. npj Artificial Intelligence. 2025. doi:10.1038/s44387-025-00059-x

8. Flamant C, et al. OneProt: Towards multi-modal protein foundation models via latent space alignment. PLOS Computational Biology. 2025. doi:10.1371/journal.pcbi.1013679

9. Xiao Y, et al. ProteinGPT: Multimodal LLM for Protein Property Prediction and Structure Understanding. ICLR 2025 Spotlight. arXiv:2408.11363

10. Prot2Chat: protein large language model with early fusion of text, sequence, and structure. Bioinformatics. 2025. doi:10.1093/bioinformatics/btaf396

11. Prot2Text-V2: Protein Function Prediction with Multimodal Contrastive Alignment. NeurIPS 2025. arXiv:2505.11194

12. STELLA: Towards Protein Function Prediction with Multimodal LLMs Integrating Sequence-Structure Representations. arXiv:2506.03800. 2025.

13. A multimodal model for protein function prediction. Scientific Reports. 2025;15:10112. doi:10.1038/s41598-025-94612-y

14. ProtHGT: Heterogeneous Graph Transformers for Automated Protein Function Prediction. bioRxiv. 2025. doi:10.1101/2025.04.19.649272

15. Ballarini M, et al. VN-EGNN: E(3)- and SE(3)-Equivariant Graph Neural Networks with Virtual Nodes Enhance Protein Binding Site Identification. J Cheminformatics. 2025. doi:10.1186/s13321-025-01127-9

16. Predicting Enzyme pH Optima from Structure Using Equivariant Graph Neural Networks (pHoptNN). bioRxiv. 2026. doi:10.64898/2026.01.18.700076

17. Yang J, et al. CARE: a Benchmark Suite for the Classification and Retrieval of Enzymes. NeurIPS 2024. doi:10.5555/3737916.3738761

18. Saeedeh D, et al. EC-Bench: a benchmark for enzyme commission number prediction. Bioinformatics Advances. 2026. doi:10.1093/bioadv/vbag004

19. Fused Gromov-Wasserstein Contrastive Learning for Effective Enzyme-Reaction Screening. arXiv:2512.08508. 2025.

20. Mikhael JG, et al. CLIPZyme: Reaction-Conditioned Virtual Screening of Enzymes. arXiv:2402.06748. 2024.

21. EnzyCLIP: A Cross-Attention Dual Encoder Framework with Contrastive Learning for Predicting Enzyme Kinetic Constants. arXiv:2512.00379. 2025.

22. Pan T, et al. A geometric deep learning framework for genome-wide prediction of enzyme turnover number (KcatNet). Genome Biology. 2026. doi:10.1186/s13059-026-03986-3

23. Wang Z, et al. Robust enzyme discovery and engineering with deep learning using CataPro. Nature Communications. 2025;16:2736. doi:10.1038/s41467-025-58038-4

24. RFdiffusion2: efficient enzymes from prompts. Institute for Protein Design. December 2025.

25. EvolutionaryScale. ESM Cambrian (ESM-C): Revealing the mysteries of proteins with unsupervised learning. 2024.
