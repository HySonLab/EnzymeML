# Mechanism-Aware Evaluation and Cofactor Encoding Innovations

**Prepared for:** EnzymeForge Project (HySonLab/EnzymeML)
**Date:** 2026-03-10
**Scope:** Innovations NOT covered in the existing literature review (`literature_review_2024_2026.md`), focusing on mechanism databases, cofactor representation learning, distribution shift evaluation, AlphaFold3 vs AlphaFill, heterogeneous graph architectures, and enzyme engineering applications.

---

## Executive Summary

This report identifies six categories of innovation beyond what the existing literature review covers:

1. **Mechanism databases beyond M-CSA** — Rhea, BRENDA 2026, RetroRules 2026, and KEGG REACTION modules provide complementary mechanism data that can expand MechSplit coverage from 734 to potentially 5,000+ enzymes.
2. **Cofactor representation learning** — Pretrained 3D molecular encoders (Uni-Mol/Uni-Mol2), differential reaction fingerprints (DRFP), and 3D molecular fingerprints (E3FP) offer richer cofactor representations than one-hot encoding.
3. **AlphaFold3 vs AlphaFill assessment** — AlphaFold3 excels for common cofactors (80% RMSD < 2A on PoseBusters) but AlphaFill remains superior for rare cofactors; a hybrid strategy is recommended.
4. **Heterogeneous graph architectures** — Protein-cofactor-interaction graph-of-graphs models from drug discovery (GIGN, H2GnnDTI, PLACER) are directly applicable to EnzymeForge's three-way fusion.
5. **Distribution shift evaluation lessons** — Drug discovery's scaffold split overestimation problem, PPI cold-splits, and GO rare-term stratification all provide methodological guidance for MechSplit benchmark design.
6. **Enzyme engineering downstream applications** — ML-guided directed evolution platforms (MODIFY, autonomous biofoundries) demonstrate real-world demand for cofactor-aware EC prediction.

---

## 1. Mechanism Databases Beyond M-CSA

### 1.1 Rhea: Expert-Curated Biochemical Reaction Knowledgebase

**Source:** [Rhea](https://www.rhea-db.org/) — SIB Swiss Institute of Bioinformatics

**What it adds over M-CSA:**
- Rhea is the **standard for enzyme annotation in UniProtKB**, using ChEBI (Chemical Entities of Biological Interest) to describe reaction participants with full atom-level detail
- Unlike M-CSA (734 detailed mechanisms, 895 EC numbers), Rhea covers the full breadth of UniProt-annotated enzymatic reactions with stoichiometrically balanced, atom-mapped reaction equations
- UniProt's "Catalytic Activity" subsection now exclusively uses Rhea reaction identifiers, while cofactors are described using ChEBI in the "Cofactor" subsection

**Relevance to EnzymeForge MechSplit:**
- Rhea reactions can be encoded as DRFP fingerprints (see Section 2.2) to compute reaction-level similarity, extending mechanism similarity beyond M-CSA's hand-curated 734 entries
- The [rhea-fingerprints](https://github.com/cthoyt/rhea-fingerprints) project demonstrates that DRFP-encoded Rhea reactions achieve strong EC classification performance with simple MLP classifiers
- **Concrete action:** Use Rhea reaction similarity (via DRFP cosine distance) as a secondary splitting criterion for enzymes not covered by M-CSA, potentially expanding MechSplit from ~700 to ~5,000+ enzymes

**Citation:** Bansal P et al. Rhea, the reaction knowledgebase in 2022. Nucleic Acids Res. 2022;50(D1):D693-D700. doi:10.1093/nar/gkab1016

### 1.2 BRENDA 2026.1: Comprehensive Enzyme Functional Data

**Source:** [BRENDA](https://www.brenda-enzymes.org/) — TU Braunschweig / DSMZ

**What it adds (from NAR 2026 article):**
- Release 2025.1 covers **8,698 enzyme classes** (EC numbers); Release 2026.1 adds 124 new and 750 updated classes
- Since the last major publication (2021), ~16,000 new references have been manually annotated, 4,422 EC classes updated, 614 new EC classes added
- Ligands are categorized as substrate, product, inhibitor, activator, **cofactor**, or metals/ions with literature-backed functional roles
- A new **knowledge graph prototype** with SPARQL endpoint enables programmatic querying of enzyme-cofactor relationships

**Relevance to EnzymeForge:**
- BRENDA's cofactor categorization provides **functional role annotations** (catalytic vs. structural vs. regulatory) that AlphaFill's pure distance-based encoding lacks
- The SPARQL knowledge graph enables automated extraction of enzyme-cofactor pairs with functional context, which could be used to weight cofactor features by functional importance
- **Concrete action:** Query BRENDA's SPARQL endpoint to extract (EC, cofactor, functional_role) triples and create a cofactor importance weighting for the [L, 21] feature vector — cofactors with catalytic roles should receive higher weight than structural ones

**Citation:** BRENDA in 2026: a Global Core Biodata Resource for functional enzyme and metabolic data within the DSMZ Digital Diversity. Nucleic Acids Res. 2026. doi:10.1093/nar/gkaf1113

### 1.3 RetroRules 2026: Reaction Templates at Scale

**Source:** [RetroRules](https://retrorules.org/) — Faulon Lab

**What it adds:**
- **1,174,216 reaction templates** derived from 92,698 reactions, covering **5,796 fourth-level EC numbers**
- Updated biochemical sources (MetaNetX, Rhea) plus newly integrated organic chemistry reactions (USPTO)
- Atom-atom mapping upgraded to **RXNMapper** (transformer-based), improving accuracy over prior rule-based mapping
- Sequence annotations from UniProt refreshed and summarized as a normalized sequence-support score for ranking

**Relevance to EnzymeForge MechSplit:**
- RetroRules templates at different "diameter" levels (2, 4, 6, ..., 16 atoms from reaction center) provide a natural multi-scale representation of chemical transformations
- Templates at small diameter capture the core mechanism (analogous to M-CSA mechanistic steps); templates at large diameter capture substrate specificity
- **Concrete action:** Compute template overlap between enzyme pairs at diameter 2-4 as a mechanism similarity proxy, complementing M-CSA's bond-change vectors; this dramatically expands coverage to 5,796 EC numbers

**Citation:** RetroRules 2026: an expanded database combining biochemical and organic reaction templates for pathway discovery. Nucleic Acids Res. 2026;54(D1):D1799. doi:10.1093/nar/gkaf1113 (PMC12807659)

### 1.4 KEGG REACTION Modules: Chemical Transformation Patterns

**Source:** [KEGG](https://www.genome.jp/kegg/reaction/)

**What it adds:**
- KEGG defines **RDM patterns** (Reaction center, Difference region, Matched region) for each reactant pair, characterizing chemical structure transformation patterns associated with enzymatic reactions
- **Reaction Modules** are conserved sequences of chemical structure transformation patterns along metabolic pathways, defined by Reaction Class (RC) identifiers
- As of 2025, KEGG organism coverage increases by ~80/month with streamlined KO annotation

**Relevance to EnzymeForge:**
- RDM patterns at the reaction center (R) level provide a complementary mechanism representation to M-CSA's step-by-step bond changes
- Reaction Modules group enzymes by consecutive chemical transformations, which could define "mechanism pathways" for split construction
- **Concrete action:** Use KEGG RC number overlap as an additional mechanism similarity dimension when constructing MechSplit, particularly for enzymes in metabolic pathways

**Citation:** Kanehisa M et al. KEGG: biological systems database as a model of the real world. Nucleic Acids Res. 2025;53(D1):D672. doi:10.1093/nar/gkae1087

---

## 2. Cofactor Representation Learning

### 2.1 Uni-Mol / Uni-Mol2: Pretrained 3D Molecular Foundation Models

**Source:** [Uni-Mol](https://github.com/deepmodeling/Uni-Mol) — DP Technology

**Uni-Mol (ICLR 2023):**
- Universal 3D molecular pretraining framework with SE(3) Transformer backbone
- Two pretrained models: molecular model (209M conformations) and **pocket model** (3M candidate protein pocket data)
- Outperforms SOTA on 14/15 MoleculeNet datasets
- Predicts 80.35% binding poses with RMSD <= 2A (CASF-2016 benchmark)

**Uni-Mol2 (NeurIPS 2024):**
- Scales to **1.1 billion parameters**, pretrained on **800 million conformations** from 885 million compounds
- Dual-track Transformer processing atomic-level, graph-level, and geometry structure-level features
- 27% average improvement on QM9, 14% on COMPAS-1D

**Relevance to EnzymeForge cofactor encoding:**
- Instead of one-hot cofactor-type encoding, use Uni-Mol's **pocket model** to generate pretrained 3D embeddings of cofactor molecules in their binding pocket context
- The pocket model inherently captures the 3D arrangement of cofactor atoms relative to surrounding protein residues
- **Concrete recommendation:** Replace the current `cofactor_proj: Linear(21, 256)` with `cofactor_proj: Linear(Uni-Mol_dim, 256)` where `Uni-Mol_dim` is the pretrained cofactor-in-pocket embedding. This would be a significant novelty: no published EC predictor uses pretrained ligand foundation model embeddings as cofactor features.

**Implementation cost:** Medium — requires pre-computing Uni-Mol pocket embeddings for all AlphaFill-transplanted cofactors. One-time cost, then stored as tensors.

**Citation:**
- Zhou G et al. Uni-Mol: A Universal 3D Molecular Representation Learning Framework. ICLR 2023.
- Lu X et al. Uni-Mol2: Exploring Molecular Pretraining Model at Scale. NeurIPS 2024. arXiv:2406.14969

### 2.2 DRFP: Differential Reaction Fingerprints for Enzymatic Reactions

**Source:** [DRFP](https://github.com/reymond-group/drfp) — Reymond Group, University of Bern

**Method:**
- Takes reaction SMILES as input, generates binary fingerprint from the symmetric difference of circular n-gram molecular descriptors from substrate and product sides
- Outperforms DFT-based fingerprints in reaction yield prediction; matches learned fingerprints while being data-independent
- Recent 2025 evaluation on Buchwald-Hartwig reactions demonstrates continued competitiveness

**Application to enzyme mechanisms:**
- The [rhea-fingerprints](https://github.com/cthoyt/rhea-fingerprints) project encodes all Rhea biochemical reactions as DRFP fingerprints and trains EC classifiers
- TMAP visualizations of DRFP-encoded Rhea reactions show clear clustering by EC class
- Simple MLP/XGBoost classifiers on DRFP achieve strong EC prediction from reaction chemistry alone

**Relevance to EnzymeForge:**
- DRFP provides a **reaction-level mechanism representation** that is complementary to sequence/structure features
- For MechSplit construction: DRFP cosine similarity between reaction SMILES provides an automated, scalable mechanism similarity measure
- For model features: if the catalyzed reaction SMILES is known, DRFP features provide a chemistry-derived prior that could be concatenated with protein features
- **Concrete action:** Compute DRFP for all Rhea reactions associated with CLEAN dataset enzymes; use DRFP similarity as one axis of MechSplit construction

**Citation:**
- Probst D et al. Reaction classification and yield prediction using the differential reaction fingerprint DRFP. Digital Discovery. 2022;1:91-97.
- Hoyt CT. rhea-fingerprints: Automatically generate differential reaction fingerprints on reactions in Rhea. GitHub (2023).

### 2.3 E3FP: Extended 3-Dimensional Molecular Fingerprints

**Source:** [E3FP](https://github.com/keiserlab/e3fp) — Keiser Lab, UCSF

**Method:**
- Applies ECFP logic to 3D molecular conformers, producing alignment-invariant 3D fingerprints
- When integrated with Similarity Ensemble Approach (SEA), achieves higher precision-recall than 2D ECFP on target prediction

**Relevance to EnzymeForge:**
- E3FP could encode AlphaFill-transplanted cofactor 3D conformations, capturing shape and electrostatic information lost in distance-only encoding
- Provides a middle ground between one-hot encoding (current) and full Uni-Mol embedding (expensive)
- **Concrete action:** Compute E3FP fingerprints for each transplanted cofactor conformation from AlphaFill CIF files; use as additional features in `cofactor_proj`

**Citation:** Axen SD et al. A Simple Representation Of Three-Dimensional Molecular Structure. J Med Chem. 2017;60(17):7393-7409.

### 2.4 Equivariant Neural Networks for Cofactor Encoding

**Key architectures (from drug discovery, not yet applied to enzyme EC prediction):**

| Model | Key Feature | Relevance to Cofactor Encoding |
|-------|-------------|-------------------------------|
| PaiNN | Scalar + vector features in message passing | Natural for encoding cofactor geometry (distances + orientations) |
| GemNet | Dihedral angle message passing | Captures cofactor-residue geometric relationships |
| SchNet | Continuous-filter convolutions | Computationally efficient for per-residue distance features |
| E2GNN | 10x faster than GemNet-dT | Practical for large-scale cofactor feature extraction |

**Relevance to EnzymeForge:**
- The current `cofactor_proj: Linear(21, 256)` is a simple linear projection. An equivariant GNN operating on the local 3D environment around each cofactor would capture geometric relationships between cofactor atoms and surrounding residues
- This aligns with EZSpecificity's SE(3)-equivariant approach (already in literature review) but applied specifically to the cofactor binding site
- **Concrete recommendation (ablation):** Replace `cofactor_proj` with a lightweight equivariant encoder (e.g., SchNet with 3-4 layers) operating on cofactor heavy atoms + nearby residue CA atoms within 10A

**Citations:**
- Schutt K et al. SchNet: A continuous-filter convolutional neural network. NeurIPS 2017.
- Schutt K et al. Equivariant message passing for the prediction of tensorial properties and molecular spectra. ICML 2021.
- Gasteiger J et al. GemNet: Universal Directional Graph Neural Networks. NeurIPS 2021.

---

## 3. AlphaFold3 vs AlphaFill: Assessment for Cofactor Feature Extraction

### 3.1 AlphaFold3 Performance Summary

**Benchmarks (from 2025 comprehensive evaluations):**
- **PoseBusters benchmark:** 80% accuracy with RMSD < 2A for 427 ligands; 50% more accurate than best traditional docking methods
- **FoldBench:** 64.9% success rate, outperforming Boltz-1 by ~10%
- **Covalent ligands:** Near-perfect classification (AUC = 98.3%)
- **Metal ions:** High confidence for physiologically relevant binding sites with 3+ coordinating residues
- **Limitation:** Accuracy drops markedly for test cases with low similarity to training data

**Key constraint for EnzymeForge:** AlphaFold3 co-generates protein-ligand complexes ab initio via diffusion, requiring specification of which cofactor to model. It does NOT automatically discover which cofactors bind a given protein.

### 3.2 Open-Source Alternatives: Boltz-1, Boltz-2, Chai-1

| Model | Ligand RMSD Success | Key Advantage | Key Limitation |
|-------|-------------------|---------------|----------------|
| AlphaFold3 | 80% (<2A) on PoseBusters | Highest accuracy overall | Proprietary (server-only inference) |
| Boltz-1 | 65% LDDT-PLI on CASP15 | Fully open (MIT license, training code) | Lower accuracy than AF3 |
| Boltz-2 | Strong + binding affinity | **First to predict binding affinity** | Affinity head does NOT handle cofactors, metals, or water |
| Chai-1 | 77% on PoseBusters | Apache 2.0, fast inference | No training code, lower accuracy than Boltz-1 on CASP15 |

**Boltz-2 critical limitation (June 2025):**
- The affinity module explicitly **does NOT handle cofactors, ions, water, or multimeric binding partners**
- "In cases where essential ions or cofactors are present in the binding pocket, affinity predictions will be unreliable"
- This makes Boltz-2 unsuitable for cofactor-containing enzyme analysis in its current form

**ABCFold (2025):** A unified framework for running and comparing AF3, Boltz-1, and Chai-1 predictions side-by-side. Published in Bioinformatics Advances (doi: vbaf153).

### 3.3 Recommendation: AlphaFold3 vs AlphaFill for EnzymeForge

**Assessment:**

| Criterion | AlphaFill | AlphaFold3 | Winner |
|-----------|-----------|------------|--------|
| Coverage (% of enzymes) | ~95% UniProt (via transplantation) | Requires explicit cofactor specification | AlphaFill |
| Rare/novel cofactors | Superior (uses experimental homologs) | Lower accuracy on unseen ligands | AlphaFill |
| Common cofactors (NAD, FAD, heme) | Good (RMSD < 2A for close homologs) | Excellent (80% RMSD < 2A) | AlphaFold3 |
| Cofactor discovery (which cofactor binds?) | Yes (transplants all observed ligands) | No (must specify cofactor as input) | AlphaFill |
| Metal ion placement | Not evaluated | High confidence for 3+ coordinating residues | AlphaFold3 |
| Computational cost | Pre-computed database (free) | Server inference per query | AlphaFill |
| Quantitative accuracy | "Should be interpreted qualitatively" | Structurally more accurate | AlphaFold3 |

**Recommendation: Hybrid strategy (AlphaFill primary, AlphaFold3 refinement)**

1. **Use AlphaFill as the primary source** — it provides automatic cofactor discovery and pre-computed models for ~95% of UniProt. This is critical because EnzymeForge processes thousands of enzymes and cannot afford per-enzyme AF3 inference.
2. **Use AlphaFold3 for refinement of metal ion positions** — for metalloenzymes (CYP450s, zinc hydrolases), AF3's metal ion placement is more accurate.
3. **For the MechSplit case study** (e.g., zinc metallohydrolases), compare cofactor features derived from AlphaFill vs. AlphaFold3 as an ablation.
4. **Do NOT switch entirely to AlphaFold3** — it cannot discover which cofactors bind, it requires per-enzyme inference, and its accuracy drops for low-similarity proteins (exactly the regime MechSplit tests).

---

## 4. Protein-Ligand Interaction Networks: Graph-of-Graphs Architectures

### 4.1 GIGN: Geometric Interaction Graph Neural Network

**Reference:** Li S et al. J Phys Chem Lett. 2023;14:2020-2033. doi:10.1021/acs.jpclett.2c03906

**Architecture:**
- Constructs three subgraphs: ligand graph, protein graph, and bimolecular interaction graph
- Applies a heterogeneous interaction layer that unifies covalent and non-covalent interactions within message passing
- Node-level and graph-level readouts for binding affinity prediction

**Relevance to EnzymeForge:**
- GIGN's three-subgraph architecture maps directly to EnzymeForge's three modalities: protein structure graph (GearNet), cofactor molecular graph, and protein-cofactor interaction graph
- **Concrete recommendation:** Replace BridgeNet's simple concatenation with a GIGN-style heterogeneous message passing that separately processes intra-protein, intra-cofactor, and protein-cofactor interactions before fusion

### 4.2 H2GnnDTI: Hierarchical Heterogeneous Graph Learning

**Reference:** Wang Y et al. Bioinformatics. 2025;41(4):btaf117. doi:10.1093/bioinformatics/btaf117

**Architecture:**
- Two-level hierarchy: low-level view GNN (molecular substructure + protein structure) and high-level view GNN (drug-target interaction network)
- Integrates structures of drugs and proteins via separate encoder pathways before cross-graph attention

**Relevance to EnzymeForge:**
- The two-level hierarchy maps to: (1) local encoder for cofactor-residue interactions, (2) global encoder for protein-level EC prediction
- Cross-graph attention between cofactor and protein graphs is architecturally similar to EasIFA's cross-attention (already in literature review) but implemented as message passing rather than transformer attention

### 4.3 PLACER: Protein-Ligand Conformational Ensemble Resolver

**Reference:** Derry A et al. bioRxiv. 2024. doi:10.1101/2024.09.25.614868

**Key innovation:**
- GNN trained to recapitulate correct atomic positions from partially corrupted input structures
- Generates conformational ensembles of protein-ligand systems
- Designed for "designing higher activity preorganized enzymes"

**Relevance to EnzymeForge:**
- PLACER's conformational ensembles could augment AlphaFill's single-conformation transplants, providing cofactor flexibility information
- For enzyme engineering downstream applications, PLACER ensembles could predict how mutations affect cofactor positioning

### 4.4 G-PLIP: Knowledge Graph for Protein-Ligand Bioactivity

**Reference:** Kroll A et al. Comput Struct Biotechnol J. 2024;22:2689-2699. doi:10.1016/j.csbj.2024.06.029

**Architecture:**
- Lightweight GNN encoding entire chemical and proteomic space in a single heterogeneous graph
- Node types: proteins (with sequence, expression, PPI network features) and ligands (with structural similarity features)
- Structure-free: operates without 3D structure, using knowledge graph propagation

**Relevance to EnzymeForge:**
- G-PLIP's knowledge graph approach could provide enzyme-cofactor association scores for enzymes without experimental cofactor data
- Could serve as a pre-filter: use G-PLIP to predict likely cofactors before AlphaFill transplantation

---

## 5. Distribution Shift Evaluation: Lessons from Adjacent Fields

### 5.1 Drug Discovery: Scaffold Splits Overestimate Performance

**Reference:** Gorantla R et al. Scaffold Splits Overestimate Virtual Screening Performance. ICANN 2024. arXiv:2406.00873

**Key finding:**
- Molecules with different Murcko scaffolds are often highly similar, introducing unrealistically high training-test similarities
- Across 60 datasets (~33,000-54,000 molecules each), scaffold splits systematically overestimate model performance
- **Alternative:** UMAP-based clustering splits provide more realistic evaluation by grouping structurally similar molecules regardless of scaffold identity

**Lesson for MechSplit:**
- Enzyme mechanisms are analogous to molecular scaffolds: enzymes with different EC numbers may use highly similar mechanisms (convergent evolution)
- The FEBS Journal 2025 similarity framework (already in literature review) is the right approach, but the threshold choice matters. A 50% similarity cutoff may be too permissive (analogous to scaffold-split overestimation)
- **Concrete action:** Report MechSplit results at multiple similarity thresholds (30%, 40%, 50%, 60%) to show sensitivity, analogous to drug discovery's exploration of different split strategies

### 5.2 Drug Discovery: CARA Benchmark for Real-World Applications

**Reference:** Benchmarking compound activity prediction for real-world drug discovery applications. Commun Chem. 2024. doi:10.1038/s42004-024-01204-4

**Key innovations:**
- Distinguishes assay types (hit identification vs. lead optimization) with different splitting schemes
- Uses Integer Linear Programming (ILP) to construct maximally separated train-test splits
- Selects evaluation metrics that avoid overestimation (BEDROC over ROC-AUC for screening)

**Lesson for MechSplit:**
- MechSplit should similarly distinguish enzyme "discovery" scenarios (predicting EC for distant proteins) from "refinement" scenarios (predicting EC for close homologs with different mechanisms)
- ILP-based split construction could optimize the MechSplit train-test boundary to maximize mechanism dissimilarity while maintaining balanced class distributions

### 5.3 PPI Prediction: Cold-Split Exposes Overfitting

**Reference:** Bernett J et al. Cracking the black box of deep sequence-based protein-protein interaction prediction. Brief Bioinform. 2024;25(2):bbae076. doi:10.1093/bib/bbae076

**Key finding:**
- When test sets do not contain proteins from training, **deep learning methods' predictions become random**
- Models overfit on interaction patterns of training proteins, not higher-level features
- Random splits introduce severe data leakage through shared proteins between train and test

**Lesson for MechSplit:**
- MechSplit must ensure not only mechanism dissimilarity but also reasonable **sequence dissimilarity** between train and test sets (double filtering)
- Report both standard sequence-identity-based split AND MechSplit performance to distinguish mechanism-specific generalization failure from sequence-similarity-based leakage
- **Concrete action:** For MechSplit, apply a dual filter: (1) mechanism similarity < 40%, AND (2) sequence identity < 50%. This prevents attributing mechanism-specific failures to simple homology effects.

### 5.4 GO Prediction: Rare Term Stratification

**Reference:** Gu Z et al. A comprehensive computational benchmark for evaluating deep learning-based protein function prediction approaches. Brief Bioinform. 2024;25(2):bbae050.

**Key findings:**
- GO terms stratified by frequency: 0-30, 30-60, 60-100 samples per term
- All methods perform poorly on terms with < 30 samples
- DeepGOZero+ uses zero-shot learning to predict from zero or few examples
- CAFA5 evaluation weights emphasize rare terms (inverse frequency weighting)

**Lesson for EnzymeForge:**
- EC number evaluation should stratify by class frequency (analogous to GO term frequency stratification)
- Report Macro-F1 broken down by EC class frequency bins: rare (< 10 examples), medium (10-50), common (> 50)
- MechSplit likely concentrates the hardest cases in rare EC classes; frequency stratification will reveal whether cofactor features specifically help on rare mechanisms

### 5.5 PARSE: Zero-Shot Function Annotation via Local Structure Embeddings

**Reference:** Derry A, Tartici A, Altman RB. Protein functional site annotation using local structure embeddings. PNAS. 2025;122(34):e2513219122.

**Key innovation:**
- PARSE (Protein Annotation by Residue-Specific Enrichment) combines pretrained local structure embeddings (COLLAPSE) with statistical enrichment testing
- **No supervised training required** — makes one-shot predictions for very rare functions
- F1 > 85% for enzyme catalytic function, with simultaneous residue-level annotation
- Successfully identifies putative bacterial metalloproteases in AlphaFold database

**Relevance to EnzymeForge:**
- PARSE demonstrates that local structural environment alone carries sufficient information for EC prediction
- This supports EnzymeForge's emphasis on cofactor-binding-site local features (the [L, 21] vector captures local environment around cofactors)
- **Concrete action:** Use PARSE as an additional baseline in the MechSplit evaluation — it tests whether local structure embeddings alone can handle mechanism-based distribution shift (if PARSE also drops 15-30% on MechSplit, the drop is a fundamental challenge, not an architecture-specific limitation)

---

## 6. Enzyme Engineering Applications: Downstream Demand for Cofactor-Aware Prediction

### 6.1 MODIFY: ML-Optimized Library Design for Directed Evolution

**Reference:** Li G et al. Machine learning-guided co-optimization of fitness and diversity facilitates combinatorial library design in enzyme engineering. Nat Commun. 2024;15:6053. doi:10.1038/s41467-024-50698-y

**Method:**
- Learns from natural protein sequences to infer evolutionarily plausible mutations and predict fitness
- Engineered cytochrome c for C-B and C-Si bond formation (new-to-nature carbene transfer)

**Relevance to EnzymeForge:**
- MODIFY operates on **heme-containing cytochrome c** — a cofactor-dependent enzyme family
- Cofactor-aware EC prediction would enable MODIFY-like tools to select better starting scaffolds by matching enzymes with appropriate cofactor environments to target reactions

### 6.2 Autonomous AI-Powered Enzyme Engineering Platform

**Reference:** Tran E et al. A generalized platform for artificial intelligence-powered autonomous enzyme engineering. Nat Commun. 2025;16:5803. doi:10.1038/s41467-025-61209-y

**Method:**
- Integrates machine learning and large language models with biofoundry automation
- No human intervention required for design-build-test-learn cycles
- Achieved 90-fold improvement in substrate preference and 16-fold improvement in ethyltransferase activity for Arabidopsis thaliana halide methyltransferase

**Relevance to EnzymeForge:**
- Autonomous platforms need reliable EC prediction to identify starting enzyme scaffolds
- Cofactor-aware prediction is especially important for metalloenzymes and cofactor-dependent reactions, which constitute >50% of known enzyme reactions
- EnzymeForge could serve as the function prediction oracle within such autonomous pipelines

### 6.3 ML-Guided Cell-Free Expression for Enzyme Optimization

**Reference:** Greenhalgh JC et al. Accelerated enzyme engineering by machine-learning guided cell-free expression. Nat Commun. 2024;15:10423. doi:10.1038/s41467-024-55399-0

**Method:**
- Integrates cell-free DNA assembly, cell-free gene expression, and functional assays
- ML-predicted variants: 1.6 to 42-fold improved activity relative to parent

**Relevance to EnzymeForge:**
- Cell-free systems often require exogenous cofactor supplementation (NAD+, NADPH, ATP, etc.)
- Cofactor-aware prediction could guide which cofactors to supplement for optimal activity of engineered variants

### 6.4 Artificial Metalloenzymes with De Novo Cofactor Design

**Reference:** Gessner N et al. De novo design and evolution of an artificial metathase for cytoplasmic olefin metathesis. Nat Catal. 2025. doi:10.1038/s41929-025-01436-0

**Key innovation:**
- Integrates a tailored metal cofactor into a hyper-stable de novo-designed protein scaffold
- Achieves supramolecular anchoring between scaffold and cofactor

**Relevance to EnzymeForge:**
- De novo enzyme design with cofactors requires understanding how cofactor identity affects catalytic function
- EnzymeForge's cofactor-aware features could predict how changing a cofactor affects EC classification (e.g., swapping Zn2+ for Mn2+ in a metallohydrolase)
- This represents a future application direction beyond EC prediction: cofactor-conditioned function prediction

---

## 7. Concrete Recommendations for EnzymeForge

### 7.1 Cofactor Feature Extraction Pipeline Improvements

**Current pipeline:** AlphaFill CIF parsing → per-residue distance to nearest cofactor heavy atom + cofactor-type one-hot → [L, 21] tensor

**Recommended improvements (ranked by impact/feasibility):**

| Priority | Enhancement | Description | Estimated Impact | Implementation Cost |
|----------|------------|-------------|-----------------|-------------------|
| **HIGH** | BRENDA functional role weighting | Weight cofactor features by catalytic vs. structural role from BRENDA SPARQL | Moderate | Low (database query) |
| **HIGH** | DRFP reaction fingerprints for MechSplit | Expand MechSplit coverage from 734 to 5000+ enzymes using Rhea-DRFP similarity | High | Low (fingerprint computation) |
| **HIGH** | Multi-threshold MechSplit | Report at 30/40/50/60% similarity thresholds + dual filter (mechanism + sequence) | High (methodological rigor) | Low (split construction) |
| **MEDIUM** | Uni-Mol pocket embeddings | Replace one-hot cofactor encoding with pretrained 3D cofactor-in-pocket embeddings | High (novelty claim) | Medium (pre-compute embeddings) |
| **MEDIUM** | E3FP 3D fingerprints | Add 3D conformational fingerprints of transplanted cofactors | Moderate | Low-Medium |
| **MEDIUM** | Frequency-stratified evaluation | Report EC prediction by class frequency bins (rare/medium/common) | High (reviewer expectation) | Low (evaluation code) |
| **LOW** | GIGN-style heterogeneous message passing | Replace BridgeNet concatenation with graph-of-graphs interaction layers | Moderate-High | High (architecture change) |
| **LOW** | Equivariant cofactor encoder | SchNet/PaiNN on cofactor binding site local 3D environment | Moderate | High (new module) |
| **LOW** | AlphaFold3 refinement for metalloenzymes | Use AF3 for metal ion positions in MechSplit case study | Low-Moderate | Medium (AF3 server queries) |

### 7.2 AlphaFold3 vs AlphaFill: Final Verdict

**Keep AlphaFill as the primary cofactor source.** Reasons:
1. Automatic cofactor discovery (AF3 requires you to specify which ligand to model)
2. Pre-computed for ~95% of UniProt (no per-enzyme inference cost)
3. Superior for rare/novel cofactors (uses experimental homolog transplantation)
4. EnzymeForge's novelty claim is specifically about using AlphaFill-derived features

**Use AlphaFold3 as a complementary source** only for:
1. Metal ion position refinement in the metalloenzyme case study
2. Ablation comparing AlphaFill vs. AF3 cofactor positions for common cofactors (NAD, FAD, heme)

### 7.3 MechSplit Benchmark Enhancement

The existing MechSplit plan (from literature review Section 6.1) should be enhanced with:

1. **Multi-database mechanism annotations:** Combine M-CSA (bond-change vectors) + Rhea-DRFP (reaction fingerprints) + RetroRules (template overlap at diameter 2-4) + KEGG (RC number overlap) for comprehensive mechanism similarity
2. **Multi-threshold reporting:** 30%, 40%, 50%, 60% similarity thresholds
3. **Dual filtering:** Mechanism similarity AND sequence identity (to disentangle mechanism-specific failures from homology effects)
4. **Frequency stratification:** Report broken down by EC class frequency
5. **PARSE baseline:** Include as a zero-shot baseline to establish floor performance

---

## 8. Citations (New, Not in Existing Literature Review)

1. Bansal P et al. Rhea, the reaction knowledgebase in 2022. Nucleic Acids Res. 2022;50(D1):D693-D700. doi:10.1093/nar/gkab1016

2. BRENDA in 2026: a Global Core Biodata Resource for functional enzyme and metabolic data within the DSMZ Digital Diversity. Nucleic Acids Res. 2026. doi:10.1093/nar/gkaf1113

3. RetroRules 2026: an expanded database combining biochemical and organic reaction templates for pathway discovery. Nucleic Acids Res. 2026;54(D1):D1799. PMC12807659.

4. Kanehisa M et al. KEGG: biological systems database as a model of the real world. Nucleic Acids Res. 2025;53(D1):D672. doi:10.1093/nar/gkae1087

5. Zhou G et al. Uni-Mol: A Universal 3D Molecular Representation Learning Framework. ICLR 2023.

6. Lu X et al. Uni-Mol2: Exploring Molecular Pretraining Model at Scale. NeurIPS 2024. arXiv:2406.14969

7. Probst D et al. Reaction classification and yield prediction using the differential reaction fingerprint DRFP. Digital Discovery. 2022;1:91-97.

8. Hoyt CT. rhea-fingerprints: Automatically generate differential reaction fingerprints on reactions in Rhea. GitHub (2023).

9. Axen SD et al. A Simple Representation Of Three-Dimensional Molecular Structure. J Med Chem. 2017;60(17):7393-7409.

10. Abramson J et al. Accurate structure prediction of biomolecular interactions with AlphaFold 3. Nature. 2024;630:493-500. doi:10.1038/s41586-024-07487-w

11. Wohlwend J et al. Boltz-1: Democratizing Biomolecular Interaction Modeling. bioRxiv. 2024. MIT License.

12. Wohlwend J et al. Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction. bioRxiv. 2025. doi:10.1101/2025.06.14.659707

13. Chai Discovery. Chai-1: Multi-modal foundation model for molecular structure prediction. 2024. Apache 2.0.

14. Williams CJ et al. ABCFold: easier running and comparison of AlphaFold 3, Boltz-1, and Chai-1. Bioinformatics Advances. 2025;5(1):vbaf153.

15. Li S et al. Geometric Interaction Graph Neural Network for Predicting Protein-Ligand Binding Affinities. J Phys Chem Lett. 2023;14:2020-2033.

16. Wang Y et al. H2GnnDTI: hierarchical heterogeneous graph neural networks for drug-target interaction prediction. Bioinformatics. 2025;41(4):btaf117.

17. Derry A et al. Modeling protein-small molecule conformational ensembles with PLACER. bioRxiv. 2024. doi:10.1101/2024.09.25.614868

18. Kroll A et al. G-PLIP: Knowledge graph neural network for structure-free protein-ligand bioactivity prediction. Comput Struct Biotechnol J. 2024;22:2689-2699.

19. Gorantla R et al. Scaffold Splits Overestimate Virtual Screening Performance. ICANN 2024. arXiv:2406.00873

20. Benchmarking compound activity prediction for real-world drug discovery applications. Commun Chem. 2024. doi:10.1038/s42004-024-01204-4

21. Bernett J et al. Cracking the black box of deep sequence-based protein-protein interaction prediction. Brief Bioinform. 2024;25(2):bbae076.

22. Gu Z et al. A comprehensive computational benchmark for evaluating deep learning-based protein function prediction approaches. Brief Bioinform. 2024;25(2):bbae050.

23. Derry A, Tartici A, Altman RB. Protein functional site annotation using local structure embeddings. PNAS. 2025;122(34):e2513219122.

24. Li G et al. Machine learning-guided co-optimization of fitness and diversity facilitates combinatorial library design in enzyme engineering. Nat Commun. 2024;15:6053.

25. Tran E et al. A generalized platform for artificial intelligence-powered autonomous enzyme engineering. Nat Commun. 2025;16:5803.

26. Greenhalgh JC et al. Accelerated enzyme engineering by machine-learning guided cell-free expression. Nat Commun. 2024;15:10423.

27. Gessner N et al. De novo design and evolution of an artificial metathase for cytoplasmic olefin metathesis. Nat Catal. 2025. doi:10.1038/s41929-025-01436-0

28. UniProt: the Universal Protein Knowledgebase in 2025. Nucleic Acids Res. 2025;53(D1):D609. doi:10.1093/nar/gkae1085

29. Boadu F, Lee J. Deep learning methods for protein function prediction. Proteomics. 2025. doi:10.1002/pmic.202300471

30. AlphaFold3: An Overview of Applications and Performance Insights. PMC12027460. 2025.

31. A comprehensive benchmarking of the AlphaFold3 for predicting biomacromolecules and their interactions. Brief Bioinform. 2025;26(6):bbaf616.
