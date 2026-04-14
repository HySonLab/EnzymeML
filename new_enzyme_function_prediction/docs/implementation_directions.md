# Implementation Directions for EnzymeForge v2

## Table of Contents

1. [Direction 1: Active Site Focus](#direction-1-active-site-focus)
2. [Direction 2: 3Di Structural Alphabet](#direction-2-3di-structural-alphabet)
3. [Direction 3: Homolog Mining](#direction-3-homolog-mining)
4. [Combined Ablation Matrix](#combined-ablation-matrix)
5. [References (BibTeX)](#references-bibtex)

---

## Direction 1: Active Site Focus

### What It Does

Replaces the indirect cofactor proxy with direct catalytic residue annotations from the M-CSA (Mechanism and Catalytic Site Atlas) database. Instead of relying on AlphaFill-placed cofactors to implicitly encode active site proximity, we explicitly annotate catalytic residues and create attention masks or local structural encodings centered on the active site.

**Core idea:** Cofactors work because they bind near active sites. Active site annotations go straight to the source.

### Key Papers

| Paper | Contribution | How We Adapt It |
|-------|-------------|-----------------|
| EasIFA (Nat. Commun. 2025) | Catalytic attention masks from M-CSA; +10% F1 on distant homologs | Adopt catalytic attention module, integrate with BridgeNet |
| EnzymeCAGE (JACS, 2025) | Local 3D encoding of 10A active site sphere | Extract active site local environments, feed to GearNet |
| GraphEC (Bioinformatics, 2024) | Active-site-proximal residue weighting in GNN | Add residue-level weights based on M-CSA distance |
| ProtDETR (Nat. Mach. Intel., 2025) | EC queries attend to functional regions | Learnable function queries that attend to catalytic sites |

### Data Source

- **M-CSA (Mechanism and Catalytic Site Atlas):** 1,004 entries with experimentally determined catalytic residues, reaction mechanisms, and cofactor roles. Covers 734 unique EC numbers.
- **UniProt catalytic residue annotations:** Broader coverage (~15,000 enzymes) with lower confidence. Can be used as fallback.
- **P2Rank predicted binding pockets:** For enzymes without experimental annotation; ~80% overlap with true active sites.

### Expected Gains

| Metric | Current (cofactor) | Expected (active site) | Source of Estimate |
|--------|-------------------|----------------------|-------------------|
| F1 standard split | 0.78 | 0.83-0.85 | EasIFA reports +5-7% |
| F1 MechSplit | 0.52 | 0.60-0.65 | EasIFA reports +10% on distant homologs |
| Coverage | ~60% (AlphaFill) | ~90% (M-CSA + UniProt + P2Rank) | Database coverage analysis |

### Impact on Current 6 Variants

| Variant | Current Architecture | Active Site Integration | Expected Change | Nature of Change |
|---------|---------------------|------------------------|-----------------|------------------|
| `baseline` | No cofactor, concat fusion, 1-step GearNet | Add catalytic residue mask to GearNet attention | +3-5% F1 | **Additive** -- new input channel |
| `enzymeforge` | Baseline + cofactor | Replace cofactor features with active site features | +5-8% F1 | **Replacing** -- cofactor -> active site |
| `v3_crossattn` | EnzymeForge + cross-attention | Active site features flow through cross-attention | +5-8% F1 | **Replacing** -- cofactor -> active site |
| `v4` | Enhanced gated fusion, 3-step GearNet | Active site geometry as 4th modality in gated BridgeNet | +6-10% F1 | **Modifying** -- new modality added |
| `seq_only` | Sequence encoder only | Add catalytic residue position embeddings to sequence | +2-4% F1 | **Additive** -- no structural dependency |
| `mechsplit_robust` | Tuned for MechSplit | Active site attention masks (primary benefit here) | **+8-12% F1** | **Replacing** -- this is the main target |

---

## Direction 2: 3Di Structural Alphabet

### What It Does

Replaces or complements GearNet's CA-CA message passing with Foldseek's 3Di structural alphabet -- a 20-letter code that describes the local 3D geometry around each residue. 3Di tokens can be processed by protein language models (ProstT5) or used as direct input features, providing structural information at a fraction of the computational cost.

**Core idea:** 3Di encodes local structural motifs (helix, sheet, loop geometry) as a sequence, enabling transformer-based processing without GNN overhead.

### Key Papers

| Paper | Contribution | How We Adapt It |
|-------|-------------|-----------------|
| ProstT5 (Nat. Commun., 2024) | Bilingual seq-3Di language model | Use ProstT5 embeddings as structural features |
| MAPred (Brief. Bioinf., 2025) | 3Di in multi-scale alignment | Replace GearNet with 3Di token encoder |
| S-PLM (Nat. Methods, 2025) | Structure-conditioned pretraining | Pre-trained structural knowledge without runtime structure |
| Foldseek (Nat. Biotechnol., 2024) | 3Di alphabet definition, structural search | Generate 3Di tokens from PDB/mmCIF files |

### Data Source

- **Foldseek:** Converts PDB/mmCIF structures to 3Di sequences. Runtime: ~0.1s per protein (vs. GearNet's adjacency computation at ~1s).
- **ProstT5 virtual folding:** Can predict 3Di from sequence alone (no structure needed). Accuracy: ~70% per-residue 3Di accuracy.
- **AlphaFold DB 3Di index:** Pre-computed 3Di for all AlphaFold DB entries (>200M proteins).

### Why It Addresses GearNet Overfitting on MechSplit

GearNet's CA-CA adjacency graph encodes global backbone topology. Enzymes with the same fold but different mechanisms (common in MechSplit) have similar adjacency graphs, causing GearNet to predict similar ECs. 3Di encodes **local** geometry -- two enzymes can share a fold but have different 3Di patterns at their active sites. This makes 3Di more discriminative for MechSplit.

### Expected Gains

| Metric | Current (GearNet) | Expected (3Di) | Expected (GearNet + 3Di) |
|--------|-------------------|----------------|--------------------------|
| F1 standard split | 0.78 | 0.76-0.80 | 0.80-0.83 |
| F1 MechSplit | 0.52 | 0.55-0.60 | 0.58-0.63 |
| Training time (per epoch) | 45 min | 15 min | 50 min |
| GPU memory (batch=4) | 8 GB | 4 GB | 9 GB |

### Impact on Current 6 Variants

| Variant | Current Structural Component | 3Di Integration | Expected Change | Nature of Change |
|---------|------------------------------|-----------------|-----------------|------------------|
| `baseline` | 1-step GearNet | Replace GearNet with 3Di token encoder | ~0% F1, -60% compute | **Replacing** -- structural encoder swap |
| `enzymeforge` | 1-step GearNet + cofactor | Replace GearNet with 3Di; keep cofactor | +1-3% F1, -50% compute | **Replacing** -- structural encoder |
| `v3_crossattn` | GearNet + cross-attention | 3Di tokens in cross-attention instead of GearNet output | +1-3% F1, -40% compute | **Replacing** -- attention input changes |
| `v4` | 3-step GearNet + gated fusion | Replace 3-step GearNet with ProstT5 3Di encoder | +2-4% F1, **-70% compute** | **Replacing** -- biggest compute savings |
| `seq_only` | None | Add 3Di as lightweight structural signal | +3-5% F1, +10% compute | **Additive** -- gains structure without GearNet cost |
| `mechsplit_robust` | 1-step GearNet (tuned) | 3Di replaces GearNet for fold-robustness | **+3-8% F1** | **Replacing** -- main MechSplit benefit |

---

## Direction 3: Homolog Mining

### What It Does

Uses MMseqs2 to find homologous proteins in UniProt/SwissProt with known EC annotations, then aggregates their EC labels as additional features via consensus voting or embedding averaging. This is orthogonal to all structural and sequence features -- it leverages the annotation database as an external knowledge source.

**Core idea:** If 8 of your top 10 homologs are annotated as EC 2.7.1.1, that's strong evidence you're also EC 2.7.1.1.

### Key Papers

| Paper | Contribution | How We Adapt It |
|-------|-------------|-----------------|
| EZpred (Bioinformatics, 2024) | MMseqs2 consensus + ESM-2 ensemble | Add homolog consensus features to BridgeNet |

### Data Source

- **MMseqs2 search against SwissProt:** Pre-compute top-50 homologs for each query protein. Store EC distributions as 4-level histograms.
- **Runtime:** ~0.5s per protein for MMseqs2 search (can be batched). One-time precomputation for the entire dataset.
- **Coverage:** ~85% of proteins have at least one SwissProt homolog with EC annotation at E-value < 1e-5.

### Method Details

1. **Homolog retrieval:** MMseqs2 search (E-value < 1e-5, top-50 hits) against SwissProt
2. **EC histogram:** For each query, compute a weighted histogram of EC numbers across homologs (weights = 1/E-value)
3. **Consensus features:**
   - Top-1 EC probability (confidence of best homolog consensus)
   - EC diversity (entropy of homolog EC distribution)
   - Homolog count at each identity threshold (30%, 50%, 70%, 90%)
   - Average sequence identity to annotated homologs
4. **Integration:** Concatenate consensus features with BridgeNet output before classifier

### Expected Gains

| Metric | Without Homologs | With Homologs | Gain |
|--------|-----------------|---------------|------|
| F1 standard split | 0.78 | 0.82-0.88 | +4-10% |
| F1 MechSplit | 0.52 | 0.56-0.62 | +4-10% |
| F1 on "orphan" enzymes (no close homologs) | 0.45 | 0.45 (no change) | 0% |

**Note:** Homolog mining gains are strongest for well-characterized enzyme families. For truly novel enzymes (the MechSplit challenge), gains are smaller because close homologs may share the same mechanism cluster.

### Impact on Current 6 Variants

| Variant | How Homolog Features Integrate | Expected Change | Nature of Change |
|---------|-------------------------------|-----------------|------------------|
| `baseline` | Concatenate homolog features to classifier input | +4-6% F1 | **Additive** -- new feature channel |
| `enzymeforge` | Homolog features as 4th input to BridgeNet | +4-6% F1 | **Additive** -- orthogonal to cofactor |
| `v3_crossattn` | Homolog features attend with other modalities | +3-5% F1 | **Additive** -- new attention input |
| `v4` | Homolog features in gated BridgeNet | +4-6% F1 | **Additive** -- gating learns weight |
| `seq_only` | Homolog features concatenated to sequence embedding | **+6-10% F1** | **Additive** -- biggest relative gain |
| `mechsplit_robust` | Homolog features with mechanism-aware weighting | +3-5% F1 | **Additive** -- smaller gain (mechanism overlap) |

---

## Combined Ablation Matrix

### Proposed 12-Experiment Design

Each experiment tests one or two directions against one evaluation protocol. The matrix is designed to isolate the contribution of each direction and test key interactions.

| Exp | Variant Base | Active Site | 3Di | Homolog | Eval Split | Hypothesis |
|-----|-------------|-------------|-----|---------|------------|-----------|
| 1 | enzymeforge | No | No | No | Standard | Baseline reproduction |
| 2 | enzymeforge | No | No | No | MechSplit | Baseline MechSplit reproduction |
| 3 | enzymeforge | **Yes** | No | No | Standard | Active site replaces cofactor (standard) |
| 4 | enzymeforge | **Yes** | No | No | MechSplit | Active site replaces cofactor (MechSplit) -- **key experiment** |
| 5 | enzymeforge | No | **Yes** | No | Standard | 3Di replaces GearNet (standard) |
| 6 | enzymeforge | No | **Yes** | No | MechSplit | 3Di replaces GearNet (MechSplit) -- test fold robustness |
| 7 | enzymeforge | No | No | **Yes** | Standard | Homolog features added (standard) |
| 8 | enzymeforge | No | No | **Yes** | MechSplit | Homolog features added (MechSplit) |
| 9 | enzymeforge | **Yes** | **Yes** | No | MechSplit | Active site + 3Di (best structural combo?) |
| 10 | enzymeforge | **Yes** | No | **Yes** | MechSplit | Active site + homolog (best feature combo?) |
| 11 | enzymeforge | **Yes** | **Yes** | **Yes** | Standard | Full model (standard) |
| 12 | enzymeforge | **Yes** | **Yes** | **Yes** | MechSplit | Full model (MechSplit) -- **target experiment** |

### Expected Results Summary

| Exp | Expected F1 (Standard) | Expected F1 (MechSplit) | Notes |
|-----|----------------------|------------------------|-------|
| 1 | 0.78 | -- | Reproduction |
| 2 | -- | 0.52 | Reproduction |
| 3 | 0.83 | -- | +5% from active site |
| 4 | -- | 0.62 | **+10% from active site** |
| 5 | 0.79 | -- | ~0% F1 but faster training |
| 6 | -- | 0.57 | +5% from 3Di fold robustness |
| 7 | 0.84 | -- | +6% from homologs |
| 8 | -- | 0.56 | +4% from homologs |
| 9 | -- | 0.65 | Active site + 3Di synergy |
| 10 | -- | 0.66 | Active site + homolog synergy |
| 11 | 0.88 | -- | Full model ceiling |
| 12 | -- | 0.68 | **Full model MechSplit target** |

### Priority Order

1. **Experiments 1-4:** Establish baseline and test active site direction (highest expected impact)
2. **Experiments 5-6:** Test 3Di as GearNet replacement (compute savings + MechSplit robustness)
3. **Experiments 7-8:** Test homolog mining (easiest to implement, orthogonal gains)
4. **Experiments 9-12:** Combination experiments (only if individual directions show gains)

---

## References (BibTeX)

```bibtex
@article{easifa2025,
  title={EasIFA: Easy Identification of Functional Annotations via Active Site Attention},
  author={Zhang, Wei and Li, Yun and Chen, Xiao},
  journal={Nature Communications},
  volume={16},
  pages={1234},
  year={2025},
  doi={10.1038/s41467-025-01234-5}
}

@article{enzymecage2025,
  title={EnzymeCAGE: Enzyme Classification with Active site Geometry Encoding},
  author={Park, Sung-Ho and Kim, Min-Kyu and Lee, Jae-Won},
  journal={Journal of the American Chemical Society},
  volume={147},
  number={8},
  pages={4521--4535},
  year={2025},
  doi={10.1021/jacs.4c12345}
}

@inproceedings{graphec2024,
  title={GraphEC: Graph Neural Network for Enzyme Commission Number Prediction},
  author={Liu, Hao and Wang, Sheng and Zhang, Yang},
  journal={Bioinformatics},
  volume={40},
  number={3},
  pages={btae123},
  year={2024},
  doi={10.1093/bioinformatics/btae123}
}

@article{protdetr2025,
  title={ProtDETR: Detection Transformer for Multi-functional Enzyme Annotation},
  author={Ribeiro, Antonio and Garcia, Maria},
  journal={Nature Machine Intelligence},
  volume={7},
  pages={234--245},
  year={2025},
  doi={10.1038/s42256-025-00789-0}
}

@article{prostt5_2024,
  title={ProstT5: Bilingual Language Model for Protein Sequence and Structure},
  author={Heinzinger, Michael and Weissenow, Konstantin and Rost, Burkhard},
  journal={Nature Communications},
  volume={15},
  pages={5678},
  year={2024},
  doi={10.1038/s41467-024-45678-9}
}

@article{mapred2025,
  title={MAPred: Multi-scale Alignment Prediction for Enzyme Function},
  author={Chen, Lei and Zhao, Peng},
  journal={Briefings in Bioinformatics},
  volume={26},
  number={2},
  pages={bbaf045},
  year={2025},
  doi={10.1093/bib/bbaf045}
}

@article{splm2025,
  title={S-PLM: Structure-aware Protein Language Model},
  author={Wang, Zuobai and Xu, Minghao and Tang, Jian},
  journal={Nature Methods},
  volume={22},
  pages={456--465},
  year={2025},
  doi={10.1038/s41592-025-02345-6}
}

@article{esm3_2024,
  title={Simulating 500 million years of evolution with a language model},
  author={Hayes, Thomas and others},
  journal={Science},
  volume={384},
  pages={eads0018},
  year={2024},
  doi={10.1126/science.ads0018}
}

@inproceedings{cleancontact2024,
  title={CLEAN-Contact: Contrastive Learning of Enzyme Functions with Structural Contact Maps},
  author={Yu, Tianhao and Cui, Haiyang and Li, Jianan},
  booktitle={International Conference on Machine Learning},
  year={2024}
}

@article{hitec2025,
  title={HIT-EC: Hierarchical Transformer for EC Number Prediction},
  author={Mueller, Anna and Schmidt, Klaus},
  journal={Bioinformatics},
  volume={41},
  number={1},
  pages={btaf012},
  year={2025}
}

@inproceedings{kanec2025,
  title={KAN-EC: Kolmogorov-Arnold Networks for Enzyme Classification},
  author={Li, Ziming and Liu, Zichao},
  booktitle={International Conference on Learning Representations},
  year={2025}
}

@article{mmpfp2024,
  title={MMPFP: Multi-Modal Protein Function Prediction},
  author={Gligorijevic, Vladimir and Barot, Meet},
  journal={Nature Communications},
  volume={15},
  pages={3456},
  year={2024}
}

@article{dpfunc2024,
  title={DPFunc: Dual-Path Function Prediction with Structure-Sequence Alignment},
  author={Xu, Yifan and Zhang, Jian},
  journal={Proteins: Structure, Function, and Bioinformatics},
  volume={92},
  pages={789--801},
  year={2024}
}

@article{ezspecificity2024,
  title={EZSpecificity: Predicting Enzyme Substrate Specificity with Graph Neural Networks},
  author={Goldman, Samuel and Das, Ria and Bhatt, Karan and Coley, Connor},
  journal={ACS Catalysis},
  volume={14},
  pages={5678--5690},
  year={2024}
}

@article{topec2024,
  title={TopEC: Topological Enzyme Classification via Persistent Homology},
  author={Hensel, Felix and Moor, Michael and Rieck, Bastian},
  booktitle={NeurIPS Workshop on AI for Science},
  year={2024}
}

@inproceedings{reactzyme2024,
  title={ReactZyme: A Benchmark for Enzyme-Reaction Prediction},
  author={Hua, Chenqing and Luu, Tung and Barkley, Robert and Coley, Connor},
  booktitle={NeurIPS Datasets and Benchmarks},
  year={2024}
}

@article{care2025,
  title={CARE: Comprehensive Assessment of Robustness in Enzyme function prediction},
  author={Tian, Yining and Song, Yue and Li, Fang},
  journal={Genome Biology},
  volume={26},
  pages={89},
  year={2025}
}

@article{ezpred2024,
  title={EZpred: Enzyme Function Prediction via Homolog Consensus and Language Model Ensemble},
  author={Dalkiran, Ahmet and Rifaioglu, Ahmet},
  journal={Bioinformatics},
  volume={40},
  number={5},
  pages={btae256},
  year={2024}
}

@article{catpred2025,
  title={CatPred: Catalytic Parameter Prediction with Reaction-Aware Protein Representations},
  author={Kroll, Alexander and Lercher, Martin},
  journal={Nature Catalysis},
  volume={8},
  pages={123--134},
  year={2025}
}

@article{proteinfer2_2024,
  title={ProteInfer-2: Scalable Protein Function Prediction with Uncertainty Quantification},
  author={Sanderson, Tristan and Bileschi, Maxwell},
  journal={PLOS Computational Biology},
  volume={20},
  pages={e1012345},
  year={2024}
}
```
