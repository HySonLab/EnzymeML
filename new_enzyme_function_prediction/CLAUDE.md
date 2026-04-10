# CLAUDE.md — EnzymeForge v2 (new_enzyme_function_prediction)

This subdirectory contains the v2 feature development for EnzymeForge. See `docs/` for the full literature review and implementation plans.

> **Tooling, notebook policy, data paths, and workflow etiquette are inherited from `../CLAUDE.md` (root).** Do not duplicate those rules here — read the root file first. This file only documents the v2-specific implementation directions and ablation matrix.

## Context

EnzymeForge v1 uses cofactor features from AlphaFill as catalytic context. Literature review (20 papers, 2024-2026) revealed that cofactors work because they bind near active sites -- direct active site annotations are more reliable. Three new directions target improving MechSplit F1 from 0.52 to 0.68.

## Implementation Directions

### Direction 1: Active Site Focus (highest priority)
Replace cofactor proxy with direct M-CSA catalytic residue annotations. Data sources: M-CSA database (1,004 entries), UniProt catalytic residue annotations (~15k), P2Rank predicted pockets (fallback). Expected: +10% F1 on MechSplit.

### Direction 2: 3Di Structural Alphabet
Replace/complement GearNet with Foldseek 3Di tokens processed by ProstT5. Addresses GearNet overfitting on MechSplit by encoding local geometry instead of global fold. Tools: `foldseek`, ProstT5 embeddings. Expected: comparable F1, -60% compute, +5% MechSplit.

### Direction 3: Homolog Mining
MMseqs2 consensus of top-50 SwissProt homolog EC annotations as additional features. Orthogonal to all other features. Tools: `mmseqs`. Expected: +4-10% F1, additive.

## 12-Experiment Ablation Matrix

See `docs/implementation_directions.md` for the full experiment design. Priority order: active site (exp 1-4) > 3Di (exp 5-6) > homologs (exp 7-8) > combinations (exp 9-12).

### Scaffolded experiments

| Exp | Name | Direction | Split | Status | Config | Report | Analysis |
|-----|------|-----------|-------|--------|--------|--------|----------|
| 4 | `active_site_mask` | 1 (active site) | MechSplit | **design locked** — feature source is the unified **ForgeAS** predictor (see `docs/forgeas_design.md`). Scaffolded 2026-04-09. | `enzymeforge/configs/active_site_mask.yaml` *(to be retargeted when implementation lands)* | `reports/active_site_mask/` | `scripts/analysis_active_site_mask.py` |

Scaffolds are created by `/new-experiment`. Update the status column as experiments progress: `planned → design locked → features → training → evaluated → reported`.

### Active site predictor: ForgeAS

The active-site feature for Direction 1 is produced by **ForgeAS**, a unified per-residue predictor that inherits:

- **Frozen ESM-2 650M backbone + contrastive head + MC dropout uncertainty** (from Squidly, eLife 2025)
- **Geometric residue GNN with RBF distance + local-frame edge features** (from GraphEC-AS, Nat. Commun. 2024)
- **EC-level triplet margin contrastive loss** (from SCREEN, JCIM 2023)
- **Dual-modal cross-attention fusion + multi-task training with a masked-LM regularizer** (new to ForgeAS)

ForgeAS satisfies the EnzymeForge v2 fairness constraint: at inference it consumes only sequence and structure, never curated annotation databases. M-CSA labels are used only for (a) training supervision, (b) validation oracle, (c) isotonic calibration on a held-out split — never as an input feature at inference.

Full design specification in `docs/forgeas_design.md`. Implementation follows milestones M1 (leakage filter) → M7 (EnzymeForge v2 integration) → M8 (ablation sweep) documented in §11 of that file.

## Code Layout

```
new_enzyme_function_prediction/
├── CLAUDE.md                  # This file
├── docs/                      # Literature review, positioning, implementation plans
│   ├── README.md
│   ├── literature_review.md
│   ├── paper_positioning.md
│   └── implementation_directions.md
├── data/                      # Downloaded/processed data (to be created)
│   ├── mcsa/                  # M-CSA catalytic residue annotations
│   ├── 3di/                   # Foldseek 3Di tokens
│   └── homologs/              # MMseqs2 search results
└── features/                  # Feature extraction scripts (to be created)
    ├── active_site.py         # M-CSA parsing, attention mask generation
    ├── structural_alphabet.py # Foldseek 3Di extraction, ProstT5 encoding
    └── homolog_mining.py      # MMseqs2 search, EC histogram features
```

## Key External Data Sources

| Source | URL/Tool | What We Need |
|--------|----------|-------------|
| M-CSA | `https://www.ebi.ac.uk/thornton-srv/m-csa/` | Catalytic residue annotations per EC |
| UniProt | `https://rest.uniprot.org/` | Catalytic residue annotations, active site features |
| Foldseek | CLI `foldseek` (`conda install -c bioconda foldseek`) | 3Di structural alphabet tokens from PDB |
| MMseqs2 | CLI `mmseqs` (`conda install -c bioconda mmseqs2`) | Homolog search against SwissProt |
| ProstT5 | HuggingFace `Rostlab/ProstT5` (~3GB) | Bilingual seq-3Di language model |
| P2Rank | GitHub `rdk/p2rank` (Java jar) | Predicted binding pockets (fallback) |

## Integration with EnzymeForge v1

New features plug into the existing architecture at these points:
- **Active site masks** -> `cofactor_proj` replacement or additional input to `BridgeNet`
- **3Di tokens** -> `structure_proj` replacement (swap GearNet for 3Di encoder)
- **Homolog features** -> concatenated to `BridgeNet` output before classifier

Model code lives in `enzymeforge/models/`. Config in `enzymeforge/configs/enzymeforge_config.yaml`. Training in `enzymeforge/train/train_enzymeforge.py`.

## Environment

- Python 3.10 (conda env: `enzymeml_venv_3.10`)
- PyTorch 2.6.0+cu124, CUDA available
- Biopython 1.85
- Key packages: torch, transformers, biopython, requests, pyyaml

## Relevant Global Bio Skills

Invoke with `/skill-name` when needed:
- `bio-structural-biology-alphafold-predictions` — AlphaFold structure download/analysis
- `bio-structural-biology-geometric-analysis` — PDB distance/angle calculations (active site sphere)
- `bio-structural-biology-structure-io` — Parse PDB/mmCIF with Biopython
- `bio-structural-biology-structure-navigation` — Navigate model/chain/residue/atom hierarchy
- `bio-database-access-uniprot-access` — UniProt REST API
- `bio-database-access-sequence-similarity` — PSI-BLAST, HMMER for homolog finding
- `bio-machine-learning-model-validation` — Nested CV, stratified splits
