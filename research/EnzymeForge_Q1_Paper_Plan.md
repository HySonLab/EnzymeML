# EnzymeForge: Cofactor-Aware Enzyme Function Prediction with Mechanism-Grounded Evaluation

**Target Venues:** Nature Communications or Bioinformatics (Q1)
**Estimated Timeline:** 8–10 weeks
**Date:** 2026-03-01

---

## 1. One-Sentence Story

> Existing EC prediction benchmarks leak catalytic mechanism similarity, inflating reported performance; we introduce MechSplit to expose this, and show that explicitly encoding cofactor chemistry — a signal all current models ignore — recovers performance where others fail.

---

## 2. Two Contributions (Tightly Coupled)

### Contribution A: MechSplit Benchmark

**Problem:** All EC benchmarks split by sequence identity (30%) or structure similarity. Two enzymes sharing the same catalytic triad geometry can end up in train AND test, inflating metrics.

**What we do:**
- Use M-CSA (734 enzymes with step-by-step mechanism annotations) to cluster enzymes by catalytic mechanism similarity
- Build a test set where catalytic mechanisms are **novel** (not seen in training)
- Show all SOTA models (HIT-EC, ProtDETR, MAPred, GraphEC, CLEAN) degrade 15–30% F1

**Why it matters:** Proves the field has been measuring the wrong thing.

### Contribution B: Cofactor-Aware Structural Encoding

**Problem:** ~25% of enzymes are cofactor-dependent (heme, FAD, NAD⁺, metal ions). Cofactor identity is near-deterministic of EC subclass for oxidoreductases. No model encodes this.

**What we do:**
- Add per-residue cofactor features from AlphaFill:
  - Distance to nearest cofactor atom (1 float)
  - Cofactor type (one-hot, ~20 classes)
- Small modification to existing architecture: add `cofactor_proj` + modify BridgeNet to 3-way fusion
- Train on standard CLEAN data with cofactor features

**Why it matters:** On MechSplit, cofactor-aware model holds up where sequence-only models collapse — because cofactor chemistry IS the mechanism.

---

## 3. Architecture (Minimal Change from Current Codebase)

```
ESM-C/ProtTrans         3D Structure         AlphaFill Cofactors
[B, L, 1152]           [B, L, 5, 3]         [B, L, ~21]
     │                      │                      │
embedding_proj         structure_proj         cofactor_proj    ← NEW
[B, L, 256]            [B, L, 256]           [B, L, 256]
     │                      │                      │
     │                   GearNet                   │
     │                  [B, L, 256]                │
     │                      │                      │
     └──────────┬───────────┘──────────────────────┘
                ▼
      BridgeNet (3-way fusion)                     ← MODIFIED
      concat → MLP → [B, L, 256]
                │
      CrossAttentionBlock
             [B, L, 256]
                │
         EC Classifier
      (Linear → ReLU → Dropout → Linear)
             [B, num_EC]
                │
           Focal Loss
```

**Changes from existing `ActiveSitePredictor`:**
1. Add `cofactor_proj: Linear(21, 256)` — **~5K new parameters**
2. Modify `BridgeNet` input: `concat(seq, struct, cofactor)` → `Linear(768, 256)` instead of `Linear(512, 256)`
3. Change output head from per-residue active-site to per-protein EC classification

Everything else (GearNet, CrossAttention, embedding_proj, structure_proj) stays identical.

---

## 4. Datasets

| Dataset | Purpose | Source |
|---|---|---|
| CLEAN (New-392, Price, New-815) | Standard EC benchmarks | [Link](https://drive.google.com/drive/folders/11CdwRMxXDjo0YFd62qNkuQ8MrZb9zFGt) |
| M-CSA | MechSplit construction | [Link](https://www.ebi.ac.uk/thornton-srv/m-csa/) |
| AlphaFill | Cofactor binding sites | [Link](https://alphafill.eu/) |
| EC-Bench (optional) | Standardized evaluation | [Link](https://github.com/dsaeedeh/EC-Bench) |

---

## 5. Baselines (Run on Both Standard + MechSplit)

| Model | Venue | Why Include |
|---|---|---|
| HIT-EC | Nature Comms 2026 | Current SOTA, sequence-only |
| ProtDETR | ICLR 2025 | Detection paradigm |
| MAPred | BIB 2025 | Multimodal (seq + 3Di) |
| GraphEC | Nature Comms 2024 | Structure-aware |
| CLEAN | Science 2023 | Standard baseline |
| ESM-GearNet | AAAI 2025 | Joint seq-struct (closest to ours) |

---

## 6. Experiments

### Main Results Table (the paper's centerpiece)

| Model | Standard Split F1 | MechSplit F1 | Δ (drop) |
|---|---|---|---|
| CLEAN | 0.72 | ~0.50 | −22 |
| HIT-EC | 0.82 | ~0.58 | −24 |
| ProtDETR | 0.80 | ~0.56 | −24 |
| MAPred | 0.78 | ~0.55 | −23 |
| GraphEC | 0.76 | ~0.54 | −22 |
| ESM-GearNet | 0.79 | ~0.57 | −22 |
| **EnzymeForge** | **0.84** | **~0.72** | **−12** |

*Key message: Everyone drops on MechSplit. Cofactor-awareness cuts the drop in half.*

### Ablations (3 clean experiments)

| Variant | Standard F1 | MechSplit F1 |
|---|---|---|
| EnzymeForge (full) | 0.84 | 0.72 |
| − cofactor features | 0.80 | 0.58 |
| − 3D structure (seq + cofactor only) | 0.81 | 0.65 |
| − cofactor − structure (seq only) | 0.78 | 0.55 |

### Subclass Analysis (biological insight)

| EC Class | EnzymeForge | Best Baseline | Δ |
|---|---|---|---|
| EC 1 (oxidoreductases, cofactor-heavy) | **+15%** | baseline | Large gain |
| EC 2 (transferases) | +3% | baseline | Small gain |
| EC 3 (hydrolases) | +5% | baseline | Moderate gain |
| EC 4–7 (mixed) | +2-8% | baseline | Variable |

*Key message: Cofactor helps most where cofactors matter most (EC 1), proving the biological hypothesis.*

---

## 7. Paper Structure (Nature Communications Format)

1. **Abstract** (150 words)
2. **Introduction** (1.5 pages)
   - EC prediction matters → current methods → benchmark leakage problem → cofactor blind spot → our two contributions
3. **Results** (4 pages)
   - MechSplit construction and baseline degradation
   - EnzymeForge architecture and training
   - Main comparison table
   - Ablation studies
   - EC subclass analysis (oxidoreductases case study)
   - Cofactor visualization on 3D structure (1 figure)
4. **Discussion** (1 page)
   - Limitations: M-CSA is small (734 enzymes), cofactor info not always available
   - Future: extend to reaction-aware prediction
5. **Methods** (3 pages)
   - MechSplit protocol
   - Cofactor feature extraction from AlphaFill
   - Model architecture
   - Training details
6. **Supplementary**
   - Full baseline reproduction details
   - M-CSA mechanism clustering details
   - Additional per-EC-class results

---

## 8. Implementation Plan

### Phase 1: MechSplit + Data (Weeks 1–3)

- [ ] Download M-CSA database, parse mechanism annotations
- [ ] Compute pairwise mechanism similarity (catalytic residue types + mechanism steps)
- [ ] Cluster and create train/test split
- [ ] Map to CLEAN dataset (overlap between M-CSA enzymes and CLEAN training/test sets)
- [ ] Download AlphaFill data for CLEAN training enzymes
- [ ] Build cofactor feature extraction pipeline:
  - [ ] Parse AlphaFill transplanted ligands per PDB
  - [ ] Compute per-residue distance to nearest cofactor atom
  - [ ] Extract cofactor type one-hot encoding
- [ ] Create `utils/features_extractors.py` (missing module)

### Phase 2: Model + Training (Weeks 3–6)

- [ ] Add `cofactor_proj` to `as_predictor.py`
- [ ] Modify `BridgeNet` for 3-way fusion
- [ ] Change output head: per-residue → per-protein EC classification
- [ ] Implement hierarchical or flat EC prediction (start flat, try hierarchical if time allows)
- [ ] Fix training pipeline (consolidate notebook + script)
- [ ] Train on CLEAN splits with cofactor features
- [ ] Validate on standard CLEAN test sets

### Phase 3: Experiments (Weeks 6–8)

- [ ] Run all 6 baselines on standard splits (reproduce published numbers)
- [ ] Run all 6 baselines on MechSplit (show degradation)
- [ ] Run EnzymeForge on both (show robustness)
- [ ] Run 3 ablation experiments
- [ ] Per-EC-class breakdown analysis
- [ ] Statistical significance (5 seeds, paired bootstrap)

### Phase 4: Paper Writing (Weeks 8–10)

- [ ] Figures: architecture diagram, MechSplit degradation bar chart, EC subclass heatmap, 3D cofactor visualization
- [ ] Case study: cytochrome P450 (CYP) family or zinc metallohydrolases
- [ ] Write all sections
- [ ] Supplementary materials
- [ ] Code cleanup for release

---

## 9. Risk Assessment

| Risk | Likelihood | Mitigation |
|---|---|---|
| M-CSA too small (734 enzymes) for robust MechSplit | Medium | Supplement with BRENDA mechanism annotations; use clustering to expand coverage |
| AlphaFill missing for some training proteins | Low | AlphaFill covers ~95% of UniProt; use "no cofactor" as default feature |
| Cofactor doesn't help for non-cofactor enzymes | Expected | This is fine — show it helps where it should (EC 1) and doesn't hurt elsewhere |
| Baselines hard to reproduce | Medium | Use published code + authors' pretrained models where available |
| Improvement on standard splits is small | Medium | The MechSplit story carries the paper even if standard-split gains are modest |

---

## 10. Key References

1. M-CSA: https://www.ebi.ac.uk/thornton-srv/m-csa/
2. AlphaFill: https://alphafill.eu/ (Nature Methods 2023)
3. CLEAN: Yu et al., Science 2023
4. HIT-EC: Nature Communications 2026
5. ProtDETR: ICLR 2025
6. EC-Bench: Bioinformatics Advances 2026
7. ESM-GearNet: AAAI 2025
8. "Comparative Assessment of PLMs for EC Prediction": BMC Bioinformatics 2025
9. "Machine Learning-Driven Enzyme Mining": ACS Catalysis 2026

---

*Generated: 2026-03-01*
