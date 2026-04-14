# Weekly Progress Report — March 21, 2026

**Project:** EnzymeForge — Cofactor-Aware Enzyme Function Prediction
**Student:** Han Le
**Target venue:** Nature Communications

---

## 1. Summary

This week focused on completing the core implementation, launching baseline training experiments, and validating the data pipeline. All major code components (model architecture, training pipeline, evaluation framework, data infrastructure) are now implemented and tested. Two main training runs (baseline and EnzymeForge variants) are actively running on the standard split.

---

## 2. Completed This Week

### 2.1 Model Architecture (100% complete)
- Implemented **9 model variant presets** covering all planned ablations and enhancements:
  - `baseline` (no cofactor), `enzymeforge` (+ cofactor), `enhanced` (gated fusion, 3-step GearNet)
  - `enzymeforge_v3_crossattn` (true cross-attention, Q=protein, K/V=cofactor)
  - `enzymeforge_v3_film` (FiLM-based cofactor modulation)
  - `enzymeforge_v3_full` (all enhancements — target for paper)
- Added three new attention modules in `components.py`:
  - **CofactorCrossAttention**, **CofactorFiLM**, **CofactorAwarePooling**
- Smoke tests passing for all 9 variants (20+ tests in `tests/test_smoke.py`)

### 2.2 Data Infrastructure (100% complete)
- All processed artifacts verified:
  - 74,724 protein embeddings (ESM-C, 1152-dim, lazy-loaded from `embeddings_pt/`)
  - ~120K enzyme records, 5,106 EC classes
  - 3D structures, cofactor features [L, 21] from AlphaFill
  - MechSplit benchmark (734 M-CSA enzymes)
- Created **data integrity audit** notebook (`09_data_integrity_audit.ipynb`)
- Created **MechSplit sensitivity** notebook (`10_mechsplit_sensitivity.ipynb`)

### 2.3 Training Experiments (In Progress)

| Run | Variant | Split | Epoch | Best F1 | Status |
|-----|---------|-------|-------|---------|--------|
| baseline_standard_seed_42 | baseline | standard | ~27/100 | 0.2087 | Running |
| enzymeforge_standard_seed_42 | enzymeforge | standard | ~27/100 | 0.2099 | Running |
| baseline_standard_seed_123 | baseline | standard | early | — | Running |
| enhanced_mechsplit | enhanced | mechsplit | done | — | Complete |

- Note: F1 ~0.21 is reasonable given 5,106 classes; convergence is still ongoing.

### 2.4 Autoresearch Framework
- Ran 5 autonomous experiments (15-min time budget each)
- Identified numerical stability issues (NaN from AMP, logit clamping fix applied)
- Best autoresearch F1 = 0.000025 — significantly lower than main training (0.21), indicating a data pipeline discrepancy in the autoresearch harness that needs debugging

### 2.5 Literature Review Update
- Updated literature review (`literature_review_UPDATE_2026_03.md`) confirming novelty:
  - **DISCODE (2025)**: Predicts cofactor preference but does NOT use it for EC prediction
  - **EC-Bench (2026)**: Notes all current benchmarks use permissive splits — validates our MechSplit contribution
  - No competing work on mechanism-aware benchmarks or AlphaFill-based cofactor encoding

---

## 3. Key Results So Far

- **Cofactor adds marginal improvement early in training**: EnzymeForge (F1=0.2099) vs baseline (F1=0.2087) — gap expected to widen with convergence
- **MechSplit benchmark constructed and validated**: 734 enzymes clustered by catalytic mechanism from M-CSA
- **Architecture validated**: Forward pass, loss computation, and gradient flow confirmed for all variants

---

## 4. Challenges & Blockers

| Issue | Impact | Planned Fix |
|-------|--------|-------------|
| Autoresearch F1 ~1000x lower than main training | Cannot use for hyperparameter search | Debug data normalization in `autoresearch/prepare.py` |
| AMP training causes NaN gradients | Cannot use mixed precision | Disabled AMP; investigate gradient scaling |
| Training speed (~2 epochs/hour, bs=4) | 100 epochs ≈ 50 hours per run | Consider gradient accumulation for larger effective batch |
| CSV log files have only headers | Cannot plot training curves | Check epoch-completion logging |

---

## 5. Plan for Next Week

### Priority 1 — Complete Baseline Experiments
- [ ] Let `baseline_standard_seed_42` and `enzymeforge_standard_seed_42` converge
- [ ] Launch seed 123 and seed 0 for both variants (for statistical significance)
- [ ] Collect final standard-split metrics (accuracy, macro-F1, F1-max, top-k)

### Priority 2 — MechSplit Experiments
- [ ] Launch baseline + enzymeforge + enhanced on MechSplit split
- [ ] Compare standard vs MechSplit F1 drop (target: baselines drop 15-30%, EnzymeForge drops <12%)

### Priority 3 — Ablation Studies
- [ ] Run `seq_only`, `seq_cofactor_only` ablation variants
- [ ] Quantify per-modality contribution (sequence vs structure vs cofactor)

### Priority 4 — Analysis
- [ ] Per-EC-class breakdown (especially EC 1 oxidoreductases)
- [ ] Fix autoresearch pipeline discrepancy
- [ ] Generate first training curve plots

---

## 6. Overall Progress

| Phase | Status | Completion |
|-------|--------|------------|
| Data & Benchmark Construction | Complete | 100% |
| Model Architecture | Complete | 100% |
| Training Pipeline | Complete | 95% |
| Standard Split Experiments | In Progress | 40% |
| MechSplit Experiments | Pending | 10% |
| Ablation Studies | Not Started | 0% |
| Baseline Reproduction (CLEAN, HIT-EC) | Not Started | 0% |
| Analysis & Figures | Not Started | 5% |
| Paper Writing | Not Started | 0% |
| **Overall** | **Phase 2 (Training)** | **~45%** |

---

## 7. Questions for Discussion

1. **Training convergence**: Current best F1 ~0.21 at epoch 27 — should we increase patience beyond 5 epochs or adjust learning rate schedule?
2. **Baseline reproduction priority**: Should we prioritize reproducing CLEAN/HIT-EC results on our MechSplit benchmark, or focus on completing our own ablations first?
3. **Paper scope**: The v3 cross-attention variant adds a strong architectural contribution. Should we include all 3 cofactor integration strategies (concat, FiLM, cross-attention) as ablation, or focus on the best-performing one?
4. **Compute budget**: At ~50 hours per 100-epoch run and needing ~15 runs total, do we have sufficient GPU time?
