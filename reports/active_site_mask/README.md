# active_site_mask — v2 Experiment 4

**Status:** scaffolded 2026-04-09, training not yet run
**Direction:** 1 (Active Site Focus) — highest priority
**Evaluation split:** MechSplit (key experiment)
**Target metric:** macro F1 on MechSplit

## Hypothesis

Replacing the AlphaFill cofactor proxy with direct M-CSA catalytic residue
masks will lift MechSplit macro F1 from ~0.52 → ~0.62 (+10 %), because the
model gets an explicit signal about the active site rather than inferring
it from near-site cofactor binding.

Rationale sources (full notes in
`new_enzyme_function_prediction/docs/implementation_directions.md`):

- **EasIFA** (Nat. Commun. 2025): +10 % F1 on distant homologs using
  catalytic attention masks from M-CSA.
- **EnzymeCAGE** (JACS 2025): 10 Å active-site sphere local encoding.
- **GraphEC** (Bioinformatics 2024): residue-level weighting by M-CSA distance.

## Config diff vs `enzymeforge_config.yaml`

- `model.use_cofactor: true → false` — cofactor branch off.
- NEW section `active_site:` — drives per-residue mask feature extraction,
  fallback chain (M-CSA → UniProt → P2Rank), feature cache dir, distance
  buckets, missing-annotation policy.
- `checkpoint.save_dir` and `logging.tensorboard_dir` redirected under
  `active_site_mask/` so runs do not collide with baseline checkpoints.
- Everything else (optimizer, scheduler, batch size, seed, focal-loss
  params) is identical to the base so the measured delta is attributable
  purely to the cofactor → active-site feature swap.

Full config: `enzymeforge/configs/active_site_mask.yaml`

## Expected metrics

| Metric         | Baseline (Exp 2) | Target (Exp 4) | Source                         |
|----------------|------------------|----------------|--------------------------------|
| F1 MechSplit   | 0.52             | 0.60 – 0.65    | EasIFA +10 % on distant homologs |
| F1 standard    | 0.78             | 0.83 – 0.85    | EasIFA +5 – 7 %                  |
| Feature coverage | ~60 % (AlphaFill) | ~90 % (M-CSA + UniProt + P2Rank) | Direction 1 database analysis |

## Dependencies (not yet installed / implemented)

Feature extraction code lives at (to be created)
`new_enzyme_function_prediction/features/active_site.py`. It needs:

1. **M-CSA dump** → `data/raw/mcsa/entries.json` (1,004 entries).
   Download from https://www.ebi.ac.uk/thornton-srv/m-csa/.
2. **UniProt catalytic residue annotations** → `data/raw/uniprot/active_sites.tsv`.
   Query via REST (see `bio-database-access-uniprot-access` skill) for
   the `FT CA_BIND` and `FT ACT_SITE` feature types restricted to the
   7,300 EC-labeled proteins in the CLEAN test set + the 734 MechSplit
   enzymes.
3. **P2Rank** (already present under `new_enzyme_function_prediction/p2rank_2.5.1/`) —
   fallback for proteins without experimental annotation.

## Running (once features are extracted)

```bash
# 1. Extract active-site features into the cache
python -m new_enzyme_function_prediction.features.active_site \
    --config enzymeforge/configs/active_site_mask.yaml

# 2. Train (MechSplit — the key evaluation)
python -m enzymeforge.train.train_enzymeforge \
    --config enzymeforge/configs/active_site_mask.yaml \
    --split mechsplit --variant enzymeforge --device cuda:0

# 3. Evaluate the best checkpoint
python enzymeforge/evaluate/evaluate.py \
    --checkpoint enzymeforge/checkpoints/active_site_mask/best.pt \
    --split mechsplit

# 4. Regenerate figures and the metrics table for this report
python scripts/analysis_active_site_mask.py \
    --checkpoint enzymeforge/checkpoints/active_site_mask/best.pt \
    --output-dir reports/active_site_mask/
```

## Results

_Pending — fill in after training completes._

| Seed | Epoch (best) | MechSplit F1 | Standard F1 | Δ vs Exp 2 | Notes |
|------|--------------|--------------|-------------|------------|-------|
| 42   | —            | —            | —           | —          | —     |

## Interpretation

_Pending._

Key questions to answer after the run:
- Did MechSplit F1 improve by at least +5 %? (below this, the feature swap
  is not paying for itself)
- Does the improvement concentrate on proteins WITH M-CSA annotations, or
  also on the UniProt / P2Rank fallback tiers? (reported F1 broken down
  by annotation source)
- How does the per-EC-level-1 F1 shift? (are specific reaction classes
  benefiting more than others?)
