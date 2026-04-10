# EnzymeForge v2 (`enzymeforge_v2/`)

Downstream integration layer for milestone **M7** of the ForgeAS plan
(`new_enzyme_function_prediction/docs/forgeas_design.md`). This package
adds a fourth modality — the ForgeAS predicted active-site feature — to
the existing EnzymeForge v1 architecture **without modifying any files
in `enzymeforge/` or `new_enzyme_function_prediction/`**.

## Layout

```
enzymeforge_v2/
├── __init__.py
├── README.md                  # this file
├── bridgenet_quad.py          # N-branch BridgeNet fusion (concat + gated)
├── model.py                   # EnzymeForgeV2Predictor (4-modality)
├── data_loader.py             # V2Record, EnzymeForgeV2Dataset, collate
├── train.py                   # V2TrainingConfig, EnzymeForgeV2Trainer, CLI
├── configs/
│   └── active_site_predicted.yaml
└── tests/
    ├── test_bridgenet_quad.py
    ├── test_model_v2.py
    └── test_data_loader.py
```

## Relationship to v1 and the forgeas package

- `enzymeforge_v2` **imports** from `enzymeforge.models.components`
  (`GearNet`, `AttentionPooling`, `CrossAttentionBlock`) and
  `enzymeforge.train.losses.ec_focal_loss` as a library. It does not
  modify or shadow any v1 code.
- It **consumes** the `[L, 130]` feature cache produced by
  `new_enzyme_function_prediction/features/forgeas/extract.py` (M6).
- It does **not** import from the `forgeas` package at runtime — the
  only coupling is the cache file format, which is documented in
  `forgeas/extract.py::FEATURE_WIDTH`.

## End-to-end run

1. Pretrain ForgeAS and extract the feature cache (M5 + M6):
   ```bash
   python -m new_enzyme_function_prediction.features.forgeas.pretrain \
       --filtered-fasta data/generated/forgeas_training/train_filtered.fasta \
       --esm-cache-dir  data/generated/esm2_650m_pt \
       --output-dir     enzymeforge/checkpoints/forgeas

   python -m new_enzyme_function_prediction.features.forgeas.extract \
       --checkpoint     enzymeforge/checkpoints/forgeas/forgeas_pretrained.pt \
       --calibrator     enzymeforge/checkpoints/forgeas/calibrator.pkl \
       --uniprot-ids-file enzymeforge_v2/configs/all_training_ids.txt \
       --esm-cache-dir  data/generated/esm2_650m_pt \
       --output-dir     data/generated/forgeas_features
   ```

2. Train EnzymeForge v2 on top of the cached features:
   ```bash
   python -m enzymeforge_v2.train \
       --active-site-cache-dir data/generated/forgeas_features \
       --uniprot-ids-file enzymeforge_v2/configs/mechsplit_train_ids.txt \
       --use-cofactor \
       --device cuda:0
   ```

## Ablation rows

Under the plan in `docs/forgeas_design.md` §8, this package supports the
following rows by flipping `use_cofactor` / `use_active_site`:

| Row | `use_cofactor` | `use_active_site` | Interpretation                              |
|----:|:---------------|:------------------|:--------------------------------------------|
|   4 | False          | True              | seq + struct + ForgeAS (v2 "main minus cofactor") |
|   9 | True           | False             | seq + struct + cofactor (v1 equivalent, ablation baseline) |
|  10 | True           | True              | seq + struct + cofactor + ForgeAS (v2 **headline**) |

Row 0 (no cofactor, no active-site) and the other seq-only / structure-only
variants should be run via the existing `enzymeforge.variants` harness —
v2 intentionally refuses to instantiate itself with both modalities
disabled, since in that case there is no difference from v1's baseline.

## Tests

```bash
python -m pytest enzymeforge_v2/tests -q
```

All tests are fast (CPU, no training loops) and use synthetic inputs —
no disk I/O beyond `tmp_path` for cache round-trip tests.
