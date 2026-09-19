# ForgeAS v2 — Ablation Sweep Runbook

This directory contains the ablation-sweep infrastructure for milestone
**M8** of the ForgeAS plan (see
`new_enzyme_function_prediction/docs/forgeas_design.md` §8). It runs the
12-row ablation matrix, aggregates per-row metrics, and renders a
paper-ready markdown table + CSV.

## Layout

```
enzymeforge_v2/ablation/
├── README.md             # this file
├── __init__.py
├── rows.py               # AblationRow dataclass + ROWS list
├── run_sweep.py          # CLI driver (main entry point)
├── aggregate.py          # reads per-row metrics.json files
├── analysis.py           # renders markdown table + CSV
└── tests/
    ├── test_rows.py      # row-definition sanity + unique names
    ├── test_aggregate.py # results aggregation + delta computation
    ├── test_analysis.py  # markdown + CSV rendering
    └── test_run_sweep.py # dry-run + artifact-check + skip paths
```

### `ids/` — the split id lists the sweep reads

```
ids/mechsplit.txt                 6,309  MechSplit test proteins
ids/train_mechsplit.txt          25,923  the mechanism-disjoint partition
                                         INTERSECTED with the 30%-identity-
                                         filtered set. THIS is what every
                                         reported MechSplit run trained on.
                                         make_ids.py writes the UNFILTERED
                                         28,335 and so does not reproduce it.
ids/train_mechsplit_expanded.txt 66,040  output of
                                         enzymeforge/data/mechsplit_expand.py.
                                         PRODUCED NO PUBLISHED NUMBER; it
                                         applies no mechanism-entry and no
                                         identity criterion.
ids/standard.txt                    541  standard test (new392 + price149)
ids/train_standard.txt           74,487  standard training partition
```

All 12 rows are defined in `rows.py`. Every row declares a `name`, a
short `description`, the `v2_config_overrides` it applies on top of
`V2TrainingConfig`, the on-disk `required_artifacts` it needs, and an
`enabled` flag that determines whether the default sweep runs it.

## Pipeline order

A full run of the ablation sweep requires several upstream artifacts.
They must be produced in this order:

```
 Raw data                                 ─── already on disk ───
  ├── data/enzymeforge/processed/{clean_records,all_structures,all_cofactors}.pkl
  └── dataset/ec_numbers/*.tsv

 ╔════════════════════════════════════════════════════════════════╗
 ║ Step 1: Leakage filter (M1)                                    ║
 ║  → data/generated/forgeas_training/                            ║
 ║    {candidates.fasta, test.fasta, train_filtered.fasta,        ║
 ║     manifest.json, removed.txt}                                ║
 ║                                                                ║
 ║  python -m new_enzyme_function_prediction.features.forgeas.data║
 ╚════════════════════════════════════════════════════════════════╝
                              │
                              ▼
 ╔════════════════════════════════════════════════════════════════╗
 ║ Step 1b: ID lists for the sweep (automated)                    ║
 ║  → enzymeforge_v2/ablation/ids/                                ║
 ║    {train.txt, mechsplit.txt, standard.txt}                    ║
 ║                                                                ║
 ║  python -m enzymeforge_v2.ablation.make_ids                    ║
 ║                                                                ║
 ║  Reads train_filtered.fasta + mechsplit.pkl + clean_records.pkl║
 ║  and writes three newline-delimited UniProt ID files that the  ║
 ║  sweep driver consumes. Previously a manual step — now a       ║
 ║  one-command reproduce.                                        ║
 ╚════════════════════════════════════════════════════════════════╝
                              │
                              ▼
 ╔════════════════════════════════════════════════════════════════╗
 ║ Step 2: ESM-2 650M embedding extraction                        ║
 ║  → data/generated/esm2_650m_pt/{uniprot_id}.pt                 ║
 ║                                                                ║
 ║  python -m new_enzyme_function_prediction.features.forgeas.esm_extract \
 ║      --fasta data/generated/forgeas_training/train_filtered.fasta \
 ║      --output-dir data/generated/esm2_650m_pt \
 ║      --device cuda:0 --batch-size 4                            ║
 ║                                                                ║
 ║  First run downloads ~2.5 GB of ESM-2 650M weights from        ║
 ║  HuggingFace, then extracts per-residue embeddings (layer 33). ║
 ║  Skips proteins whose .pt file already exists (resumable).     ║
 ╚════════════════════════════════════════════════════════════════╝
                              │
                              ▼
 ╔════════════════════════════════════════════════════════════════╗
 ║ Step 3: ForgeAS pretraining (M5)                               ║
 ║  → enzymeforge/checkpoints/forgeas/forgeas_pretrained.pt       ║
 ║                                                                ║
 ║  python -m new_enzyme_function_prediction.features.forgeas.pretrain \
 ║      --filtered-fasta data/generated/forgeas_training/train_filtered.fasta \
 ║      --esm-cache-dir  data/generated/esm2_650m_pt \
 ║      --output-dir     enzymeforge/checkpoints/forgeas \
 ║      --device cuda:0                                           ║
 ╚════════════════════════════════════════════════════════════════╝
                              │
                              ▼
 ╔════════════════════════════════════════════════════════════════╗
 ║ Step 4: Isotonic calibrator fitting (M6)                       ║
 ║  → enzymeforge/checkpoints/forgeas/calibrator.pkl              ║
 ║                                                                ║
 ║  (done by the extract.py script below if --calibrator is       ║
 ║  supplied; or via a separate driver)                           ║
 ╚════════════════════════════════════════════════════════════════╝
                              │
                              ▼
 ╔════════════════════════════════════════════════════════════════╗
 ║ Step 5: ForgeAS feature extraction (M6)                        ║
 ║  → data/generated/forgeas_features/{uniprot_id}.pt             ║
 ║                                                                ║
 ║  python -m new_enzyme_function_prediction.features.forgeas.extract \
 ║      --checkpoint enzymeforge/checkpoints/forgeas/forgeas_pretrained.pt \
 ║      --calibrator enzymeforge/checkpoints/forgeas/calibrator.pkl \
 ║      --uniprot-ids-file enzymeforge_v2/ablation/ids/all.txt    \
 ║      --esm-cache-dir  data/generated/esm2_650m_pt              \
 ║      --output-dir data/generated/forgeas_features              \
 ║      --num-mc-passes 20                                        ║
 ╚════════════════════════════════════════════════════════════════╝
                              │
                              ▼
 ╔════════════════════════════════════════════════════════════════╗
 ║ Step 6: v2 ablation sweep (M8) — this directory                ║
 ║  → reports/ablation_sweep/                                     ║
 ║    {<row_name>/{checkpoint,metrics,train_history,config}.*,    ║
 ║     sweep_manifest.json, ablation_table.md, ablation_table.csv}║
 ║                                                                ║
 ║  python -m enzymeforge_v2.ablation.run_sweep --all --device cuda:0 \
 ║      --train-uniprot-ids-file    enzymeforge_v2/ablation/ids/train.txt \
 ║      --mechsplit-test-ids-file   enzymeforge_v2/ablation/ids/mechsplit.txt \
 ║      --standard-test-ids-file    enzymeforge_v2/ablation/ids/standard.txt \
 ║                                                                ║
 ║  python -m enzymeforge_v2.ablation.analysis \
 ║      --sweep-dir reports/ablation_sweep                        ║
 ╚════════════════════════════════════════════════════════════════╝
```

## Quick reference

```bash
# Generate the three ID list files (once, after M1)
python -m enzymeforge_v2.ablation.make_ids

# List rows + their status against the current artifacts (dry run)
python -m enzymeforge_v2.ablation.run_sweep --all --dry-run

# Run a single row
python -m enzymeforge_v2.ablation.run_sweep \
    --row forgeas_full_frozen \
    --train-uniprot-ids-file enzymeforge_v2/ablation/ids/train.txt \
    --mechsplit-test-ids-file enzymeforge_v2/ablation/ids/mechsplit.txt \
    --standard-test-ids-file enzymeforge_v2/ablation/ids/standard.txt \
    --device cuda:0

# Run every enabled row
python -m enzymeforge_v2.ablation.run_sweep --all --device cuda:0 \
    --train-uniprot-ids-file enzymeforge_v2/ablation/ids/train.txt \
    --mechsplit-test-ids-file enzymeforge_v2/ablation/ids/mechsplit.txt \
    --standard-test-ids-file enzymeforge_v2/ablation/ids/standard.txt

# Include disabled rows (requires extra upstream artifacts to be generated)
python -m enzymeforge_v2.ablation.run_sweep --all --run-disabled ...

# Render the final table (run after every sweep update)
python -m enzymeforge_v2.ablation.analysis \
    --sweep-dir reports/ablation_sweep
```

## Row enablement

The default sweep (`--all` without `--run-disabled`) runs exactly these
four rows:

| # | Row | Why it's enabled by default |
|---|---|---|
| 0 | `baseline_no_forgeas` | v1 equivalent; always runs to establish the baseline |
| 8 | `forgeas_no_mc_dropout` | Reuses the main ForgeAS checkpoint with deterministic extraction |
| 9 | `forgeas_scalar_only` | Reuses the main ForgeAS cache, slices to `[L, :2]` in the loader |
| 10 | `forgeas_full_frozen` | **Headline**: Mode 1 with full ForgeAS features |

The other eight rows are marked `enabled=False` because they require
either (a) running external tools (Squidly, GraphEC-AS, SCREEN) or
(b) multiple full ForgeAS pretraining runs (`forgeas_seq_only`,
`forgeas_struct_only`, `forgeas_no_ec_loss`, `forgeas_no_mlm`), or
(c) not-yet-implemented code (`forgeas_full_joint` — Mode 2 joint
training). Pass `--run-disabled` once the prerequisites exist.

## Output files

Per sweep:

- `sweep_manifest.json` — wall-clock, one entry per row with its status
  (`ok`, `skipped_disabled`, `skipped_missing_artifacts`, `dry_run`,
  `error`) and eval metrics if status is `ok`.
- `ablation_table.md` — paper-ready markdown with F1 columns + deltas.
- `ablation_table.csv` — same data in CSV form for plotting.

Per row (under `<output-dir>/<row_name>/`):

- `checkpoint.pt` — trained v2 model weights + optimizer state.
- `metrics.json` — per-split `EvalMetrics` (macro F1, top-k, accuracy).
- `train_history.json` — per-step loss trajectory.
- `config.json` — resolved `V2TrainingConfig` (including overrides from
  the row definition).

## Tests

```bash
python -m pytest enzymeforge_v2/ablation/tests -q
```

All tests are synthetic (no GPU, no real data) and run in a few seconds.
They cover:

- Every row has a unique `snake_case` name and a sequential index.
- The baseline row has no artifact dependencies.
- Disabled rows have the expected enablement defaults (published
  baselines + arch ablations + joint training = disabled; main-cache
  variants + headline = enabled).
- Every artifact referenced by any row is declared in
  `run_sweep.ARTIFACT_PATHS`.
- Artifact existence checks produce accurate `missing` lists.
- The aggregation pipeline handles empty sweeps, partial sweeps,
  full sweeps, and invalid `metrics.json` files gracefully.
- The markdown renderer emits the expected `—` for pending rows,
  `+0.0000` for the baseline, and `done` / `pending` status markers.
- The CSV writer produces one row per ablation and fills `None` cells
  as empty strings.
- `run_single_row` correctly dispatches to dry-run / skip-disabled /
  skip-missing-artifacts paths.
