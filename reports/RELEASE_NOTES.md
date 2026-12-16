# EnzymeForge data release — notes

What ships with the paper, what you derive locally, and what is deliberately left out.
Sizes are `du -sb` apparent bytes measured from the artifacts themselves, not estimates;
the per-item working is in `audit4_20260915/release_sizing.md`.

> **Status (December 2026).** The data deposit is at
> <https://doi.org/10.5281/zenodo.22809900>, and `scripts/download_data.sh` fetches it by
> default. It is the **Tier 1** archive only (about 17 GB compressed): the processed dataset
> files, every trained checkpoint, and the ESM-2 and ForgeAS features for the 6,799 held-out
> test proteins. That is what the evaluation-only reproduction path needs. The train-split
> feature caches listed as SHIP in the manifest below (about 138 GiB) are **not** in the
> deposit; `DEPOSITION_PLAN.md` gives the reasoning, and the root `README.md` says how to
> regenerate them.

## Manifest

| Item | Size | Files | | Why |
|---|---|---|---|---|
| `esm2_650m_pt` | 137.4 GiB | 75,030 | **SHIP** | ESM-2 650M `[len(seq), 1280]` cache; every published result reads it |
| `forgeas_features` | 14.0 GiB | 74,695 | **SHIP** | Not bit-reproducible — see below |
| processed `*.pkl` (7) | 5.4 GiB | 7 | **SHIP** | Pipeline inputs; not derivable without rebuilding the dataset |
| sweep checkpoints | 2.3 GiB | 36 | **SHIP** | Needed for the evaluation-only reproduction path |
| GraphEC `Structures` | 813 MiB | 35,152 | **SHIP** | Only 1,045 of 35,152 have a source PDB; the rest would need ESMFold |
| ForgeAS checkpoint | 19 MiB | 1 | **SHIP** | `forgeas_pretrained.pt`; required to derive features at all |
| `Max/Min_ProtTrans.npy` | 8 KiB | 2 | **SHIP** | Bounds over the whole set — a partial rebuild would rescale silently |
| GraphEC `ProtTrans` | 50.9 GiB | 35,034 | *DERIVE* | Deterministic frozen ProtT5 forward pass |
| GraphEC `DSSP` | 498 MiB | 35,028 | *DERIVE* | `pydssp`, pure Python, deterministic from `Structures` |
| `embeddings_pt` | 124.0 GiB | 74,760 | ~~SKIP~~ | Legacy ESM-C cache; no published number reads it |

**SHIP total: 159.8 GiB (171.6 GB), 184,923 files.** Uncompressed; float32 tensors
compress poorly, so treat that as a close upper bound.

## `embeddings_pt` is omitted — and what that costs you

`data/enzymeforge/processed/embeddings_pt` is **not** a second copy of the ESM-2 cache. It
holds embeddings from a different model:

| | `esm2_650m_pt` | `embeddings_pt` |
|---|---|---|
| shape | `[len(seq), 1280]` | `[len(seq) + 2, 1152]` |
| model | ESM-2 650M | ESM-C 600M |
| tokens | BOS/EOS stripped | BOS/EOS retained |

Measured over 20 shared proteins: 0/20 are equal and none is even comparable, because no
pair shares a shape. A 120-file census of each directory found no mixing — uniformly 1280-d
and 1152-d respectively. Its proteins are a **strict subset** of `esm2_650m_pt`'s (268 stems
are in the ESM-2 cache only; **zero** are unique to the ESM-C cache), so omitting it loses no
protein.

**The consequence, stated plainly:** these remain non-runnable as shipped, because nothing
in the release provides a 1152-d cache —

- the 11 v1 YAML configs under `enzymeforge/configs/` (`enzymeforge_config.yaml`,
  `active_site_mask.yaml`, `ablation_*.yaml`, …), each via `embed_pt_dir`
- `enzymeforge/data/mechsplit_expand.py:75`

**The v2 pipeline reproduces every number in the paper without it.** `run_sweep.py:720` and
`train.py:1216` both read `data/generated/esm2_650m_pt`, and every released checkpoint has
`input_dim = 1280`. Shipping the ESM-C cache would add 124 GiB to support a path no reported
result uses.

## `forgeas_features` ships because it cannot be regenerated exactly

Column 0 of each `[L, 130]` tensor is produced by MC-dropout — `p = 0.1`, 20 forward passes
— and **the extraction pass is not seeded**: `extract.py` sets no RNG state and exposes no
`--seed`, and dropout is enabled via `model.train()` off the global generator. Re-running it
with the same checkpoint draws different masks and yields a different cache. It is therefore
distributed rather than derived, and `paper/sections/methods.tex` says so.

## The shipped feature cache is UNCALIBRATED

`data/generated/forgeas_features/extraction_manifest.json` records `"calibrator": null` and
`"calibrator_fitted": false`. Column 0 is the **raw MC-dropout mean** catalytic probability,
not an isotonic-calibrated one. **No calibrator is distributed**, deliberately — shipping one
would imply the published features were calibrated.

The only fitted calibrators belong to `forgeas_features_noleak` and
`forgeas_features_randctrl`, the leakage-ablation controls, which are not part of this
release. Full provenance for the shipped cache — file count, total bytes, checkpoint sha256,
and the fields that could *not* be recovered — is in
`data/generated/forgeas_features/cache_provenance.json`, regenerable with
`scripts/write_forgeas_cache_provenance.py`.

## Deriving the GraphEC features

```bash
python baselines/generate_graphec_features.py
```

Deterministic, no training. **ProtTrans requires the ~11 GB `Rostlab/prot_t5_xl_uniref50`
model from HuggingFace.** Note that the in-repo `prot_t5_xl_uniref50/` copy is a **27 MB
stub** (`pytorch_model.bin` is 27,016,467 bytes against ~11 GB for the real weights) and
**cannot be used** — the model must be downloaded. A GPU and one forward pass per protein
over 35,034 sequences are needed; no wall-clock figure is quoted here because none was
measured.

**DSSP** is cheap: `generate_graphec_features.py` uses `pydssp` (pure Python, no external
binary), deriving from the shipped `Structures`. An `mkdssp` install is *not* required.

## Correction history

This manuscript went through five rounds of paper-vs-code auditing plus later passes. Every
round's report — including the claims that were **withdrawn** rather than fixed — is in
[`reports/audits/`](audits/). `scripts/verify_paper_tables.py` re-derives every guarded
number in the paper from `reports/ground_truth/` and runs as a pre-commit gate.

## Still outstanding

| | Item |
|---|---|
| 1 | Make `github.com/HySonLab/EnzymeML` public, so the paper's availability statement resolves |
| 2 | Set `ENZYMEFORGE_HF_REPO` if a mirror of the train-split caches is published; the script has no default |
| 3 | Add a `LICENSE` file matching the license declared in `pyproject.toml` |
