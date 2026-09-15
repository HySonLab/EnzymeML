# EnzymeForge data-release checklist

Investigated 2026-09-15 on branch `paper/audit2-fixes`. Every size below is measured from
this filesystem. **Nothing here was created, uploaded or invented** — no DOI was minted, no
deposition was opened, and the `XXXXXXX` placeholder in `scripts/download_data.sh:32` is
left exactly as it is.

---

## (a) Does a real deposition exist anywhere?

**No. BLOCKED-ON-USER.**

A case-insensitive search of the whole repository — including `reports/audits/` (all five
audit rounds and their plans) — for `10.5281/zenodo`, `zenodo.org/record`, `doi:`,
`doi.org`, `figshare`, `huggingface.co` and `dataverse` returns exactly two hits, and both
are the placeholder itself:

```
scripts/download_data.sh:32  DATA_RELEASE_URL="${ENZYMEFORGE_DATA_URL:-https://zenodo.org/records/XXXXXXX/files}"
README.md:81                 (the note added in F2 saying the placeholder is unresolved)
```

Third-party DOIs in `paper/references.bib` were excluded; none of them is ours. The two
`TODO`s at `scripts/download_data.sh:22` and `:31` are still open, and
`https://zenodo.org/records/XXXXXXX/files` does not resolve.

`scripts/download_data.sh:33` also defaults `HF_REPO` to `<email-local-part>/EnzymeForge`
(the literal value is in that file). No such Hugging Face repo was found, and that namespace
is the local part of the maintainer's personal email address — **worth renaming before any public release**, but it
is a pre-existing committed value, so it is reported rather than changed here.

**User action required:** create the deposition, then set `DATA_RELEASE_URL`. Nobody but the
account owner can do this.

## (b) What has to be uploaded

Total across every item `scripts/download_data.sh` expects: **≈ 224 GiB** uncompressed, of
which ≈ 209 GiB is two embedding caches and one ProtTrans cache.

| # | Item | Source path on disk | Files | Bytes | Size |
|---|---|---|---|---|---|
| 1 | `processed/*.pkl` (7 files) | `data/enzymeforge/processed/` | 7 | 5,792,217,900 | 5.4 GiB |
| 2 | `forgeas_features.tar.gz` | `data/generated/forgeas_features/` | 74,695 | 14,993,029,242 | 14.0 GiB |
| 3 | `embeddings_pt.tar.gz` | `data/enzymeforge/processed/embeddings_pt/` | 74,760 | 133,113,975,178 | 124.0 GiB |
| 4 | *(see note 3b)* `esm2_650m_pt` | `data/generated/esm2_650m_pt/` | 75,030 | 147,491,138,816 | 137.4 GiB |
| 5 | `checkpoints/<split>/<row>.pt` | `reports/ablation_sweep_*/*/checkpoint.pt` | 36 | 2,446,249,846 | 2.3 GiB |
| 6 | ForgeAS checkpoint | `enzymeforge/checkpoints/forgeas/forgeas_pretrained.pt` | 1 | 20,130,058 | 19.2 MiB |
| 7 | `graphec_features/ProtTrans.tar.gz` | `baselines/GraphEC/Data/ProtTrans/` | 35,036 | 54,600,695,046 | 50.9 GiB |
| 8 | `graphec_features/Structures.tar.gz` | `baselines/GraphEC/Data/Structures/` | 35,152 | 849,671,425 | 810.3 MiB |
| 9 | `graphec_features/DSSP.tar.gz` | `baselines/GraphEC/Data/DSSP/` | 35,028 | 519,478,162 | 495.4 MiB |

Breakdown of item 1:

| File | Bytes |
|---|---|
| `all_cofactors.pkl` | 2,431,820,355 |
| `all_structures.pkl` | 1,772,967,797 |
| `ec_labels.pkl` | 1,554,123,974 |
| `clean_records.pkl` | 31,775,098 |
| `enzymeforge_metadata.pkl` | 1,104,675 |
| `mechsplit.pkl` | 312,777 |
| `ec_mapping.pkl` | 113,224 |

### Four blockers in `download_data.sh` that are not just a missing URL

These would make the script fail or silently produce a broken tree even with a valid
deposition. **All four are reported, none fixed** — fixing them means deciding what the
release layout is, which is the user's call.

1. **`forgeas/best.pt` and `forgeas/calibrator.pkl` do not exist** (`:92`, `:96`). There is
   no `data/generated/forgeas_training/best.pt` and no `calibrator.pkl` anywhere under that
   directory. The real pretrained ForgeAS weights are
   `enzymeforge/checkpoints/forgeas/forgeas_pretrained.pt` (20,130,058 bytes, sha256
   `6c26e6e2…`). Either upload that file under the name the script expects, or change the
   script. Note the shipped feature cache is **uncalibrated**
   (`calibrator_fitted: false`), so a `calibrator.pkl` at the top level would be misleading
   — the fitted calibrators belong to `forgeas_noleak` / `forgeas_randctrl` only.
2. **The embedding cache the script installs is not the one the sweep reads.** `:129`
   downloads `embeddings_pt.tar.gz` and extracts it to
   `data/enzymeforge/processed/embeddings_pt/`, but `run_sweep.py:720` defaults
   `--embeddings-pt-dir` to `data/generated/esm2_650m_pt`. A user who follows the README
   gets 124 GiB of the wrong cache and every row fails to load. Decide which one ships
   (`esm2_650m_pt`, 137.4 GiB, is the one that reproduces the paper) and make the two agree.
3. **Two of the three split files have the wrong names and one does not exist** (`:143-147`).
   The script writes `enzymeforge_v2/ablation/ids/mechsplit_train.txt` and
   `mechsplit_val.txt`; the real file is `train_mechsplit.txt` and there is no
   `mechsplit_val.txt` at all (the 90/10 validation split is made at run time, in memory,
   at `run_sweep.py:418-432`). All nine files in `enzymeforge_v2/ablation/ids/` are
   **already tracked in git**, so this whole step is redundant and actively harmful: it
   would drop two wrongly-named files next to the correct ones. Recommend deleting the step.
4. **`data/generated/graphec_features/` does not exist.** The GraphEC features live under
   `baselines/GraphEC/Data/{ProtTrans,Structures,DSSP}/` (items 7-9). The script's
   extraction targets are right; only the upload source needs naming.

## (c) Is `github.com/HySonLab/EnzymeML` public?

**No — it exists and is private. BLOCKED-ON-USER.**

```
$ curl -sL -o /dev/null -w '%{http_code}' https://github.com/HySonLab/EnzymeML
404

$ gh api repos/HySonLab/EnzymeML --jq '{private, visibility, created_at, pushed_at}'
{"created":"2025-02-18T20:05:26Z","private":true,"pushed":"2026-08-25T15:27:01Z","visibility":"private"}
```

Anonymously it 404s; authenticated as the owner it resolves and reports `"private": true`.
So the repository is real and current — it is simply not published.

This matters because the paper's availability statement points readers at it:

- `paper/main.tex:136-138` — "Code, checkpoints, and MechSplit splits are available at
  `https://github.com/HySonLab/EnzymeML`."

As things stand a reviewer following that URL gets a 404. The URL is **left unchanged** in
both the paper and the README, because it is the intended home and inventing a different one
would be worse.

**User action required:** flip the repository to public before submission, or replace the
availability URL with one that resolves. Only the owner can do either.

---

## Summary of what is blocked on the user

| # | Item | Why only you can do it |
|---|---|---|
| 1 | Create the Zenodo (or other) deposition and set `DATA_RELEASE_URL` | Requires an account and ~224 GiB upload; a DOI cannot be guessed |
| 2 | Make `github.com/HySonLab/EnzymeML` public | Repository-owner permission |
| 3 | Decide the release layout for the four `download_data.sh` mismatches above | Depends on (1); changing the script before the layout exists would just move the guess |
| 4 | Rename the `HF_REPO` default off a personal-email-derived namespace | Account naming decision |

Nothing in this file required inventing a number, a DOI or a URL. Where a value does not
exist, it is recorded as not existing.
