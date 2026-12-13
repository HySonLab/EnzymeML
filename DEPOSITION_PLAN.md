# Data deposition plan — EnzymeForge

Closes the last submission blocker that has a technical answer. Sizes are from the
measured manifest (`audit4_20260915/release_sizing.md`); limits were checked against
Zenodo's current help documentation, not from memory.

## The binding constraint is file count, not size

| | |
|---|---|
| Zenodo default per record | 50 GB, **max 100 files** |
| One-time increase, on request | up to 200 GB — the 100-file cap still applies |
| Full deposition | 160.3 GiB = **172.1 GB** decimal |
| Files to deposit | **184,923** |

Two things follow. The full deposition *does* fit inside a single record under the
one-time 200 GB increase (172.1 < 200). But 184,923 files against a hard 100-file cap
means everything must be packed into tarballs regardless of which route you take — and
Zenodo explicitly names "dividing a single large dataset into many records to circumvent
the 50 GB limit" as unfair usage, so spreading it across several records is not an
option.

Note Zenodo counts in **GB, not GiB**. Quote 172.1 GB in any request; 160.3 will read as
an understatement.

## Tier the content by what can and cannot be regenerated

| Tier | Contents | Size |
|---|---|---|
| **1 — archival core** | processed `*.pkl` (5.39), sweep checkpoints (2.28), ForgeAS checkpoint (0.02), GraphEC Structures (0.79) + DSSP (0.49), ProtTrans Max/Min `.npy`, **test-set** ESM embeddings (12.45, 6,799 proteins) + **test-set** ForgeAS features (1.27) | **22.7 GiB = 24.4 GB** |
| **2 — training caches** | train-split ESM embeddings (124.92) + train-split ForgeAS features (12.70) | **137.6 GiB = 147.8 GB** |

The split is not arbitrary — it follows reproducibility. The test-set union is **6,799**
proteins, not 6,850: the standard (541) and MechSplit (6,309) test sets **share 51
proteins**, so the embeddings for those are archived once. That shared set is not a
leak — it is 51 proteins held out in *both* benchmarks, and all 51 are absent from both
training id lists (verified: `overlap ∩ train_standard = 0`,
`overlap ∩ train_mechsplit = 0`).

**Tier 1 reproduces every published table.** The audit established that both headline
rows reproduce bit-exactly from the committed checkpoints, and evaluating a checkpoint
needs embeddings for the test proteins only. Tier 1 also carries the ForgeAS feature
cache for those proteins, which **must** be archived: its 20-pass MC-dropout extraction
was never seeded, so it is not regenerable even in principle.

**Tier 2 only enables retraining from scratch.** Those embeddings are a deterministic
forward pass of the public ESM-2 650M checkpoint over sequences already in the repo.
They are regenerable — though not guaranteed bit-identical across GPU architectures,
which is why they are worth hosting rather than merely documenting.

## Two routes

### Recommended — Tier 1 on Zenodo, Tier 2 on Hugging Face

- Tier 1 is **24.4 GB, under the 50 GB default**: no quota request, no support ticket,
  no waiting. DOI the same day.
- Tier 2 goes to the HF dataset repo the codebase is already wired for
  (`ENZYMEFORGE_HF_REPO`, added in the H-series) — free, CDN-fast, no practical size
  ceiling for public datasets, and `download_data.sh` already has `--minimal` /
  `--checkpoints` flags to fetch selectively.
- This is **not** the circumvention Zenodo prohibits: one record holds the complete
  archival dataset, and a separate service mirrors a regenerable convenience cache. Say
  exactly that in the record description so the distinction is on the record.

### Alternative — everything in one Zenodo record

Request the one-time increase to 200 GB and put all 172.1 GB in a single DOI. Cleaner to
cite; costs a support-ticket turnaround and consumes your one-time increase permanently.
Choose this only if a reviewer or the journal insists on a single DOI covering all data.

## Packing plan

At ~10 GB per tarball: **3 parts for Tier 1, 15 for Tier 2** — 18 archives against a cap
of 100, comfortable either way. Keep parts aligned to components so partial downloads
are meaningful, e.g.:

```
enzymeforge_processed.tar.zst          # *.pkl + splits + ec_mapping
enzymeforge_checkpoints.tar.zst        # 36 sweep checkpoints + ForgeAS best.pt
enzymeforge_eval_features.tar.zst      # test-set ESM + ForgeAS + ProtTrans norms
enzymeforge_graphec_aux.tar.zst        # Structures + DSSP
enzymeforge_esm2_650m_train.part{01..15}.tar.zst
```

Use `zstd` over gzip — these are float32 tensors, so expect modest compression either
way, but decompression speed matters to a replicator unpacking 148 GB. Publish a
`SHA256SUMS` file and have `download_data.sh` verify after download; without checksums a
truncated 10 GB part fails later as a confusing load error.

## Order of operations

1. **Create the Zenodo draft first, don't publish.** Fill in title, description,
   creators with affiliations, license, funding, and Related works pointing at the paper
   — the draft has to exist before anything else references it.
2. **Reserve the DOI on the draft** and put that DOI in `paper/main.tex` and in
   `download_data.sh`'s `DATA_RELEASE_URL`. This is what unblocks the manuscript: the
   DOI is citable before the files are public.
3. **Use a restricted record with a share link for peer review.** Zenodo supports
   sharing a restricted record by link specifically for journal reviewers — which also
   covers the private-repo problem for the review round, though the repo still has to go
   public on acceptance.
4. Pack, checksum, upload from the cluster rather than a laptop — 148 GB wants the
   cluster's bandwidth, and staging must go through `TMPDIR` (already fixed in H1;
   `/tmp` cannot hold a 137 GiB tarball).
5. Publish Tier 1, push Tier 2 to HF, then update `download_data.sh` with both
   endpoints and re-run `verify_paper_tables.py` to confirm nothing regressed.
6. Cite the **concept DOI** (the version-independent one) in the paper so a later
   version of the record does not orphan the reference.

## Still on you, and not solvable here

`github.com/HySonLab/EnzymeML` is private, and `paper/main.tex:136-138` sends reviewers
there. A reserved Zenodo DOI fixes the *data* availability statement; the *code*
statement still 404s until that repo is public. Those are two separate gates and the
deposition only clears one.

## Addendum — cofactor contribution study (2026-12-10)

The pre-registered cofactor ablation (50 runs, 5 arms × 10 seeds, all from commit
`095023f`) adds one file to Tier 1:

| File | Size | SHA256 |
|---|---|---|
| `cofactor_study_train_history.tar.zst` | 28 MB | `41be8e5bc25b89aebe5504ab1c143cda4e7e5c1fad2c5ed0d613242925fea226` |

It holds the 50 per-epoch training traces, one `train_history.json` per run, at paths
`runs/<arm>_seed<N>/<row>/train_history.json` matching their layout in the repository.
269 MiB uncompressed, 10.4% with `zstd -19`. Rebuild it with:

```
cd reports/cofactor_study
find runs -name train_history.json | sort > /tmp/cof_files.txt   # 50 files
tar -cf - -T /tmp/cof_files.txt | zstd -19 -T0 -o $OUT/cofactor_study_train_history.tar.zst
```

`zenodo_deposit.py upload` globs `*.tar.zst` in the staging directory, so the archive
must carry that extension to be picked up at all; a `.tar.gz` is skipped silently and
`verify` will not report it missing. Its line must also be appended to `SHA256SUMS`,
and that file re-uploaded, because `download_data.sh` fetches `SHA256SUMS` first and
refuses to unpack anything absent from it.

**Everything needed to reproduce the published contrasts is in the repository instead**,
under `reports/cofactor_study/` from commit `815b81e`: per-run `metrics.json` and
`config.json`, the 50 per-protein `mechsplit_pred.npz` prediction files, the reduced
outputs (`final/contrasts.csv`, `per_run.csv`, `protein_level_intervals.csv`,
`stratified.csv`), the two descriptor verification reports, and the test-EC list. The
traces are deposited rather than committed only because of their size (270 MB
uncompressed); nothing in the paper depends on them.

**Not deposited: the 3.5 GB of training checkpoints.** No published claim rests on the
weights. Each is regenerable from its seed, commit `095023f` and the packed feature
stores, whose construction is verified bit-identical to the source `.pt` files
(`scripts/pack_feature_store.py`, two `VERIFIED` lines in the pack job log). This is the
same reasoning that excluded the earlier `reports/cofactor_delta_*` checkpoints, and the
`.gitignore` rules match.

The pre-registered protocol and its deviations are at `scripts/cofstudy/PROTOCOL.md`,
which a reader should have alongside the results.
