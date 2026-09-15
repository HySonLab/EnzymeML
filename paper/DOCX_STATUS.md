# Status of the DOCX files

The PDFs built from `main.tex` / `supplementary.tex` are the object of record.
The DOCX files exist for a previous review round and for Google Docs sharing.
This note records which are current, because two of them are not, and a stale
DOCX is easy to submit by accident.

Last reviewed: 2026-08-19, at branch `paper/correct-metric-conventions`.

| file | status | how it is produced |
|---|---|---|
| `../paper_for_googledocs.docx` | **CURRENT** (main paper only) | `python3 scripts/make_docx.py`, run from `paper/` |
| `EnzymeForge_revised.docx` | **SUPERSEDED — do not submit** | hand revisions + `update_revised_docx.py` |
| `EnzymeForge_Supplementary_revised.docx` | **SUPERSEDED — do not submit** | hand revisions + `update_revised_docx.py` |
| `EnzymeForge.docx`, `EnzymeForge_Supplementary.docx` | original submission, kept as the pristine baseline | — |

### Superseded-DOCX guard

`scripts/verify_paper_tables.py` (`check_superseded_docx`) re-hashes the two
superseded files and fails if either no longer matches the blob this note was
written against. The verdict below is a statement about *specific content*, so
if the file changes the verdict has to be re-made rather than inherited.

The check is keyed on content, not on mtime: git does not record mtimes, so on a
fresh clone every file is stamped at checkout time in arbitrary order and a
"newer than DOCX_STATUS.md" test would be both spuriously red and silently green.

```superseded-docx-blobs
EnzymeForge_revised.docx caf62261f9f55f0f4c443cf62a4002a5b31ea22d
EnzymeForge_Supplementary_revised.docx 144275c5ead39e7a69a50a7a1ce157e8ce69f792
```

To regenerate after a deliberate change: `git hash-object paper/<file>` and paste
the new value here, in the same commit that explains why the file was touched.

## paper_for_googledocs.docx — current

`make_docx.py` reads `main.tex` and each file under `sections/` for prose, so
regenerating it picks up text changes automatically. Its **tables are hardcoded
literals** and must be synced by hand; `scripts/verify_paper_tables.py`
(`check_docx_scripts`, `check_docx_baseline_rows`) now guards the EF, CLEAN and
GraphEC rows against `results.tex`, so a drifted table fails the pre-commit hook.

It does **not** include the supplementary — `make_docx.py` never reads
`supplementary.tex`.

## The _revised.docx pair — superseded, and deliberately not repaired

These carry the reviewer-revision prose from the 2026-05 round. They are stale
against every correction from audit rounds 4 and 5, including:

- the withdrawn "isotonically-calibrated" ForgeAS claim
- the withdrawn Figure S2 / §S15 attention interpretability claim
- the withdrawn §S2 frequency control
- "GELU throughout", the `[-50, 50]` clamp, the "75:1" magnitude ratio
- the §S8 epoch-budget disclosure and the MechSplit 25,923 homology filter

**They were not refreshed on purpose.** `update_revised_docx.py` would update the
tables and figure placeholders but cannot touch prose, and `apply_revisions.py`
mutates these files in place and is not re-runnable. Running the updater would
therefore produce documents whose tables are current and whose prose is not —
more dangerous than a file that is obviously out of date, because it would read
as reviewed.

If a DOCX submission is required, rebuild from `paper_for_googledocs.docx` and
re-apply the reviewer revisions to that, rather than repairing these. Starting
from `EnzymeForge.docx` means re-applying all 35 revisions by hand.
