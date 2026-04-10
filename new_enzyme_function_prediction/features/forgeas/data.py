"""Leakage filter + FASTA builders for ForgeAS pretraining.

This is milestone M1 of the ForgeAS implementation plan
(``new_enzyme_function_prediction/docs/forgeas_design.md`` §11.3).

## What this module does

ForgeAS is pretrained on catalytic-residue labels from M-CSA + UniProt
``ACT_SITE``. The downstream EnzymeForge v2 model is evaluated on three
test sets (``mechsplit`` test split, ``new392``, ``price149``). If any
training protein shares >30 % sequence identity with any test protein,
the pretraining signal leaks into the evaluation.

This module enforces the rule: **no training protein may have ≥ 30 %
sequence identity to any protein in any of the three test sets**. The
filter uses MMseqs2 ``easy-search``.

## Public API

- :func:`read_fasta` / :func:`write_fasta` — Biopython-backed FASTA I/O.
- :func:`run_mmseqs_easy_search` — thin wrapper around ``mmseqs easy-search``.
- :func:`filter_training_candidates` — the core filter. Takes two FASTA
  files + thresholds, returns the filtered records and a manifest dict.
  Accepts an injectable ``mmseqs_runner`` so tests can stub out MMseqs2.
- :func:`build_test_fasta_from_pickles` — assemble the test FASTA from
  ``data/enzymeforge/processed/clean_records.pkl`` and ``mechsplit.pkl``.
- :func:`build_candidate_fasta_from_pickles` — assemble the training
  candidate FASTA from ``clean_records.pkl`` + the M-CSA mapping and
  UniProt active-site pickles.
- :func:`write_manifest` — JSON-dump the manifest with a stable schema.

## CLI

Run directly to produce ``data/generated/forgeas_training/`` end-to-end::

    python -m new_enzyme_function_prediction.features.forgeas.data \
        --project-root /path/to/EnzymeML \
        --output-dir data/generated/forgeas_training \
        --min-seq-id 0.30 --coverage 0.5

The CLI writes: ``candidates.fasta``, ``test.fasta``, ``train_filtered.fasta``,
``manifest.json``, ``removed.txt``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults (mirror §5.2 of forgeas_design.md)
# ---------------------------------------------------------------------------

DEFAULT_MIN_SEQ_ID = 0.30
DEFAULT_COVERAGE = 0.5
DEFAULT_COV_MODE = 0
DEFAULT_MMSEQS_BINARY = "mmseqs"

# Test-set split labels as stored in clean_records.pkl
CLEAN_RECORDS_TEST_SPLITS = ("new392", "price149")

# Pickle paths relative to the EnzymeML project root
RELATIVE_PATHS = {
    "clean_records": "data/enzymeforge/processed/clean_records.pkl",
    "mechsplit": "data/enzymeforge/processed/mechsplit.pkl",
    "mcsa_entries": "new_enzyme_function_prediction/data/mcsa/mcsa_entries.pkl",
    "mcsa_mapping": "new_enzyme_function_prediction/data/mcsa/protein_mcsa_mapping.pkl",
    "uniprot_active_sites": (
        "new_enzyme_function_prediction/data/uniprot_active_sites/uniprot_active_sites.pkl"
    ),
}


# ---------------------------------------------------------------------------
# FASTA I/O
# ---------------------------------------------------------------------------

def read_fasta(path: str | Path) -> dict[str, str]:
    """Read a FASTA file into an ordered ``{id: sequence}`` dict.

    Uses Biopython. Sequence IDs are the first whitespace-delimited token
    after ``>`` (Biopython's ``record.id``). Duplicate IDs raise ``ValueError``.
    """
    from Bio import SeqIO

    path = Path(path)
    out: dict[str, str] = {}
    for record in SeqIO.parse(str(path), "fasta"):
        if record.id in out:
            raise ValueError(f"Duplicate FASTA id '{record.id}' in {path}")
        out[record.id] = str(record.seq)
    return out


def write_fasta(records: dict[str, str], path: str | Path, line_width: int = 60) -> None:
    """Write ``{id: sequence}`` to a FASTA file.

    Writes deterministically in the order given by the dict (Python 3.7+
    preserves insertion order). Wraps sequences at ``line_width``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w") as fh:
        for seq_id, sequence in records.items():
            fh.write(f">{seq_id}\n")
            for i in range(0, len(sequence), line_width):
                fh.write(sequence[i : i + line_width])
                fh.write("\n")


# ---------------------------------------------------------------------------
# MMseqs2 subprocess wrapper
# ---------------------------------------------------------------------------

@dataclass
class MMseqsHit:
    query: str
    target: str
    fident: float
    alnlen: int
    evalue: float
    bits: float


def run_mmseqs_easy_search(
    query_fasta: str | Path,
    target_fasta: str | Path,
    *,
    min_seq_id: float = DEFAULT_MIN_SEQ_ID,
    coverage: float = DEFAULT_COVERAGE,
    cov_mode: int = DEFAULT_COV_MODE,
    tmp_dir: str | Path | None = None,
    mmseqs_binary: str = DEFAULT_MMSEQS_BINARY,
    max_seqs: int = 300,
    extra_args: Iterable[str] | None = None,
) -> list[MMseqsHit]:
    """Run ``mmseqs easy-search`` and return the parsed hit list.

    Each hit reports one query → target match that passed the
    ``--min-seq-id`` and ``-c`` thresholds. A query may appear in multiple
    hits if it has multiple target matches.

    Parameters
    ----------
    query_fasta : path
        Query sequences (we use this for training candidates).
    target_fasta : path
        Target sequences to search against (we use this for test proteins).
    min_seq_id : float
        ``--min-seq-id``. Pairwise identity threshold in [0, 1].
    coverage : float
        ``-c``. Alignment coverage threshold in [0, 1].
    cov_mode : int
        ``--cov-mode``. 0 = bidirectional, 1 = target, 2 = query.
    tmp_dir : path or None
        Working directory for MMseqs2. If None, a temp directory is
        created and cleaned up on exit.
    mmseqs_binary : str
        Path to the ``mmseqs`` executable. Default: ``"mmseqs"`` (on PATH).
    max_seqs : int
        ``--max-seqs``. Maximum hits per query (default 300).
    extra_args : iterable of str or None
        Additional flags appended to the command line.

    Returns
    -------
    list of MMseqsHit

    Raises
    ------
    FileNotFoundError
        If ``mmseqs_binary`` is not found on PATH.
    subprocess.CalledProcessError
        If MMseqs2 exits with a non-zero status.
    """
    query_fasta = Path(query_fasta).resolve()
    target_fasta = Path(target_fasta).resolve()

    if shutil.which(mmseqs_binary) is None:
        raise FileNotFoundError(
            f"MMseqs2 binary '{mmseqs_binary}' not found on PATH. "
            "Install with `conda install -c bioconda mmseqs2` or provide "
            "`mmseqs_binary` explicitly."
        )

    cleanup_tmp = tmp_dir is None
    if tmp_dir is None:
        tmp_dir = Path(tempfile.mkdtemp(prefix="forgeas_mmseqs_"))
    else:
        tmp_dir = Path(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

    result_path = tmp_dir / "hits.m8"
    mmseqs_work = tmp_dir / "tmp"

    # Tabular output columns. Keep the order in sync with the MMseqsHit fields
    # we parse below.
    fmt_cols = "query,target,fident,alnlen,evalue,bits"

    cmd = [
        mmseqs_binary, "easy-search",
        str(query_fasta), str(target_fasta),
        str(result_path), str(mmseqs_work),
        "--min-seq-id", str(min_seq_id),
        "-c", str(coverage),
        "--cov-mode", str(cov_mode),
        "--max-seqs", str(max_seqs),
        "--format-mode", "0",
        "--format-output", fmt_cols,
    ]
    if extra_args:
        cmd.extend(extra_args)

    logger.info("Running MMseqs2: %s", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        logger.error("MMseqs2 failed (exit %s)\nstdout:\n%s\nstderr:\n%s",
                     exc.returncode, exc.stdout, exc.stderr)
        raise

    hits: list[MMseqsHit] = []
    if result_path.exists():
        with result_path.open() as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 6:
                    continue
                hits.append(
                    MMseqsHit(
                        query=parts[0],
                        target=parts[1],
                        fident=float(parts[2]),
                        alnlen=int(parts[3]),
                        evalue=float(parts[4]),
                        bits=float(parts[5]),
                    )
                )

    if cleanup_tmp:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return hits


def get_mmseqs_version(mmseqs_binary: str = DEFAULT_MMSEQS_BINARY) -> str:
    """Return the MMseqs2 version string, or ``'unknown'`` on failure."""
    if shutil.which(mmseqs_binary) is None:
        return "unknown (not installed)"
    try:
        out = subprocess.run(
            [mmseqs_binary, "version"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip() or "unknown"
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


# ---------------------------------------------------------------------------
# Leakage filter (core)
# ---------------------------------------------------------------------------

# Type alias for the injectable MMseqs runner. A runner receives the query +
# target FASTA paths and the threshold kwargs, and returns a list of MMseqsHit.
MMseqsRunner = Callable[..., list[MMseqsHit]]


@dataclass
class FilterManifest:
    """Schema for the leakage filter manifest.

    This is committed to git alongside the filtered FASTA so that the
    filter can be audited after the fact (paper reviewer request, future
    re-training, etc). The ``arg_hash`` lets us detect silent drift if
    someone re-runs the filter with different thresholds.
    """

    filter_date: str
    mmseqs_version: str
    min_seq_id: float
    coverage: float
    cov_mode: int
    candidate_count: int
    test_count: int
    removed_count: int
    retained_count: int
    test_sources: list[str]
    candidate_source: str
    arg_hash: str
    mmseqs_args: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "filter_date": self.filter_date,
            "mmseqs_version": self.mmseqs_version,
            "min_seq_id": self.min_seq_id,
            "coverage": self.coverage,
            "cov_mode": self.cov_mode,
            "candidate_count": self.candidate_count,
            "test_count": self.test_count,
            "removed_count": self.removed_count,
            "retained_count": self.retained_count,
            "test_sources": self.test_sources,
            "candidate_source": self.candidate_source,
            "arg_hash": self.arg_hash,
            "mmseqs_args": self.mmseqs_args,
        }


def _compute_arg_hash(
    candidate_fasta: Path, test_fasta: Path, min_seq_id: float, coverage: float, cov_mode: int
) -> str:
    """Stable SHA256 hash of the filter arguments + input file sizes.

    This is NOT a content hash of the FASTA files themselves (would be
    slow for large files) — it only captures file paths, sizes, mtimes,
    and the threshold arguments. The manifest uses this to detect "was
    the filter re-run with different inputs" in a cheap way.
    """
    h = hashlib.sha256()
    for p in (candidate_fasta, test_fasta):
        h.update(str(p.resolve()).encode())
        try:
            stat = p.stat()
            h.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
        except FileNotFoundError:
            h.update(b"missing")
    h.update(f"{min_seq_id}:{coverage}:{cov_mode}".encode())
    return h.hexdigest()[:16]


def filter_training_candidates(
    candidate_fasta: str | Path,
    test_fasta: str | Path,
    *,
    min_seq_id: float = DEFAULT_MIN_SEQ_ID,
    coverage: float = DEFAULT_COVERAGE,
    cov_mode: int = DEFAULT_COV_MODE,
    tmp_dir: str | Path | None = None,
    mmseqs_runner: MMseqsRunner | None = None,
    test_sources: list[str] | None = None,
    candidate_source: str = "unknown",
) -> tuple[dict[str, str], set[str], FilterManifest]:
    """Remove training candidates that hit any test protein at ≥ ``min_seq_id``.

    Parameters
    ----------
    candidate_fasta, test_fasta : path
        FASTA files as produced by :func:`write_fasta` /
        :func:`build_candidate_fasta_from_pickles` /
        :func:`build_test_fasta_from_pickles`.
    min_seq_id, coverage, cov_mode : float / int
        MMseqs2 thresholds. Defaults match §5.2 of the design doc.
    tmp_dir : path or None
        MMseqs2 working directory; temp dir created if None.
    mmseqs_runner : callable or None
        If provided, called instead of :func:`run_mmseqs_easy_search`. Used
        by tests to inject synthetic hit lists without invoking MMseqs2.
        Must have the same signature as :func:`run_mmseqs_easy_search`.
    test_sources, candidate_source : list[str] / str
        Human-readable provenance strings recorded in the manifest. Do not
        affect filtering logic.

    Returns
    -------
    filtered_records : dict[str, str]
        The subset of candidates whose IDs had NO hit at or above
        ``min_seq_id`` against any target.
    removed_ids : set[str]
        The set of candidate IDs that WERE removed (i.e. hit at least one
        test protein). Useful for logging / the removed.txt artifact.
    manifest : FilterManifest
        Fully populated manifest ready to serialize.
    """
    candidate_fasta = Path(candidate_fasta)
    test_fasta = Path(test_fasta)

    if not candidate_fasta.exists():
        raise FileNotFoundError(f"candidate FASTA not found: {candidate_fasta}")
    if not test_fasta.exists():
        raise FileNotFoundError(f"test FASTA not found: {test_fasta}")

    candidates = read_fasta(candidate_fasta)
    targets = read_fasta(test_fasta)

    runner = mmseqs_runner if mmseqs_runner is not None else run_mmseqs_easy_search

    hits = runner(
        candidate_fasta,
        test_fasta,
        min_seq_id=min_seq_id,
        coverage=coverage,
        cov_mode=cov_mode,
        tmp_dir=tmp_dir,
    )

    # A candidate is removed if it has ANY hit against ANY test protein at
    # or above min_seq_id. MMseqs2 already filtered by --min-seq-id, so
    # every returned hit is a removal trigger; but we double-check fident
    # here as a defensive guard against flag drift.
    removed_ids: set[str] = set()
    for hit in hits:
        if hit.fident + 1e-9 >= min_seq_id:
            removed_ids.add(hit.query)

    filtered_records = {
        seq_id: seq for seq_id, seq in candidates.items() if seq_id not in removed_ids
    }

    manifest = FilterManifest(
        filter_date=datetime.now(timezone.utc).isoformat(),
        mmseqs_version=get_mmseqs_version(),
        min_seq_id=min_seq_id,
        coverage=coverage,
        cov_mode=cov_mode,
        candidate_count=len(candidates),
        test_count=len(targets),
        removed_count=len(removed_ids),
        retained_count=len(filtered_records),
        test_sources=test_sources or [],
        candidate_source=candidate_source,
        arg_hash=_compute_arg_hash(
            candidate_fasta, test_fasta, min_seq_id, coverage, cov_mode
        ),
        mmseqs_args=[
            f"--min-seq-id {min_seq_id}",
            f"-c {coverage}",
            f"--cov-mode {cov_mode}",
        ],
    )

    logger.info(
        "Leakage filter: %d candidates → %d retained, %d removed "
        "(threshold %.2f identity, %.2f coverage)",
        len(candidates), len(filtered_records), len(removed_ids),
        min_seq_id, coverage,
    )

    return filtered_records, removed_ids, manifest


def write_manifest(manifest: FilterManifest, path: str | Path) -> None:
    """Serialize a :class:`FilterManifest` to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=False) + "\n")


# ---------------------------------------------------------------------------
# FASTA builders from existing pickles
# ---------------------------------------------------------------------------

def _load_pickle(path: str | Path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def build_test_fasta_from_pickles(
    clean_records_path: str | Path,
    mechsplit_path: str | Path,
    output_fasta: str | Path,
) -> tuple[int, dict[str, int]]:
    """Build the combined test FASTA from clean_records + mechsplit pickles.

    The test FASTA includes every protein in:

    - ``clean_records.pkl`` with ``split in {"new392", "price149"}``
    - ``mechsplit.pkl["test_entries"]`` (resolved to sequences via
      ``clean_records.pkl``, joined by UniProt ID).

    Proteins that appear in multiple sources are written once.

    Returns
    -------
    total : int
        Number of unique test proteins written.
    per_source_counts : dict[str, int]
        Breakdown by source: new392, price149, mechsplit.
    """
    records = _load_pickle(clean_records_path)
    mechsplit = _load_pickle(mechsplit_path)

    # Build a lookup from UniProt ID → sequence.
    id_to_seq: dict[str, str] = {}
    split_to_ids: dict[str, list[str]] = {"new392": [], "price149": [], "mechsplit": []}

    for rec in records:
        entry = rec.get("entry")
        seq = rec.get("sequence")
        split = rec.get("split")
        if not entry or not seq:
            continue
        id_to_seq[entry] = seq
        if split in CLEAN_RECORDS_TEST_SPLITS:
            split_to_ids[split].append(entry)

    mechsplit_test_entries = mechsplit.get("test_entries", []) if isinstance(mechsplit, dict) else []
    split_to_ids["mechsplit"] = list(mechsplit_test_entries)

    # Combine into a single unique set of (id, sequence) pairs, preserving
    # the order new392 → price149 → mechsplit for reproducibility.
    seen: set[str] = set()
    combined: dict[str, str] = {}
    per_source_counts = {"new392": 0, "price149": 0, "mechsplit": 0}

    for source in ("new392", "price149", "mechsplit"):
        for seq_id in split_to_ids[source]:
            if seq_id in seen:
                continue
            sequence = id_to_seq.get(seq_id)
            if sequence is None:
                logger.warning(
                    "Test protein %r (%s) has no sequence in clean_records; skipping",
                    seq_id, source,
                )
                continue
            combined[seq_id] = sequence
            seen.add(seq_id)
            per_source_counts[source] += 1

    write_fasta(combined, output_fasta)
    return len(combined), per_source_counts


def build_candidate_fasta_from_pickles(
    clean_records_path: str | Path,
    mcsa_mapping_path: str | Path,
    uniprot_active_sites_path: str | Path,
    output_fasta: str | Path,
    *,
    exclude_test_ids: set[str] | None = None,
) -> tuple[int, dict[str, int]]:
    """Build the training candidate FASTA from M-CSA mapping + UniProt ACT_SITE.

    Candidate UniProt IDs come from the union of:

    - ``protein_mcsa_mapping.pkl`` keys (32k entries, direct M-CSA or EC
      transfer labels)
    - ``uniprot_active_sites.pkl`` keys (29k entries)

    Sequences are looked up in ``clean_records.pkl``. Candidates without a
    known sequence (not in clean_records) are skipped and counted in
    ``missing_sequence``.

    Parameters
    ----------
    exclude_test_ids : set or None
        Optional set of UniProt IDs to pre-exclude (e.g. any test ID that
        happens to appear in the candidate pools). This is a cheap exact-ID
        filter applied BEFORE the sequence-identity filter; it handles the
        trivial case where a test protein is literally in the training
        pool. The sequence-identity filter catches everything else.
    """
    records = _load_pickle(clean_records_path)
    mcsa_mapping = _load_pickle(mcsa_mapping_path)
    uniprot_active = _load_pickle(uniprot_active_sites_path)

    id_to_seq: dict[str, str] = {
        rec["entry"]: rec["sequence"]
        for rec in records
        if rec.get("entry") and rec.get("sequence")
    }

    candidate_ids: set[str] = set()
    counts = {
        "mcsa_mapping": len(mcsa_mapping) if hasattr(mcsa_mapping, "__len__") else 0,
        "uniprot_active": len(uniprot_active) if hasattr(uniprot_active, "__len__") else 0,
        "union": 0,
        "with_sequence": 0,
        "missing_sequence": 0,
        "excluded_as_test": 0,
    }

    if isinstance(mcsa_mapping, dict):
        candidate_ids.update(mcsa_mapping.keys())
    if isinstance(uniprot_active, dict):
        candidate_ids.update(uniprot_active.keys())
    counts["union"] = len(candidate_ids)

    exclude = exclude_test_ids or set()

    # Build the candidate FASTA in deterministic sorted order.
    combined: dict[str, str] = {}
    for seq_id in sorted(candidate_ids):
        if seq_id in exclude:
            counts["excluded_as_test"] += 1
            continue
        sequence = id_to_seq.get(seq_id)
        if sequence is None:
            counts["missing_sequence"] += 1
            continue
        combined[seq_id] = sequence
        counts["with_sequence"] += 1

    write_fasta(combined, output_fasta)
    return len(combined), counts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m new_enzyme_function_prediction.features.forgeas.data",
        description="Build the ForgeAS pretraining leakage filter artifacts.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="EnzymeML repo root. Pickle paths are resolved relative to this.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/generated/forgeas_training"),
        help="Where to write candidates.fasta / test.fasta / train_filtered.fasta / manifest.json",
    )
    parser.add_argument("--min-seq-id", type=float, default=DEFAULT_MIN_SEQ_ID)
    parser.add_argument("--coverage", type=float, default=DEFAULT_COVERAGE)
    parser.add_argument("--cov-mode", type=int, default=DEFAULT_COV_MODE)
    parser.add_argument(
        "--mmseqs-binary",
        default=DEFAULT_MMSEQS_BINARY,
        help="Path to the mmseqs binary (default: mmseqs on PATH).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    project_root: Path = args.project_root.resolve()
    output_dir: Path = (project_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    def _p(key: str) -> Path:
        return project_root / RELATIVE_PATHS[key]

    logger.info("Project root: %s", project_root)
    logger.info("Output dir: %s", output_dir)

    # Step 1: build the test FASTA
    test_fasta = output_dir / "test.fasta"
    test_total, test_counts = build_test_fasta_from_pickles(
        _p("clean_records"), _p("mechsplit"), test_fasta
    )
    logger.info("Test FASTA: %d proteins, breakdown %s", test_total, test_counts)

    # Step 2: build the candidate FASTA, excluding test IDs as a cheap pre-filter
    test_ids = set(read_fasta(test_fasta).keys())
    candidate_fasta = output_dir / "candidates.fasta"
    candidate_total, candidate_counts = build_candidate_fasta_from_pickles(
        _p("clean_records"),
        _p("mcsa_mapping"),
        _p("uniprot_active_sites"),
        candidate_fasta,
        exclude_test_ids=test_ids,
    )
    logger.info("Candidate FASTA: %d proteins, breakdown %s", candidate_total, candidate_counts)

    # Step 3: run the sequence-identity filter
    filtered, removed_ids, manifest = filter_training_candidates(
        candidate_fasta,
        test_fasta,
        min_seq_id=args.min_seq_id,
        coverage=args.coverage,
        cov_mode=args.cov_mode,
        tmp_dir=output_dir / "mmseqs_tmp",
        test_sources=["clean_records.new392", "clean_records.price149", "mechsplit.test_entries"],
        candidate_source="mcsa_mapping ∪ uniprot_active_sites",
    )

    # Step 4: write outputs
    filtered_fasta = output_dir / "train_filtered.fasta"
    write_fasta(filtered, filtered_fasta)

    removed_path = output_dir / "removed.txt"
    removed_path.write_text("\n".join(sorted(removed_ids)) + ("\n" if removed_ids else ""))

    manifest_path = output_dir / "manifest.json"
    write_manifest(manifest, manifest_path)

    logger.info("Wrote: %s", filtered_fasta)
    logger.info("Wrote: %s", removed_path)
    logger.info("Wrote: %s", manifest_path)
    logger.info(
        "Final counts: %d candidates → %d retained (%d removed by identity filter, "
        "%d excluded as test ID, %d missing sequence)",
        candidate_counts["union"],
        manifest.retained_count,
        manifest.removed_count,
        candidate_counts["excluded_as_test"],
        candidate_counts["missing_sequence"],
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
