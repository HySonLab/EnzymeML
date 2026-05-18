"""Generate UniProt ID lists for the ablation sweep (item 2 of the post-M8 cleanup).

Produces three newline-delimited files under ``--output-dir`` (default
``enzymeforge_v2/ablation/ids/``):

- ``train.txt`` — UniProt IDs from the leakage-filtered training FASTA
  (the ``train_filtered.fasta`` produced by M1). These are the proteins
  that ForgeAS pretrained on + that the v2 sweep trains on.
- ``mechsplit.txt`` — UniProt IDs from ``mechsplit.pkl["test_entries"]``.
  These are the MechSplit holdout proteins used to evaluate rows 0-11
  on mechanism-clustered generalization.
- ``standard.txt`` — UniProt IDs from ``clean_records.pkl`` where
  ``split`` is ``"new392"`` or ``"price149"``. These are the standard
  CLEAN test set + Price-149 holdouts.

Each output file is UTF-8 with one UniProt accession per line, no
header, sorted in the same order the source file enumerates them. The
sweep driver in :mod:`enzymeforge_v2.ablation.run_sweep` reads these
files via its ``--train-uniprot-ids-file`` / ``--mechsplit-test-ids-file``
/ ``--standard-test-ids-file`` flags.

## Why a separate script?

Before this helper, the sweep README said "the operator produces the ID
lists by hand" which was the most error-prone step in the pipeline.
Automating it means:

1. The sweep is reproducible from raw artifacts + one command.
2. Drift between the leakage filter output and the sweep input is
   impossible (both read the same upstream files).
3. A future reader doesn't have to guess how to build the ID lists.

## CLI

::

    python -m enzymeforge_v2.ablation.make_ids \\
        --filtered-fasta data/generated/forgeas_training/train_filtered.fasta \\
        --mechsplit-pkl   data/enzymeforge/processed/mechsplit.pkl \\
        --clean-records-pkl data/enzymeforge/processed/clean_records.pkl \\
        --output-dir      enzymeforge_v2/ablation/ids/
"""
from __future__ import annotations

import argparse
import logging
import pickle
import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# UniProt IDs with these split tags in clean_records.pkl are the
# "standard split" test proteins. M1's test FASTA uses the same set.
STANDARD_TEST_SPLITS = ("new392", "price149")


# ---------------------------------------------------------------------------
# Core builders — pure functions over already-loaded data (easy to test)
# ---------------------------------------------------------------------------

def ids_from_fasta_text(fasta_text: str) -> list[str]:
    """Extract UniProt IDs from a FASTA text blob.

    A UniProt ID is the first whitespace-delimited word after ``>`` on
    each header line. Duplicates are preserved in first-seen order.
    """
    seen: set[str] = set()
    out: list[str] = []
    for line in fasta_text.splitlines():
        if not line.startswith(">"):
            continue
        header_body = line[1:].strip()
        if not header_body:
            continue
        first_word = header_body.split()[0]
        if first_word and first_word not in seen:
            seen.add(first_word)
            out.append(first_word)
    return out


def ids_from_mechsplit(mechsplit: dict) -> list[str]:
    """Return ``mechsplit["test_entries"]`` as a unique, order-preserving list.

    Accepts either a dict with a ``"test_entries"`` key or a list of
    UniProt IDs (for backward compatibility with older pickle formats).
    """
    if isinstance(mechsplit, dict):
        entries = mechsplit.get("test_entries", [])
    else:
        entries = list(mechsplit)
    seen: set[str] = set()
    out: list[str] = []
    for entry in entries:
        if isinstance(entry, str) and entry not in seen:
            seen.add(entry)
            out.append(entry)
    return out


def ids_from_clean_records_splits(
    records: list[dict],
    splits: tuple[str, ...] = STANDARD_TEST_SPLITS,
) -> list[str]:
    """Return UniProt IDs from clean_records whose ``split`` is in ``splits``.

    Preserves the enumeration order of ``records``. Duplicates are
    dropped. Records with no ``entry`` field are skipped.
    """
    seen: set[str] = set()
    out: list[str] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        if rec.get("split") not in splits:
            continue
        entry = rec.get("entry")
        if not entry or entry in seen:
            continue
        seen.add(entry)
        out.append(entry)
    return out


def write_ids(ids: list[str], path: Path) -> None:
    """Write a list of IDs as newline-delimited text."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(ids) + ("\n" if ids else ""))


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------

def build_all_id_lists(
    *,
    filtered_fasta: Path,
    mechsplit_pkl: Path,
    clean_records_pkl: Path,
    output_dir: Path,
) -> dict[str, int]:
    """Produce ``train.txt``, ``mechsplit.txt``, ``standard.txt`` under ``output_dir``.

    Returns a dict of counts (one per output file) for logging + the sweep manifest.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Train ---
    if not filtered_fasta.exists():
        raise FileNotFoundError(
            f"filtered FASTA not found: {filtered_fasta}. "
            "Run `python -m new_enzyme_function_prediction.features.forgeas.data` "
            "first to generate it (M1)."
        )
    train_ids = ids_from_fasta_text(filtered_fasta.read_text())
    write_ids(train_ids, output_dir / "train.txt")
    logger.info("Wrote %d training IDs → %s",
                len(train_ids), output_dir / "train.txt")

    # --- MechSplit test ---
    if not mechsplit_pkl.exists():
        raise FileNotFoundError(
            f"MechSplit pickle not found: {mechsplit_pkl}. "
            "Expected the v1 data-prep notebook output."
        )
    with mechsplit_pkl.open("rb") as fh:
        mechsplit = pickle.load(fh)
    mechsplit_ids = ids_from_mechsplit(mechsplit)
    write_ids(mechsplit_ids, output_dir / "mechsplit.txt")
    logger.info("Wrote %d MechSplit test IDs → %s",
                len(mechsplit_ids), output_dir / "mechsplit.txt")

    # MechSplit train IDs (used by the sweep for the mechsplit split)
    if isinstance(mechsplit, dict) and "train_entries" in mechsplit:
        ms_train_ids = [e for e in mechsplit["train_entries"] if isinstance(e, str)]
        write_ids(ms_train_ids, output_dir / "train_mechsplit.txt")
        logger.info("Wrote %d MechSplit train IDs → %s",
                    len(ms_train_ids), output_dir / "train_mechsplit.txt")

    # --- Standard split test (new392 + price149) ---
    if not clean_records_pkl.exists():
        raise FileNotFoundError(
            f"clean_records pickle not found: {clean_records_pkl}. "
            "Expected the v1 data-prep notebook output."
        )
    with clean_records_pkl.open("rb") as fh:
        records = pickle.load(fh)
    standard_ids = ids_from_clean_records_splits(records)
    write_ids(standard_ids, output_dir / "standard.txt")
    logger.info("Wrote %d standard test IDs → %s",
                len(standard_ids), output_dir / "standard.txt")

    return {
        "train": len(train_ids),
        "mechsplit": len(mechsplit_ids),
        "standard": len(standard_ids),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m enzymeforge_v2.ablation.make_ids",
        description="Build train/mechsplit/standard UniProt ID lists for the ablation sweep.",
    )
    parser.add_argument(
        "--filtered-fasta", type=Path,
        default=Path("data/generated/forgeas_training/train_filtered.fasta"),
        help="Leakage-filtered training FASTA (M1 output).",
    )
    parser.add_argument(
        "--mechsplit-pkl", type=Path,
        default=Path("data/enzymeforge/processed/mechsplit.pkl"),
        help="MechSplit pickle containing test_entries.",
    )
    parser.add_argument(
        "--clean-records-pkl", type=Path,
        default=Path("data/enzymeforge/processed/clean_records.pkl"),
        help="clean_records.pkl (provides new392 + price149 split IDs).",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("enzymeforge_v2/ablation/ids"),
        help="Where to write train.txt / mechsplit.txt / standard.txt.",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    counts = build_all_id_lists(
        filtered_fasta=args.filtered_fasta,
        mechsplit_pkl=args.mechsplit_pkl,
        clean_records_pkl=args.clean_records_pkl,
        output_dir=args.output_dir,
    )
    logger.info("Summary: %s", counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
