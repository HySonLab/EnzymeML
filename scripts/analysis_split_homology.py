#!/usr/bin/env python
"""Measure train/test sequence homology for the standard split and MechSplit.

The paper's Supplementary "Sequence identity distribution" section claimed a
median nearest-neighbour identity of 38% (MechSplit) vs 42% (standard) with no
committed artifact behind it. This script produces that artifact.

For each split we search every test protein against that split's own training
set with MMseqs2 and keep, per test protein, the identity of its best hit under
two coverage regimes:

  full-length  -c 0.8 --cov-mode 0   both sequences 80%-covered by the
                                     alignment, i.e. a genuine full-length
                                     homolog rather than a shared domain
  local        -c 0.0                best local hit at any coverage

Reporting both matters: a permissive local search finds a hit for almost
everything, so a "median identity" quoted without a coverage floor says little
about whether a close homolog was available at training time.

Usage:
    python scripts/analysis_split_homology.py [--out reports/split_homology]
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

CLEAN_RECORDS = Path("data/enzymeforge/processed/clean_records.pkl")
MECHSPLIT = Path("data/enzymeforge/processed/mechsplit.pkl")
SENSITIVITY = "7.5"


def load_splits() -> dict[str, dict[str, list[str]]]:
    records = pickle.loads(CLEAN_RECORDS.read_bytes())
    seqs = {r["entry"]: r["sequence"] for r in records}

    standard_train = [r["entry"] for r in records if r["split"] == "train"]
    standard_test = [r["entry"] for r in records
                     if r["split"] in ("new392", "price149")]

    mech = pickle.loads(MECHSPLIT.read_bytes())
    # Entries are accessions into the same CLEAN record set.
    mech_train = [e for e in mech["train_entries"] if e in seqs]
    mech_test = [e for e in mech["test_entries"] if e in seqs]

    return seqs, {
        "standard": {"train": standard_train, "test": standard_test},
        "mechsplit": {"train": mech_train, "test": mech_test},
    }


def write_fasta(path: Path, ids: list[str], seqs: dict[str, str]) -> None:
    with path.open("w") as fh:
        for i in ids:
            fh.write(f">{i}\n{seqs[i]}\n")


def best_hits(query: Path, target: Path, workdir: Path, coverage: float,
              tag: str) -> dict[str, float]:
    """Best-hit fraction identity per query, excluding self-hits."""
    out = workdir / f"hits_{tag}.tsv"
    cmd = [
        "mmseqs", "easy-search", str(query), str(target), str(out),
        str(workdir / f"tmp_{tag}"),
        "-s", SENSITIVITY,
        "-c", str(coverage), "--cov-mode", "0",
        "--min-seq-id", "0.0",
        "-e", "1e-3",
        "--max-seqs", "300",
        "--format-output", "query,target,fident,alnlen,qcov,tcov",
        "--threads", "8", "-v", "1",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

    best: dict[str, float] = {}
    for line in out.read_text().splitlines():
        q, t, fident, _alnlen, _qcov, _tcov = line.split("\t")
        if q == t:  # a test protein must not score against itself
            continue
        f = float(fident)
        if f > best.get(q, -1.0):
            best[q] = f
    return best


def summarize(name: str, test_ids: list[str], train_ids: list[str],
              best: dict[str, float]) -> dict:
    ident = [best[i] for i in test_ids if i in best]
    no_hit = len(test_ids) - len(ident)
    q = statistics.quantiles(ident, n=100) if len(ident) > 1 else [0.0] * 99
    return {
        "split": name,
        "n_test": len(test_ids),
        "n_train": len(train_ids),
        "n_test_with_hit": len(ident),
        "frac_test_with_hit": len(ident) / len(test_ids),
        "n_test_without_hit": no_hit,
        "median_identity_of_hits": statistics.median(ident) if ident else None,
        "mean_identity_of_hits": statistics.fmean(ident) if ident else None,
        "p25_identity_of_hits": q[24] if ident else None,
        "p75_identity_of_hits": q[74] if ident else None,
        # Fractions are over ALL test proteins, so a missing hit counts as
        # "no homolog at this threshold" rather than being silently dropped.
        "frac_test_identity_ge_30": sum(v >= 0.30 for v in ident) / len(test_ids),
        "frac_test_identity_ge_50": sum(v >= 0.50 for v in ident) / len(test_ids),
        "frac_test_identity_ge_90": sum(v >= 0.90 for v in ident) / len(test_ids),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("reports/split_homology"))
    ap.add_argument("--keep-workdir", action="store_true")
    args = ap.parse_args()

    if shutil.which("mmseqs") is None:
        print("mmseqs not on PATH", file=sys.stderr)
        return 1

    seqs, splits = load_splits()
    args.out.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="split_homology_"))
    print(f"workdir: {workdir}")

    version = subprocess.run(["mmseqs", "version"], capture_output=True,
                             text=True).stdout.strip()
    result = {"mmseqs_version": version, "sensitivity": SENSITIVITY,
              "regimes": {}}

    for regime, coverage in (("full_length", 0.8), ("local", 0.0)):
        result["regimes"][regime] = {"coverage": coverage, "splits": {}}
        for name, ids in splits.items():
            qf = workdir / f"{name}_test.fasta"
            tf = workdir / f"{name}_train.fasta"
            write_fasta(qf, ids["test"], seqs)
            write_fasta(tf, ids["train"], seqs)
            print(f"[{regime}] {name}: {len(ids['test'])} test vs "
                  f"{len(ids['train'])} train")
            best = best_hits(qf, tf, workdir, coverage, f"{name}_{regime}")
            summary = summarize(name, ids["test"], ids["train"], best)
            result["regimes"][regime]["splits"][name] = summary
            print("   " + json.dumps({k: (round(v, 4) if isinstance(v, float)
                                          else v)
                                      for k, v in summary.items()}))

    (args.out / "split_homology.json").write_text(json.dumps(result, indent=2))
    print(f"\nwrote {args.out / 'split_homology.json'}")
    if not args.keep_workdir:
        shutil.rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
