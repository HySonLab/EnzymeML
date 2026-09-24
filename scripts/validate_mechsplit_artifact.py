#!/usr/bin/env python3
"""Check that the shipped MechSplit artifact has the properties the paper claims.

Why this exists
---------------
The script that built ``data/enzymeforge/processed/mechsplit.pkl`` is not in
this repository, and its absence is disclosed in Supplementary Section S1.
``scripts/build_mechsplit_v2.py`` is a *different* split (per-EC 70/30 with
deliberate L4 overlap) and it consumes ``mechsplit.pkl`` as input, so it cannot
regenerate it.

The split therefore cannot be rebuilt from source. What a reader can do instead
is verify that the artifact actually has the properties the benchmark's claims
rest on -- which is what this script does. The counts and the EC-overlap
statistics it prints are the ones quoted in the paper.

One definitional note, because it changes the answer: EC labels are
*multi-label* (``ec_labels.pkl`` holds a multi-hot vector per protein, since one
enzyme can carry several EC numbers). Counting only each protein's primary EC
from ``clean_records.pkl`` gives 222 test ECs of which 17 recur in train;
counting every assigned EC gives 293 test ECs of which 37 recur. The paper
quotes the multi-label numbers, which are the stricter and more honest ones --
they admit more train/test EC contact, not less.

The 313-with-zero-recurrence figure this note used to quote is neither: it
comes from comparing whole multi-EC annotation strings as single opaque
labels, so "2.7.7.18" and "2.7.7.18;3.6.1.41" count as different classes.

Exit code 0 if every property holds, 1 otherwise.

Usage:
    python scripts/validate_mechsplit_artifact.py
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data/enzymeforge/processed"

# What the paper asserts. Sources: methods.tex (counts), supplementary S2
# (M-CSA entry bookkeeping), supplementary S6 / results.tex (EC overlap).
EXPECT = {
    "n_train": 28_335,
    "n_test": 6_309,
    "n_total": 34_644,
    "num_clusters": 1_002,          # = assigned M-CSA entries, not clusters
    "mcsa_train_entries": 802,
    "mcsa_test_entries": 200,
    "n_test_ecs": 293,
    "n_recurring_ecs": 37,
    "n_unseen_ecs": 256,
    "pct_test_proteins_recurring": 5.93,
}


def main() -> int:
    split = pickle.load(open(PROC / "mechsplit.pkl", "rb"))
    labels = pickle.load(open(PROC / "ec_labels.pkl", "rb"))

    train, test = split["train_entries"], split["test_entries"]
    stats = split["stats"]
    failures: list[str] = []

    def check(name: str, got, exp=None) -> None:
        exp = EXPECT[name] if exp is None else exp
        ok = (abs(got - exp) < 0.01 if isinstance(exp, float) else got == exp)
        print(f"  {'ok ' if ok else 'FAIL'}  {name}: {got}"
              + ("" if ok else f" (expected {exp})"))
        if not ok:
            failures.append(f"{name}: got {got}, paper says {exp}")

    print("counts")
    check("n_train", len(train))
    check("n_test", len(test))
    check("n_total", len(train) + len(test))
    check("num_clusters", split["num_clusters"])
    check("mcsa_train_entries", stats["mcsa_train_entries"])
    check("mcsa_test_entries", stats["mcsa_test_entries"])

    print("disjointness")
    overlap = len(set(train) & set(test))
    print(f"  {'ok ' if overlap == 0 else 'FAIL'}  accession overlap: {overlap}")
    if overlap:
        failures.append(f"{overlap} accessions appear in both partitions")
    # num_clusters is the M-CSA entry count; the paper says so explicitly
    # because the name invites the opposite reading.
    entry_sum = stats["mcsa_train_entries"] + stats["mcsa_test_entries"]
    print(f"  {'ok ' if entry_sum == split['num_clusters'] else 'FAIL'}  "
          f"num_clusters == train+test M-CSA entries: {entry_sum}")
    if entry_sum != split["num_clusters"]:
        failures.append("num_clusters is not the sum of assigned M-CSA entries")

    print("EC overlap (multi-label)")

    def ecs(acc: str) -> set[int]:
        t = labels.get(acc)
        return set() if t is None else set(t.nonzero().flatten().tolist())

    train_ecs = set().union(*(ecs(a) for a in train))
    test_ecs = set().union(*(ecs(a) for a in test))
    recurring = train_ecs & test_ecs
    n_touch = sum(1 for a in test if ecs(a) & recurring)
    check("n_test_ecs", len(test_ecs))
    check("n_recurring_ecs", len(recurring))
    check("n_unseen_ecs", len(test_ecs - train_ecs))
    check("pct_test_proteins_recurring", round(100 * n_touch / len(test), 2))

    print()
    if failures:
        print(f"{len(failures)} PROPERTY MISMATCH(ES):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("the shipped MechSplit artifact matches every property the paper claims")
    return 0


if __name__ == "__main__":
    sys.exit(main())
