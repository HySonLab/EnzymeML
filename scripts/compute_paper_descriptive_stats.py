#!/usr/bin/env python3
"""Recompute the descriptive statistics quoted in the paper/supplement.

Backs the following manuscript claims directly from committed artifacts:
  * Test-set EC-class size distribution (Results / Methods):
      293 test EC classes; proteins-per-EC range 1-284, median 5,
      IQR [1, 19]; 83 singletons.
  * Cofactor co-occurrence (Methods para + Supplementary S4):
      MechSplit (canonical train+test): 84.6% of enzymes carry >=2
      distinct cofactor types; test set: 80.2%.

Inputs (all tracked / distributed via scripts/download_data.sh):
  data/enzymeforge/processed/ec_labels.pkl
  data/enzymeforge/processed/ec_mapping.pkl
  data/enzymeforge/processed/all_cofactors.pkl
  enzymeforge_v2/ablation/ids/{mechsplit,train_mechsplit}.txt

Usage:  python scripts/compute_paper_descriptive_stats.py
"""
import pickle
from collections import Counter
import numpy as np

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
PROC = ROOT / "data/enzymeforge/processed"
IDS = ROOT / "enzymeforge_v2/ablation/ids"


def load(p):
    with open(p, "rb") as f:
        return pickle.load(f)


def read_ids(p):
    return [line.strip() for line in open(p) if line.strip()]


def as_np(t):
    return t.numpy() if hasattr(t, "numpy") else np.asarray(t)


def ec_size_stats():
    ecl = load(PROC / "ec_labels.pkl")
    idx2ec = load(PROC / "ec_mapping.pkl")["idx_to_ec"]
    test = read_ids(IDS / "mechsplit.txt")
    c = Counter()
    for u in test:
        if u in ecl:
            for i in np.nonzero(as_np(ecl[u]))[0]:
                c[idx2ec[int(i)]] += 1
    s = np.array(sorted(c.values()))
    print("== Test EC-class size distribution ==")
    print(f"  test EC classes : {len(s)}")
    print(f"  proteins/EC     : min={s.min()} max={s.max()} "
          f"median={int(np.median(s))} IQR=[{int(np.percentile(s,25))}, "
          f"{int(np.percentile(s,75))}]")
    print(f"  singletons      : {(s==1).sum()}")


def cofactor_stats():
    cof = load(PROC / "all_cofactors.pkl")
    test = read_ids(IDS / "mechsplit.txt")
    train = read_ids(IDS / "train_mechsplit.txt")
    full = list(dict.fromkeys(train + test))

    def dist(idlist, name):
        c = Counter()
        n = 0
        for u in idlist:
            if u not in cof:
                continue
            a = as_np(cof[u])
            k = int((a.sum(0) > 0).sum()) if a.ndim == 2 else int((a > 0).sum())
            c[min(k, 4)] += 1
            n += 1
        ge2 = sum(c[k] for k in c if k >= 2)
        print(f"== Cofactor types :: {name} (n={n}) ==")
        for k in range(5):
            lbl = f"{k}+" if k == 4 else str(k)
            print(f"  {lbl} types: {c[k]:6d} ({100*c[k]/n:4.1f}%)")
        print(f"  >=2 types: {ge2:6d} ({100*ge2/n:4.1f}%)")

    dist(full, "MechSplit (train+test)")
    dist(test, "test set")


if __name__ == "__main__":
    ec_size_stats()
    print()
    cofactor_stats()
