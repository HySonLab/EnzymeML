#!/usr/bin/env python
"""Apply GraphEC's own label diffusion to its saved standard-split predictions.

Why this exists
---------------
Our GraphEC evaluation stopped one step short of GraphEC's pipeline.
baselines/run_graphec_eval.py ends at ``preds.sigmoid()``, which is the same
line as GraphEC's own EC_number/utils.py:116 -- but that file then calls
``LabelDiffusion`` at line 124 before reporting anything. Label diffusion is
not optional post-processing: the paper's abstract lists it as part of the
method, and its Figure 3D ablates it, so the published GraphEC numbers include
it.

Meanwhile scripts/eval_clean_baseline.py runs CLEAN through ``infer_maxsep``,
i.e. CLEAN's complete native inference including its homology retrieval. So we
were comparing CLEAN's whole method against GraphEC's neural network alone.
This script closes that asymmetry by running the real thing.

It reuses the saved sigmoid scores rather than re-running inference, which is
valid because GraphEC's EC_idx.pkl and our ec_mapping.pkl are the identical
5,106-class mapping (asserted below).

Standard split only. Label diffusion propagates EC labels from training
homologs, which is exactly the leakage that disqualifies GraphEC on MechSplit.

Usage:
    python scripts/run_graphec_label_diffusion.py
    python scripts/run_graphec_label_diffusion.py --seeds-only   # cheap probe
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
GRAPHEC = ROOT / "baselines/GraphEC"
PRED = ROOT / "reports/graphec_baseline/graphec_standard_predictions.npz"
OUT = ROOT / "reports/graphec_baseline/graphec_standard_diffusion.json"
# GraphEC's released pipeline evaluates these and reports index 1 (lambda=0.1).
LAMBDAS = [0, 0.1, 0.5, 1]


def load_sequences() -> dict[str, str]:
    recs = pickle.loads((ROOT / "data/enzymeforge/processed/clean_records.pkl").read_bytes())
    return {r["entry"]: r["sequence"] for r in recs}


def l1_map() -> np.ndarray:
    ecm = pickle.loads((ROOT / "data/enzymeforge/processed/ec_mapping.pkl").read_bytes())
    idx_to_ec = {v: k for k, v in ecm["ec_to_idx"].items()}
    vocab: dict[str, int] = {}
    arr = np.zeros(ecm["num_classes"], dtype=np.int64)
    for i in range(ecm["num_classes"]):
        arr[i] = vocab.setdefault(idx_to_ec.get(i, "0").split(".")[0], len(vocab))
    return arr


def count_seeds(test_fasta: Path) -> int:
    """How many training proteins the diffusion would pull in as label seeds."""
    out = Path(tempfile.mkdtemp()) / "testVStrain.tsv"
    train = GRAPHEC / "EC_number/data/EC_train.fa"
    db = out.with_suffix(".dmnd")
    subprocess.run(["diamond", "makedb", "--in", str(train), "-d", str(db),
                    "--quiet"], check=True)
    subprocess.run(["diamond", "blastp", "-d", str(db), "-q", str(test_fasta),
                    "-o", str(out), "--very-sensitive", "--quiet", "-p", "8"],
                   check=True)
    seeds = {line.split()[1] for line in out.read_text().splitlines()
             if float(line.split()[2]) / 100 > 0.1}
    return len(seeds)


def metrics(y: np.ndarray, scores: np.ndarray, L1: np.ndarray) -> dict:
    p = scores.argmax(axis=1)
    return {
        "accuracy": float(np.mean(y == p)),
        "macro_f1_union": float(f1_score(y, p, average="macro", zero_division=0)),
        "acc_L1": float(np.mean(L1[y] == L1[p])),
        "f1_L1_union": float(f1_score(L1[y], L1[p], average="macro",
                                      zero_division=0)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds-only", action="store_true")
    args_cli = ap.parse_args()

    # GraphEC's label space must be ours, or stacking predictions onto the
    # training label matrix would silently mix two different class orderings.
    g = pickle.loads((GRAPHEC / "EC_number/data/EC_idx.pkl").read_bytes())
    e = pickle.loads((ROOT / "data/enzymeforge/processed/ec_mapping.pkl").read_bytes())
    assert g == e["ec_to_idx"], "GraphEC and EnzymeForge EC index spaces differ"

    d = np.load(PRED, allow_pickle=True)
    names = [str(x) for x in d["names"]]
    y, raw = d["targets"], d["scores"].astype(np.float64)
    seqs = load_sequences()

    # The test FASTA order must match the score-matrix row order: the diffusion
    # concatenates seed sequences with this file and indexes the result
    # positionally.
    workdir = Path(tempfile.mkdtemp(prefix="graphec_diff_"))
    test_fasta = workdir / "test.fa"
    test_fasta.write_text("".join(f">{n}\n{seqs[n]}\n" for n in names))
    print(f"test set: {len(names)} proteins -> {test_fasta}")

    n_seeds = count_seeds(test_fasta)
    print(f"label seeds pulled from the training set: {n_seeds}")
    print(f"diffusion will invert a {n_seeds + len(names)} x "
          f"{n_seeds + len(names)} sparse matrix")
    if args_cli.seeds_only:
        return 0

    sys.path.insert(0, str(GRAPHEC / "EC_number"))
    import label_diffusion as ld
    ld.Diamond_PATH = ""                       # use the conda diamond on PATH
    ld.Dataset_Path = str(GRAPHEC / "EC_number/data") + "/"

    import os
    os.chdir(workdir)                          # it writes temp files into cwd
    preds = ld.LabelDiffusion(raw, LAMBDAS, SimpleNamespace(fasta=str(test_fasta)))
    os.chdir(ROOT)

    L1 = l1_map()
    result = {"n": len(names), "n_label_seeds": n_seeds,
              "lambdas": LAMBDAS, "by_lambda": {},
              "raw_no_diffusion": metrics(y, raw, L1)}
    for lam, sc in zip(LAMBDAS, preds):
        sc = np.asarray(sc)
        result["by_lambda"][str(lam)] = metrics(y, sc, L1)
        # AUROC on the raw per-class score columns -- NOT on a renormalised
        # matrix, which reorders samples within a class and yields a different
        # estimator. Matches how the EnzymeForge rows are scored.
        present = np.unique(y)
        aucs = [roc_auc_score((y == c).astype(int), sc[:, c])
                for c in present if 0 < int((y == c).sum()) < len(y)]
        result["by_lambda"][str(lam)]["auroc_macro_ovr"] = float(np.mean(aucs))

    # Persist the diffused scores so AUROC and the paired tests can use the
    # same predictions the table reports.
    np.savez_compressed(
        PRED.with_name("graphec_standard_diffusion_predictions.npz"),
        names=np.array(names), targets=y,
        **{f"scores_lambda_{lam}": np.asarray(sc).astype(np.float32)
           for lam, sc in zip(LAMBDAS, preds)},
        **{f"preds_lambda_{lam}": np.asarray(sc).argmax(axis=1).astype(np.int32)
           for lam, sc in zip(LAMBDAS, preds)})

    OUT.write_text(json.dumps(result, indent=2))
    print(f"\n{'lambda':>8s} {'acc':>8s} {'macroF1':>9s} {'acc_L1':>8s} {'f1_L1':>8s}")
    r = result["raw_no_diffusion"]
    print(f"{'raw':>8s} {r['accuracy']:8.4f} {r['macro_f1_union']:9.4f} "
          f"{r['acc_L1']:8.4f} {r['f1_L1_union']:8.4f}")
    for lam in LAMBDAS:
        m = result["by_lambda"][str(lam)]
        print(f"{lam:>8} {m['accuracy']:8.4f} {m['macro_f1_union']:9.4f} "
              f"{m['acc_L1']:8.4f} {m['f1_L1_union']:8.4f}")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
