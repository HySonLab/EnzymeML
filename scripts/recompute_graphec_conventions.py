#!/usr/bin/env python
"""Re-derive GraphEC's standard-split metrics under both macro-F1 conventions.

Table 1 reports GraphEC's macro F1 as .213, the sklearn-default
(y_true union y_pred) value that puts it on the same footing as EnzymeForge and
CLEAN. But the only GraphEC artifact on disk,
reports/graphec_baseline/graphec_standard.json, still holds .2847 -- the
lenient (y_true-only) value from the original eval harness. The .213 was
computed during the convention fix and recorded only in that commit's message,
so the paper's GraphEC cell had no artifact behind it, and
verify_paper_tables.py deliberately skips baseline rows.

This script recomputes both values from GraphEC's saved per-protein predictions
and writes them alongside, so every cell of Table 1 is backed by a file.

Usage:
    python scripts/recompute_graphec_conventions.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "reports/graphec_baseline/graphec_standard_predictions.npz"
LOGGED = ROOT / "reports/graphec_baseline/graphec_standard.json"
OUT = ROOT / "reports/graphec_baseline/graphec_standard_conventions.json"


def l1_map() -> np.ndarray:
    """Class index -> EC level-1 code, over the shared 5,106-class space."""
    import pickle
    ecm = pickle.loads((ROOT / "data/enzymeforge/processed/ec_mapping.pkl").read_bytes())
    idx_to_ec = {v: k for k, v in ecm["ec_to_idx"].items()}
    vocab: dict[str, int] = {}
    arr = np.zeros(ecm["num_classes"], dtype=np.int64)
    for i in range(ecm["num_classes"]):
        arr[i] = vocab.setdefault(idx_to_ec.get(i, "0").split(".")[0], len(vocab))
    return arr


def main() -> int:
    d = np.load(PRED, allow_pickle=True)
    y, p = d["targets"], d["preds"]
    logged = json.loads(LOGGED.read_text())
    L1 = l1_map()

    def l1(a: np.ndarray) -> np.ndarray:
        return L1[a]

    present = np.unique(y)
    result = {
        "n": int(len(y)),
        "accuracy": float(np.mean(y == p)),
        # The paper's convention: average over classes in y_true OR y_pred, so
        # false positives on classes absent from the test set are penalised.
        "macro_f1_union": float(f1_score(y, p, average="macro", zero_division=0)),
        # The original harness's convention, kept for comparison only.
        "macro_f1_ytrue_only": float(
            f1_score(y, p, average="macro", labels=present, zero_division=0)),
        "n_classes_ytrue": int(len(present)),
        "n_classes_union": int(len(np.union1d(y, p))),
        # Level 1 of the EC hierarchy. All seven L1 classes occur in the test
        # set, so the two averaging conventions coincide here.
        "acc_L1": float(np.mean(l1(y) == l1(p))),
        "f1_L1_union": float(f1_score(l1(y), l1(p), average="macro",
                                      zero_division=0)),
        "logged_accuracy": logged.get("accuracy"),
        "logged_macro_f1": logged.get("macro_f1"),
        "source": "reports/graphec_baseline/graphec_standard_predictions.npz",
    }

    if "scores" in d:
        scores = d["scores"].astype(np.float64)
        # Macro one-vs-rest over the classes present in y_true, scored on each
        # class's RAW score column. Renormalising the score matrix across a
        # subset of classes divides each row by a different constant, which
        # reorders samples within a class and silently yields a different
        # estimator (.9586 rather than .9412) -- so don't.
        aucs = [roc_auc_score((y == c).astype(int), scores[:, c])
                for c in present if 0 < int((y == c).sum()) < len(y)]
        result["auroc_macro_ovr"] = float(np.mean(aucs))
        result["auroc_n_classes"] = len(aucs)
        result["logged_auroc"] = logged.get("auroc")

    result["reproduces_logged_accuracy"] = bool(
        abs(result["accuracy"] - (logged.get("accuracy") or -1)) < 5e-4)
    result["reproduces_logged_macro_f1_as_ytrue_only"] = bool(
        abs(result["macro_f1_ytrue_only"] - (logged.get("macro_f1") or -1)) < 5e-4)

    OUT.write_text(json.dumps(result, indent=2))
    for k, v in result.items():
        print(f"  {k}: {v}")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
