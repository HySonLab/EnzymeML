"""Split the standard-split test set by structure/cofactor provenance and rescore.

Why this exists
---------------
The 541-protein standard test set is not homogeneous. It is the union of two
sources, and they differ in exactly the inputs EnzymeForge consumes:

* **NEW-392** (392 proteins) — 382 carry AlphaFold models (5 ESMFold, 5 of
  unrecorded source; counted on the server 2026-11-30), 280 carry a non-zero
  AlphaFill cofactor descriptor.
* **Price-149** (149 proteins) — *all* 149 are ESMFold predictions, and *all*
  149 carry an identically-zero cofactor descriptor.

So a quarter of the test set exercises two of the model's four modalities in a
degraded state. Table 1 reports only the pooled number, which cannot show
whether the EF-vs-CLEAN margin lives in the well-resourced subset. This script
recomputes the Table 1 columns on each subset separately.

Every method is scored by one implementation, in EC-string space, so EF (which
stores class indices) and CLEAN (which stores EC strings) go through identical
code. Macro F1 averages over the classes present in ``y_true ∪ y_pred`` — the
scikit-learn default, matching main-text Table 1.

Inputs are the saved per-protein predictions in ``reports/ground_truth/standard/``;
no checkpoint is re-run. The EF prediction arrays carry no ids, so their
ordering against ``ids/standard.txt`` is asserted rather than assumed.

Usage
-----
    python scripts/analysis_test_subset_sensitivity.py
    → reports/test_subset_sensitivity/summary.json + summary.md
"""
from __future__ import annotations

import json
import pickle
import statistics as st
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data/enzymeforge/processed"
GT = ROOT / "reports/ground_truth/standard"
OUT = ROOT / "reports/test_subset_sensitivity"

SEEDS = (42, 43, 44)
EF_ROWS = {
    "EF baseline": "baseline_no_forgeas",
    "EF + G + FA": "gated_forgeas",
    "EF + G + AR": "gated_ar_baseline",
    "EF + G + AR + FA": "gated_ar_forgeas",
}


def l1(ec: str) -> str:
    return str(ec).split(".")[0]


def score(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    """Accuracy / macro F1 / acc_L1 / f1_L1, all in EC-string space."""
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    t1 = np.array([l1(e) for e in yt])
    p1 = np.array([l1(e) for e in yp])
    return {
        "n": int(len(yt)),
        "accuracy": float((yt == yp).mean()),
        # sklearn default: averages over labels present in y_true ∪ y_pred
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "acc_L1": float((t1 == p1).mean()),
        "f1_L1": float(f1_score(t1, p1, average="macro", zero_division=0)),
    }


def main() -> int:
    ids = [ln.strip() for ln in (ROOT / "enzymeforge_v2/ablation/ids/standard.txt")
           .read_text().splitlines() if ln.strip()]
    recs = pickle.loads((PROC / "clean_records.pkl").read_bytes())
    split_of = {r["entry"]: r.get("split") for r in recs}
    ec_of = {r["entry"]: str(r.get("ec", "")).split(";")[0].strip() for r in recs}

    ecm = pickle.loads((PROC / "ec_mapping.pkl").read_bytes())
    idx_to_ec, ec_to_idx = ecm["idx_to_ec"], ecm["ec_to_idx"]

    subsets = {
        "all (541)": list(range(len(ids))),
        "NEW-392 (AlphaFold + cofactors)": [i for i, u in enumerate(ids)
                                            if split_of.get(u) == "new392"],
        "Price-149 (ESMFold + zero cofactors)": [i for i, u in enumerate(ids)
                                                 if split_of.get(u) == "price149"],
    }

    # --- order guard: the EF arrays are positional, so prove the position map ---
    expected = np.array([ec_to_idx.get(ec_of[u], -1) for u in ids])
    probe = np.load(GT / "gated_ar_forgeas_seed42_pred.npz")["targets"]
    if not (expected == probe).all():
        raise SystemExit("EF prediction order does not match ids/standard.txt — abort")

    results: dict[str, dict] = {}

    # --- CLEAN (single run; stores EC strings + its own ids) ---
    cl = np.load(GT / "clean_pred.npz", allow_pickle=True)
    pos = {str(u): k for k, u in enumerate(cl["ids"])}
    if set(pos) != set(ids):
        raise SystemExit("CLEAN id set differs from the standard test set — abort")
    cl_pred = [str(cl["preds"][pos[u]]) for u in ids]
    cl_true = [str(cl["targets"][pos[u]]) for u in ids]
    results["CLEAN"] = {
        name: score([cl_true[i] for i in ix], [cl_pred[i] for i in ix])
        for name, ix in subsets.items()
    }

    # --- EnzymeForge rows (3 seeds each) ---
    for label, row in EF_ROWS.items():
        per_seed: dict[str, list[dict]] = {n: [] for n in subsets}
        for s in SEEDS:
            d = np.load(GT / f"{row}_seed{s}_pred.npz")
            pred = [idx_to_ec.get(int(v), "?") for v in d["preds"]]
            true = [idx_to_ec.get(int(v), "?") for v in d["targets"]]
            for name, ix in subsets.items():
                per_seed[name].append(score([true[i] for i in ix],
                                            [pred[i] for i in ix]))
        agg: dict[str, dict] = {}
        for name, runs in per_seed.items():
            agg[name] = {"n": runs[0]["n"]}
            for k in ("accuracy", "macro_f1", "acc_L1", "f1_L1"):
                vals = [r[k] for r in runs]
                agg[name][k] = {"mean": st.mean(vals), "std": st.stdev(vals),
                                "per_seed": dict(zip(map(str, SEEDS), vals))}
        results[label] = agg

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(
        {"subsets": {k: len(v) for k, v in subsets.items()}, "results": results},
        indent=2))

    # --- markdown ---
    lines = ["# Standard-split test set, partitioned by input provenance", "",
             "Recomputed from the saved per-protein predictions in",
             "`reports/ground_truth/standard/` by",
             "`scripts/analysis_test_subset_sensitivity.py`. EF rows are",
             "mean±std over seeds 42/43/44; CLEAN is a single run. Macro F1",
             "averages over `y_true ∪ y_pred` (scikit-learn default), as in",
             "main-text Table 1.", ""]
    for name in subsets:
        lines += [f"## {name} — {len(subsets[name])} proteins", "",
                  "| Model | Acc | mF1 | acc_L1 | f1_L1 |", "|---|---|---|---|---|"]
        for model in ["CLEAN"] + list(EF_ROWS):
            r = results[model][name]
            if model == "CLEAN":
                lines.append(f"| {model} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} "
                             f"| {r['acc_L1']:.3f} | {r['f1_L1']:.3f} |")
            else:
                c = [f"{r[k]['mean']:.3f}±{r[k]['std']:.3f}"
                     for k in ("accuracy", "macro_f1", "acc_L1", "f1_L1")]
                lines.append(f"| {model} | " + " | ".join(c) + " |")
        lines.append("")
        # margin of the headline config over CLEAN
        best = results["EF + G + AR + FA"][name]
        cln = results["CLEAN"][name]
        lines += ["EF + G + AR + FA vs CLEAN: "
                  + ", ".join(f"{k} {100 * (best[k]['mean'] - cln[k]):+.1f} pp"
                              for k in ("accuracy", "macro_f1", "acc_L1", "f1_L1")),
                  ""]
    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
