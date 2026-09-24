#!/usr/bin/env python3
"""Paired significance tests (McNemar) over the per-sample predictions in
reports/ground_truth/.

Why
---
Reviewer comment #31 asked for significance testing, and none had been run. The
three-seed margins this paper reports are small relative to their spread --- the
gated-fusion effects sit at 1.1--2.3 pooled standard deviations --- so "A beats
B by N pp" needs a test behind it before it is stated as a finding.

Method
------
McNemar's exact test on paired correct/incorrect outcomes over the same test
proteins. Only the discordant pairs carry information: n10 (A right, B wrong)
and n01 (A wrong, B right), tested against Binomial(n10 + n01, 0.5). The exact
test is used rather than the chi-square approximation because several
comparisons here have few discordant pairs.

Seeds are handled by running the test once per seed and reporting all three.
Pooling predictions across seeds would triple the apparent sample size while
reusing the same 541 (or 6,309) proteins, which is not a valid n. A comparison
is called consistent only if every seed agrees in sign and significance.

Holm-Bonferroni correction is applied across the whole family of tests within a
split, since a dozen pairwise comparisons on one test set will otherwise turn up
a spurious p < 0.05 by construction.

Usage:
    python scripts/significance_tests.py
    python scripts/significance_tests.py --level acc_L1 --split mechsplit
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
GT = ROOT / "reports/ground_truth"
SEEDS = (42, 43, 44)

ROWS = {
    "standard": ["baseline_no_forgeas", "gated_baseline", "gated_forgeas",
                 "gated_ar_baseline", "gated_ar_forgeas"],
    "mechsplit": ["baseline_no_forgeas", "gated_baseline", "ar_baseline",
                  "ar_scalar_forgeas", "gated_forgeas"],
}
DISPLAY = {
    "clean": "CLEAN", "graphec": "GraphEC",
    "baseline_no_forgeas": "EF base", "gated_baseline": "EF+G",
    "gated_forgeas": "EF+G+FA", "gated_ar_baseline": "EF+G+AR",
    "gated_ar_forgeas": "EF+G+AR+FA", "ar_baseline": "EF+AR",
    "ar_scalar_forgeas": "EF+AR+FA(sc)",
}


def level_arrays() -> dict[str, np.ndarray]:
    """Map class index -> prefix code at each EC depth."""
    ecm = pickle.load(open(ROOT / "data/enzymeforge/processed/ec_mapping.pkl", "rb"))
    idx_to_ec = {v: k for k, v in ecm["ec_to_idx"].items()}
    n = ecm["num_classes"]
    out = {}
    for lvl in range(4):
        vocab: dict[str, int] = {}
        arr = np.zeros(n, dtype=np.int64)
        for i in range(n):
            parts = idx_to_ec.get(i, "0.0.0.0").split(".")
            while len(parts) < 4:
                parts.append("0")
            arr[i] = vocab.setdefault(".".join(parts[: lvl + 1]), len(vocab))
        out[f"acc_L{lvl + 1}"] = arr
    return out


LEVELS = level_arrays()


def correct_vector(split: str, row: str, seed: int, level: str) -> np.ndarray | None:
    """Per-protein correct/incorrect at ``level``.

    CLEAN is stored as EC strings rather than class indices (it is a retrieval
    method with its own label space), so it is truncated by string prefix; the
    EnzymeForge rows are indexed through the shared EC level maps. Both end up
    as boolean vectors over the same canonical test-ID order, which is what the
    pairing requires. CLEAN has no seeds, so ``seed`` is ignored for it.
    """
    if row == "clean":
        f = GT / split / "clean_pred.npz"
        if not f.exists():
            return None
        d = np.load(f, allow_pickle=True)
        pred = np.array([str(x) for x in d["preds"]])
        y = np.array([str(x) for x in d["targets"]])
        if level == "accuracy":
            return pred == y
        lvl = int(level[-1])

        def cut(a: np.ndarray) -> np.ndarray:
            return np.array([".".join(x.split(".")[:lvl]) for x in a])

        return cut(pred) == cut(y)

    if row == "graphec":
        # Standard split only: the MechSplit retrain covered 2.3% of the data
        # and is not a usable comparison (see Supplementary S13).
        #
        # Use the label-diffused predictions at lambda=1, GraphEC's complete
        # pipeline at its most favourable setting. Testing against the
        # undiffused scores would compare CLEAN's full inference to GraphEC's
        # network alone and inflate every margin.
        f = ROOT / "reports/graphec_baseline/graphec_standard_diffusion_predictions.npz"
        if split != "standard" or not f.exists():
            return None
        d = np.load(f, allow_pickle=True)
        d = {"names": d["names"], "targets": d["targets"],
             "preds": d["preds_lambda_1"]}
        # GraphEC stores protein names; reorder to the canonical test order
        # rather than assuming it. The canonical order is the one CLEAN's dump
        # is keyed to, which is in turn verified against the EF dumps.
        cf = GT / split / "clean_pred.npz"
        if cf.exists():
            ids = [str(x) for x in np.load(cf, allow_pickle=True)["ids"]]
            pos = {n: i for i, n in enumerate(str(x) for x in d["names"])}
            if set(ids) != set(pos):
                return None
            perm = np.array([pos[n] for n in ids])
        else:
            perm = np.arange(len(d["preds"]))
        pred, y = d["preds"][perm], d["targets"][perm]
        if level == "accuracy":
            return pred == y
        m = LEVELS[level]
        return m[pred] == m[y]

    f = GT / split / f"{row}_seed{seed}_pred.npz"
    if not f.exists():
        return None
    d = np.load(f)
    pred, y = d["preds"], d["targets"]
    if level == "accuracy":
        return pred == y
    m = LEVELS[level]
    return m[pred] == m[y]


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar. Returns (n10, n01, p) for 'a better than b'."""
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    if n10 + n01 == 0:
        return n10, n01, 1.0
    return n10, n01, binomtest(n10, n10 + n01, 0.5).pvalue


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, order preserved."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="both", choices=["standard", "mechsplit", "both"])
    ap.add_argument("--level", default=None,
                    help="accuracy | acc_L1 | acc_L2 | acc_L3 (default: a sensible set)")
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    splits = ["standard", "mechsplit"] if args.split == "both" else [args.split]
    results: dict = {}

    for split in splits:
        levels = ([args.level] if args.level else
                  (["accuracy", "acc_L1"] if split == "standard"
                   else ["acc_L1", "acc_L2", "acc_L3"]))
        rows = [r for r in (ROWS[split] + ["clean", "graphec"])
                if all(correct_vector(split, r, s, "accuracy") is not None for s in SEEDS)]
        if len(rows) < 2:
            print(f"[{split}] fewer than two rows have saved predictions; "
                  f"run scripts/recompute_ground_truth.py first")
            continue

        print("=" * 96)
        print(f"{split}: McNemar exact, per seed, Holm-corrected within the split")
        print("=" * 96)

        tests = []
        for level in levels:
            for a, b in itertools.combinations(rows, 2):
                for seed in SEEDS:
                    va = correct_vector(split, a, seed, level)
                    vb = correct_vector(split, b, seed, level)
                    n10, n01, p = mcnemar(va, vb)
                    tests.append({"level": level, "a": a, "b": b, "seed": seed,
                                  "n10": n10, "n01": n01, "p_raw": p,
                                  "delta_pp": float((va.mean() - vb.mean()) * 100)})
        adj = holm([t["p_raw"] for t in tests])
        for t, q in zip(tests, adj):
            t["p_holm"] = q

        # summarise per (level, pair): consistent only if all seeds agree
        print(f"\n{'level':9s} {'comparison':30s} {'delta pp (per seed)':>26s} "
              f"{'p_holm (per seed)':>26s}  verdict")
        for level in levels:
            for a, b in itertools.combinations(rows, 2):
                ts = [t for t in tests
                      if t["level"] == level and t["a"] == a and t["b"] == b]
                ds = [t["delta_pp"] for t in ts]
                qs = [t["p_holm"] for t in ts]
                same_sign = all(d > 0 for d in ds) or all(d < 0 for d in ds)
                all_sig = all(q < args.alpha for q in qs)
                verdict = ("SIGNIFICANT" if same_sign and all_sig else
                           "n.s." if not all_sig else "inconsistent sign")
                label = f"{DISPLAY[a]} vs {DISPLAY[b]}"
                print(f"{level:9s} {label:30s} "
                      f"{', '.join(f'{d:+5.1f}' for d in ds):>26s} "
                      f"{', '.join(f'{q:.3f}' for q in qs):>26s}  {verdict}")
        results[split] = tests

    outdir = ROOT / "reports/significance"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "mcnemar.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {outdir.relative_to(ROOT)}/mcnemar.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
