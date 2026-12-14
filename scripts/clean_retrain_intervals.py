#!/usr/bin/env python3
"""Intervals against CLEAN with CLEAN's own run-to-run variance included.

CLEAN was originally trained once per split, so every EnzymeForge-vs-CLEAN
interval carried no training-variance term for CLEAN. scripts/train_clean_*.py
--seed N now gives seeded retrains (reports/clean_baseline/retrains/). This
script

  1. turns each retrain's maxsep output into a per-protein prediction file in
     the canonical test order (reports/ground_truth/<split>/clean_seed<N>_pred.npz),
     after checking it reproduces that retrain's own results JSON; and
  2. recomputes every comparison that involves CLEAN in an existing
     combined-interval table, treating CLEAN as several runs: the published run
     (stored as clean_pred.npz, CLEAN's default seed 1234) plus the retrains.

It changes no existing file: prediction files and the output table are new,
and both refuse to overwrite. The interval is the one combined_interval.py
already computes (cluster bootstrap over target-EC classes plus the per-arm
seed variance); a t-based interval with Welch-Satterthwaite degrees of freedom
is added alongside, because the variance terms rest on three or four runs.

Usage (Cheaha, repo root):
  python scripts/clean_retrain_intervals.py --split mechsplit
  python scripts/clean_retrain_intervals.py --split both \
      --extra-seeds seq_only_ar=42,43,44,45
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import significance_tests as st          # noqa: E402  (needs ec_mapping.pkl)
import combined_interval as ci           # noqa: E402
from extract_clean_predictions import parse_maxsep  # noqa: E402

ROOT = HERE.parent
RETRAIN = ROOT / "reports/clean_baseline/retrains"
TOL = 5e-4


def _trunc(a: np.ndarray, lvl: int) -> np.ndarray:
    return np.array([".".join(str(x).split(".")[:lvl]) for x in a])


def extract(split: str, seed: int) -> Path:
    """Write clean_seed<seed>_pred.npz for one retrain, verified against its JSON."""
    out = st.GT / split / f"clean_seed{seed}_pred.npz"
    if out.exists():
        print(f"  [{split} seed {seed}] {out.relative_to(ROOT)} exists; reusing it")
        return out
    csv_path = RETRAIN / f"clean_{split}_seed{seed}_maxsep.csv"
    ref_path = RETRAIN / f"clean_{split}_seed{seed}_results.json"
    for p in (csv_path, ref_path):
        if not p.exists():
            sys.exit(f"[{split} seed {seed}] {p.relative_to(ROOT)} missing: that retrain has not finished")
    base = np.load(st.GT / split / "clean_pred.npz", allow_pickle=True)
    ids = [str(x) for x in base["ids"]]
    targets = np.array([str(x) for x in base["targets"]])
    pred_map = parse_maxsep(csv_path)
    missing = [i for i in ids if i not in pred_map]
    if missing:
        sys.exit(f"[{split} seed {seed}] {len(missing)} of {len(ids)} test proteins have no "
                 f"prediction in {csv_path.name} (first: {missing[:3]}); nothing written")
    pred = np.array([pred_map[i] for i in ids])
    ref = json.loads(ref_path.read_text())
    got = {"num_samples": len(ids), "accuracy": float((pred == targets).mean())}
    for lvl in (1, 2, 3):
        got[f"acc_L{lvl}"] = float((_trunc(pred, lvl) == _trunc(targets, lvl)).mean())
    bad = [k for k in got if k in ref and abs(got[k] - ref[k]) > (0 if k == "num_samples" else TOL)]
    if bad:
        sys.exit(f"[{split} seed {seed}] recomputed {bad} disagree with {ref_path.name} "
                 f"({ {k: (round(got[k], 4), round(ref[k], 4)) for k in bad} }); nothing written")
    np.savez_compressed(out, ids=np.array(ids), preds=pred, targets=targets)
    print(f"  [{split} seed {seed}] verified against {ref_path.name}; wrote {out.relative_to(ROOT)}")
    return out


def clean_vector(split: str, seed: int, level: str) -> np.ndarray:
    """Per-protein correctness of one CLEAN run; seed 0 is the published run."""
    if seed == 0:
        v = st.correct_vector(split, "clean", 0, level)
        if v is None:
            sys.exit(f"reports/ground_truth/{split}/clean_pred.npz missing")
        return np.asarray(v)
    d = np.load(st.GT / split / f"clean_seed{seed}_pred.npz", allow_pickle=True)
    pred = np.array([str(x) for x in d["preds"]])
    y = np.array([str(x) for x in d["targets"]])
    if level == "accuracy":
        return pred == y
    lvl = int(level[-1])
    return _trunc(pred, lvl) == _trunc(y, lvl)


def t_interval(Ya: np.ndarray, Yb: np.ndarray, res: dict) -> tuple[float, float, float]:
    """Welch-Satterthwaite df over the cluster term and each arm's seed term."""
    acc_a, acc_b = Ya.mean(1) * 100, Yb.mean(1) * 100
    terms = [(res["se_cluster_pp"] ** 2, res["n_clusters"] - 1)]
    for acc in (acc_a, acc_b):
        if len(acc) > 1:
            terms.append((float(np.var(acc, ddof=1)) / len(acc), len(acc) - 1))
    tot = sum(v for v, _ in terms)
    den = sum(v * v / d for v, d in terms if v > 0)
    df = tot * tot / den if den > 0 else float("inf")
    half = float(stats.t.ppf(0.975, df)) * tot ** 0.5
    return df, res["delta_pp"] - half, res["delta_pp"] + half


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="both", choices=["standard", "mechsplit", "both"])
    ap.add_argument("--clean-seeds", default="1,2,3", help="retrain seeds; the published run is always included")
    ap.add_argument("--pairs", default="reports/jbhi_revision/combined_interval_results.csv",
                    help="existing table with split,level,a,b (and the old intervals)")
    ap.add_argument("--extra-seeds", action="append", default=[], help="row=42,43,44,45")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default=None)
    g = ap.parse_args()

    splits = ["standard", "mechsplit"] if g.split == "both" else [g.split]
    retrain_seeds = [int(x) for x in g.clean_seeds.split(",") if x]
    out = Path(g.out) if g.out else RETRAIN / f"combined_interval_clean{len(retrain_seeds) + 1}_{g.split}.csv"
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite it")
    pairs_path = ROOT / g.pairs
    if not pairs_path.exists():
        sys.exit(f"{g.pairs} not found; pass --pairs <table with split,level,a,b>")

    print("1. per-protein predictions for the retrains")
    for split in splits:
        for s in retrain_seeds:
            extract(split, s)
    clean_seeds = [0] + retrain_seeds

    print("\n2. CLEAN accuracy by run (percent)")
    for split in splits:
        levels = ["accuracy", "acc_L1", "acc_L2", "acc_L3"]
        print(f"  {split:10s} " + " ".join(f"{l:>9s}" for l in levels))
        A = np.array([[clean_vector(split, s, l).mean() * 100 for l in levels] for s in clean_seeds])
        for s, row in zip(clean_seeds, A):
            print(f"  {'published' if s == 0 else 'seed ' + str(s):10s} " + " ".join(f"{x:9.2f}" for x in row))
        print(f"  {'mean':10s} " + " ".join(f"{x:9.2f}" for x in A.mean(0)))
        print(f"  {'SD (n-1)':10s} " + " ".join(f"{x:9.2f}" for x in A.std(0, ddof=1)))

    extra = {}
    for e in g.extra_seeds:
        r, s = e.split("=")
        extra[r] = tuple(int(x) for x in s.split(","))

    def stack(split: str, row: str, level: str) -> np.ndarray:
        if row == "clean":
            return np.stack([clean_vector(split, s, level).astype(float) for s in clean_seeds])
        want = (0,) if row == "graphec" else extra.get(row, tuple(st.SEEDS))
        vs = [st.correct_vector(split, row, s, level) for s in want]
        if any(v is None for v in vs):
            sys.exit(f"missing prediction file for {split}/{row} among seeds {want}")
        return np.stack([np.asarray(v, dtype=float) for v in vs])

    print("\n3. comparisons that involve CLEAN")
    rows_in = [r for r in csv.DictReader(pairs_path.open())
               if r.get("split") in splits and "clean" in (r.get("a"), r.get("b"))]
    if not rows_in:
        sys.exit(f"{g.pairs} has no rows with a or b == clean for {splits}; columns: "
                 f"{csv.DictReader(pairs_path.open()).fieldnames}")
    cl_cache, written = {}, []
    for r in rows_in:
        split, level, a, b = r["split"], r["level"], r["a"], r["b"]
        if split not in cl_cache:
            cl_cache[split] = np.load(st.GT / split / "baseline_no_forgeas_seed42_pred.npz")["targets"]
        Ya, Yb = stack(split, a, level), stack(split, b, level)
        res = ci.combined_ci(Ya, Yb, cl_cache[split], g.n_boot)
        df, tlo, thi = t_interval(Ya, Yb, res)
        old_lo, old_hi = r.get("ci_normal_lo_pp", ""), r.get("ci_normal_hi_pp", "")
        row = dict(split=split, level=level, a=a, b=b, **res, df_eff=df, ci_t_lo_pp=tlo, ci_t_hi_pp=thi,
                   old_delta_pp=r.get("delta_pp", ""), old_ci_normal_lo_pp=old_lo, old_ci_normal_hi_pp=old_hi)
        written.append(row)
        print(f"  {split:9s} {level:8s} {a:22s} vs {b:22s} delta {res['delta_pp']:+6.2f} "
              f"normal [{res['ci_normal_lo_pp']:+6.2f},{res['ci_normal_hi_pp']:+6.2f}] "
              f"t [{tlo:+6.2f},{thi:+6.2f}]  was {r.get('delta_pp', '?')} [{old_lo},{old_hi}]", flush=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(written[0]))
        w.writeheader()
        w.writerows(written)
    excl = lambda lo, hi: (float(lo) > 0) or (float(hi) < 0)
    n_new = sum(excl(r["ci_normal_lo_pp"], r["ci_normal_hi_pp"]) for r in written)
    n_t = sum(excl(r["ci_t_lo_pp"], r["ci_t_hi_pp"]) for r in written)
    olds = [r for r in written if r["old_ci_normal_lo_pp"] not in ("", None)]
    n_old = sum(excl(r["old_ci_normal_lo_pp"], r["old_ci_normal_hi_pp"]) for r in olds)
    print(f"\n{len(written)} comparisons with CLEAN; intervals excluding zero: "
          f"{n_old} before (of {len(olds)} with an old interval), {n_new} now (normal), {n_t} now (t)")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
