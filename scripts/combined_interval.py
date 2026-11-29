#!/usr/bin/env python3
"""Paired accuracy margins with cluster AND training-run uncertainty (J-BHI review M3).

scripts/cluster_bootstrap.py averages the seeds inside each resample, so its
intervals describe test-set sampling only. The paper states that they exclude
run-to-run variance. This script adds that second source for every comparison
in a pairs file, and reports three intervals side by side:

  ci_cluster_*   cluster bootstrap with seeds averaged (reproduces the old one)
  ci_boot2_*     two-stage bootstrap: each replicate resamples target-EC
                 clusters AND draws seeds with replacement within each arm
  ci_normal_*    delta +/- 1.96 * sqrt(se_cluster^2 + se_seed^2), where
                 se_cluster is the SD of the cluster bootstrap and
                 se_seed = sqrt(s_a^2/n_a + s_b^2/n_b) from the per-seed
                 accuracies (sample variance, ddof=1)

With only three seeds the seed bootstrap understates seed variance by about
(n-1)/n, so the normal-approximation interval is the one to quote; the
two-stage bootstrap is shown as a check. The sample variance from three runs
is itself very uncertain (2 degrees of freedom), so neither interval is exact.

CLEAN was trained once per split: its run-to-run variance is unknown and
enters as zero. A comparison against CLEAN therefore still understates the
uncertainty, and ``seed_variance`` records which arms contributed.

Needs reports/ground_truth/<split>/*_pred.npz and ec_mapping.pkl (Cheaha).

Usage (Cheaha, repo root):
  python scripts/combined_interval.py --pairs reports/jbhi_revision/cluster_bootstrap_results.csv \
      --pairs reports/jbhi_revision/seq_only_cluster_ci_4seeds.csv:split=mechsplit,a=seq_only_ar \
      --extra-seeds seq_only_ar=42,43,44,45 --out reports/jbhi_revision/combined_interval_results.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


def _cluster_tables(Y: np.ndarray, inv: np.ndarray, k: int) -> np.ndarray:
    """Per-seed correct counts per cluster, shape (n_seeds, k)."""
    return np.stack([np.bincount(inv, weights=y.astype(float), minlength=k) for y in Y])


def combined_ci(Ya: np.ndarray, Yb: np.ndarray, clusters: np.ndarray, n_boot: int = 10000,
                seed: int = 0) -> dict:
    """Ya, Yb: (n_seeds, n_proteins) correctness (0/1) in a shared protein order."""
    Ya, Yb = np.atleast_2d(Ya), np.atleast_2d(Yb)
    assert Ya.shape[1] == Yb.shape[1] == len(clusters), "arms must share the protein order"
    ids, inv = np.unique(clusters, return_inverse=True)
    k = len(ids)
    cnt = np.bincount(inv, minlength=k).astype(float)
    Sa, Sb = _cluster_tables(Ya, inv, k), _cluster_tables(Yb, inv, k)
    na, nb = Sa.shape[0], Sb.shape[0]
    rng = np.random.default_rng(seed)
    d_cl, d_2 = np.empty(n_boot), np.empty(n_boot)
    ma, mb = Sa.mean(0), Sb.mean(0)
    for i in range(n_boot):
        j = rng.integers(0, k, k)
        den = cnt[j].sum()
        d_cl[i] = (ma[j].sum() - mb[j].sum()) / den
        ia = rng.integers(0, na, na)
        ib = rng.integers(0, nb, nb)
        d_2[i] = (Sa[ia].mean(0)[j].sum() - Sb[ib].mean(0)[j].sum()) / den
    delta = Ya.mean() - Yb.mean()
    acc_a, acc_b = Ya.mean(1), Yb.mean(1)
    var_a = float(np.var(acc_a, ddof=1)) if na > 1 else 0.0
    var_b = float(np.var(acc_b, ddof=1)) if nb > 1 else 0.0
    se_seed = float(np.sqrt(var_a / na + var_b / nb))
    se_cl = float(np.std(d_cl, ddof=1))
    se_tot = float(np.sqrt(se_cl ** 2 + se_seed ** 2))
    q = lambda d: np.percentile(d, [2.5, 97.5])
    lo_c, hi_c = q(d_cl)
    lo_2, hi_2 = q(d_2)
    who = [n for n, c in (("a", na), ("b", nb)) if c > 1]
    return dict(
        n_clusters=k, n_seeds_a=na, n_seeds_b=nb, delta_pp=100 * delta,
        ci_cluster_lo_pp=100 * lo_c, ci_cluster_hi_pp=100 * hi_c,
        ci_boot2_lo_pp=100 * lo_2, ci_boot2_hi_pp=100 * hi_2,
        se_cluster_pp=100 * se_cl, se_seed_pp=100 * se_seed,
        ci_normal_lo_pp=100 * (delta - 1.96 * se_tot), ci_normal_hi_pp=100 * (delta + 1.96 * se_tot),
        seed_variance="both arms" if len(who) == 2 else (f"arm {who[0]} only" if who else "none"),
    )


def read_pairs(spec: str) -> list[tuple[str, str, str, str]]:
    """Read (split, level, a, b) from ``FILE`` or ``FILE:split=mechsplit,a=seq_only_ar``.

    The optional suffix supplies a column the file does not have (the 4-seed
    sequence-only table was saved with only level and b). A column that is
    neither in the file nor in the suffix is a hard error that names it.
    """
    path, _, extra = spec.partition(":")
    defaults = dict(kv.split("=", 1) for kv in extra.split(",") if kv)
    out = []
    with open(path) as fh:
        rd = csv.DictReader(fh)
        cols = rd.fieldnames or []
        missing = [c for c in ("split", "level", "a", "b") if c not in cols and c not in defaults]
        if missing:
            raise SystemExit(f"{path}: no column {missing}; columns are {cols}. "
                             f"Supply a missing one as FILE:split=...,a=...")
        for r in rd:
            g = lambda c: r[c] if c in r and r[c] != "" else defaults[c]
            out.append((g("split"), g("level"), g("a"), g("b")))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", action="append", required=True, help="CSV with split,level,a,b; FILE:split=..,a=.. fills missing columns")
    ap.add_argument("--extra-seeds", action="append", default=[], help="row=42,43,44,45")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", required=True)
    g = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import significance_tests as st  # needs ec_mapping.pkl: Cheaha only

    seeds = {}
    for e in g.extra_seeds:
        r, s = e.split("=")
        seeds[r] = tuple(int(x) for x in s.split(","))

    def stack(split, row, level):
        want = (0,) if row in ("clean", "graphec") else seeds.get(row, tuple(st.SEEDS))
        vs = [st.correct_vector(split, row, s, level) for s in want]
        if any(v is None for v in vs):
            sys.exit(f"missing prediction file for {split}/{row} among seeds {want}")
        return np.stack([np.asarray(v, dtype=float) for v in vs])

    pairs, seen = [], set()
    for spec in g.pairs:
        for key in read_pairs(spec):
            if key not in seen:
                seen.add(key)
                pairs.append(key)
    print(f"{len(pairs)} comparisons", flush=True)
    out = Path(g.out)
    if out.exists():
        sys.exit(f"{out} exists; refusing to append to it")
    cl_cache = {}
    with out.open("w", newline="") as fh:
        w = None
        for split, level, a, b in pairs:
            if split not in cl_cache:
                cl_cache[split] = np.load(st.GT / split / "baseline_no_forgeas_seed42_pred.npz")["targets"]
            res = combined_ci(stack(split, a, level), stack(split, b, level), cl_cache[split], g.n_boot)
            row = dict(split=split, level=level, a=a, b=b, **res)
            if w is None:
                w = csv.DictWriter(fh, fieldnames=list(row))
                w.writeheader()
            w.writerow(row)
            fh.flush()
            print(split, level, a, "vs", b, "delta %+.2f cluster [%+.2f,%+.2f] normal [%+.2f,%+.2f]" % (
                row["delta_pp"], row["ci_cluster_lo_pp"], row["ci_cluster_hi_pp"],
                row["ci_normal_lo_pp"], row["ci_normal_hi_pp"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
