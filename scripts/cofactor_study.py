#!/usr/bin/env python3
"""Reduce the pre-registered multi-seed cofactor study (scripts/cofstudy/PROTOCOL.md).

Arms (enzymeforge_v2/ablation/rows.py), all MechSplit, all trained at one commit
with seed_everything, same seeds, same 50/8 budget:

  on       ar_scalar_forgeas             row 22  cofactor descriptor as built
  zero     ar_scalar_forgeas_cofzero     row 40  branch kept, descriptor zeroed
  shuffle  ar_scalar_forgeas_cofshuffle  row 41  branch kept, descriptor permuted
  off      ar_scalar_forgeas_nocofactor  row 37  branch removed
  noleak   ar_scalar_forgeas_cofnoleak   row 42  descriptor without transplants
                                                 from held-out-EC PDB entries

Primary endpoint (fixed in advance): MechSplit acc_L1, contrast on - zero,
paired by seed; two-sided paired t interval and test at alpha = 0.05. Every
other contrast, level and stratum is secondary and carries Holm-adjusted
p-values within its family. No run is ever imputed: a seed contributes to a
contrast only when both of its runs have metrics.json, and the number of
pairs is printed on every row.

Layout read:  ROOT/<row>_seed<S>/<row>/metrics.json
              ROOT/<row>_seed<S>/<row>/mechsplit_pred.npz   (protein level)

  python scripts/cofactor_study.py reduce --root reports/cofactor_study/runs \
      --ec-mapping data/enzymeforge/processed/ec_mapping.pkl \
      --out reports/cofactor_study
  python scripts/cofactor_study.py power --paired-sd 2.82 --n 10
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import stats

ARMS = {
    "on": "ar_scalar_forgeas",
    "zero": "ar_scalar_forgeas_cofzero",
    "shuffle": "ar_scalar_forgeas_cofshuffle",
    "off": "ar_scalar_forgeas_nocofactor",
    "noleak": "ar_scalar_forgeas_cofnoleak",
}
PRIMARY = ("on", "zero", "acc_L1")
# Secondary contrasts and what each isolates (a - b).
SECONDARY = [
    ("on", "shuffle", "protein-specific descriptor vs. same marginal distribution"),
    ("on", "off", "replication of the original branch-removal ablation, seeded"),
    ("zero", "off", "capacity: branch kept but blank vs. branch removed"),
    ("shuffle", "zero", "marginal descriptor distribution vs. blank"),
    ("noleak", "zero", "cofactor information with held-out-EC sources removed"),
    ("on", "noleak", "part of the effect carried by held-out-EC transplant sources"),
]
LEVELS = ("acc_L1", "acc_L2", "acc_L3")
SPLIT = "mechsplit"


# ---------------------------------------------------------------------------
# Statistics (pure functions, unit-tested)
# ---------------------------------------------------------------------------

def paired_summary(a: dict[int, float], b: dict[int, float], alpha: float = 0.05) -> dict:
    """Paired-by-seed difference a - b in pp. Only seeds present in both count."""
    seeds = sorted(set(a) & set(b))
    d = np.array([100.0 * (a[s] - b[s]) for s in seeds])
    n = len(d)
    out = {"n_pairs": n, "seeds": " ".join(map(str, seeds))}
    if n == 0:
        return {**out, "delta_pp": math.nan, "paired_sd_pp": math.nan, "ci_lo_pp": math.nan,
                "ci_hi_pp": math.nan, "t": math.nan, "p": math.nan, "n_positive": 0}
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else math.nan
    if n > 1 and sd > 0:
        se = sd / math.sqrt(n)
        tcrit = float(stats.t.ppf(1 - alpha / 2, n - 1))
        t = mean / se
        p = float(2 * stats.t.sf(abs(t), n - 1))
        lo, hi = mean - tcrit * se, mean + tcrit * se
    else:
        t = p = lo = hi = math.nan
    return {**out, "delta_pp": mean, "paired_sd_pp": sd, "ci_lo_pp": lo, "ci_hi_pp": hi,
            "t": t, "p": p, "n_positive": int((d > 0).sum())}


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values; NaN entries stay NaN and are not counted."""
    idx = [i for i, p in enumerate(pvals) if not math.isnan(p)]
    m = len(idx)
    order = sorted(idx, key=lambda i: pvals[i])
    adj = [math.nan] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def cluster_seed_bootstrap(Ya: np.ndarray, Yb: np.ndarray, clusters: np.ndarray,
                           n_boot: int = 10000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Interval for mean(Ya) - mean(Yb) in pp that carries BOTH sources of
    uncertainty: seed pairs are resampled with replacement (rows of Ya and Yb
    share a seed, so the pairing is kept) and target-EC clusters are resampled
    with replacement. Ya, Yb: (n_seeds, n_proteins) 0/1 correctness."""
    assert Ya.shape == Yb.shape and Ya.shape[1] == len(clusters)
    rng = np.random.default_rng(seed)
    _, inv = np.unique(clusters, return_inverse=True)
    k = int(inv.max()) + 1
    D = Ya - Yb                                            # (S, N)
    per_cl = np.stack([np.bincount(inv, weights=row, minlength=k) for row in D])  # (S, k)
    size = np.bincount(inv, minlength=k).astype(float)
    S = D.shape[0]
    boots = np.empty(n_boot)
    for i in range(n_boot):
        s_idx = rng.integers(0, S, S)
        c_idx = rng.integers(0, k, k)
        num = per_cl[np.ix_(s_idx, c_idx)].sum() / S
        boots[i] = num / size[c_idx].sum()
    est = float(D.mean())
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"delta_pp": 100 * est, "boot_lo_pp": 100 * float(lo), "boot_hi_pp": 100 * float(hi),
            "n_clusters": k, "n_seed_pairs": S}


def power_paired(paired_sd: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable paired effect (pp) for a two-sided paired t-test."""
    df = n - 1
    return (stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(power, df)) * paired_sd / math.sqrt(n)


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def run_dir(root: Path, row: str, seed: int) -> Path:
    return root / f"{row}_seed{seed}" / row


def discover_seeds(root: Path) -> list[int]:
    seeds = set()
    for row in ARMS.values():
        for p in root.glob(f"{row}_seed*/{row}/metrics.json"):
            tail = p.parent.parent.name[len(row) + len("_seed"):]
            if tail.isdigit():
                seeds.add(int(tail))
    return sorted(seeds)


def read_metric(root: Path, row: str, seed: int, key: str) -> Optional[float]:
    p = run_dir(root, row, seed) / "metrics.json"
    if not p.is_file():
        return None
    block = json.loads(p.read_text()).get("eval", {}).get(SPLIT, {})
    v = block.get(key)
    return None if v is None else float(v)


def read_config_sha(root: Path, row: str, seed: int) -> Optional[str]:
    p = run_dir(root, row, seed).parent / "run_info.json"
    if p.is_file():
        return json.loads(p.read_text()).get("git_sha")
    return None


def level_map(ec_mapping_pkl: Path) -> np.ndarray:
    m = pickle.loads(Path(ec_mapping_pkl).read_bytes())
    idx_to_ec = {v: k for k, v in m["ec_to_idx"].items()}
    C = int(m["num_classes"])
    out = np.full((C, 4), -1, dtype=np.int64)
    vocab: list[dict] = [{}, {}, {}, {}]
    for c in range(C):
        parts = idx_to_ec.get(c, "").split(".")
        for L in range(4):
            key = ".".join(parts[:L + 1]) if len(parts) > L else None
            if key is not None:
                out[c, L] = vocab[L].setdefault(key, len(vocab[L]))
    return out


def correctness(npz: Path, lmap: np.ndarray, level: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(npz, allow_pickle=False)
    corr = (lmap[d["preds"], level] == lmap[d["targets"], level]).astype(float)
    return d["uniprot_ids"], corr, d["targets"]


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _fmt(r: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) and not math.isnan(v) else v) for k, v in r.items()}


def cmd_reduce(a) -> int:
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = discover_seeds(root)
    if not seeds:
        print(f"no metrics.json under {root}", file=sys.stderr)
        return 2
    # per-run table
    vals = {arm: {lv: {} for lv in LEVELS} for arm in ARMS}
    shas = set()
    with open(out / "per_run.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "row", "seed", *LEVELS, "git_sha"])
        for arm, row in ARMS.items():
            for s in seeds:
                ms = [read_metric(root, row, s, lv) for lv in LEVELS]
                if ms[0] is None:
                    continue
                sha = read_config_sha(root, row, s)
                shas.add(sha)
                for lv, m in zip(LEVELS, ms):
                    if m is not None:
                        vals[arm][lv][s] = m
                w.writerow([arm, row, s, *ms, sha or ""])
    if len(shas - {None}) > 1:
        print(f"WARNING: runs come from more than one commit: {sorted(shas - {None})}")

    # run-level contrasts
    rows = []
    a0, b0, lv0 = PRIMARY
    rows.append({"family": "primary", "contrast": f"{a0}-{b0}", "level": lv0,
                 **paired_summary(vals[a0][lv0], vals[b0][lv0])})
    fam_sec = []
    for x, y, _why in SECONDARY:
        fam_sec.append({"family": "secondary_contrast", "contrast": f"{x}-{y}", "level": "acc_L1",
                        **paired_summary(vals[x]["acc_L1"], vals[y]["acc_L1"])})
    fam_lvl = []
    for lv in ("acc_L2", "acc_L3"):
        fam_lvl.append({"family": "secondary_level", "contrast": f"{a0}-{b0}", "level": lv,
                        **paired_summary(vals[a0][lv], vals[b0][lv])})
    for fam in (fam_sec, fam_lvl):
        for r, p in zip(fam, holm([r["p"] for r in fam])):
            r["p_holm"] = p
    rows[0]["p_holm"] = rows[0]["p"]
    rows += fam_sec + fam_lvl
    with open(out / "contrasts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(_fmt(r))
    for r in rows:
        print("{family:20s} {contrast:13s} {level:6s} n={n_pairs:2d} delta={delta_pp:+.2f} pp "
              "CI[{ci_lo_pp:+.2f},{ci_hi_pp:+.2f}] p={p:.4f} p_holm={p_holm:.4f} "
              "pos={n_positive}/{n_pairs}".format(**r))

    # protein-level: cluster x seed interval and descriptor strata
    if a.ec_mapping is None:
        print("no --ec-mapping: protein-level readings skipped")
        return 0
    lmap = level_map(Path(a.ec_mapping))
    prow = []
    strat = []
    ref_mask = None
    for x, y in [(a0, b0)] + [(p, q) for p, q, _ in SECONDARY]:
        common = sorted(set(vals[x]["acc_L1"]) & set(vals[y]["acc_L1"]))
        npz = [(run_dir(root, ARMS[x], s) / f"{SPLIT}_pred.npz",
                run_dir(root, ARMS[y], s) / f"{SPLIT}_pred.npz") for s in common]
        npz = [(p, q) for p, q in npz if p.is_file() and q.is_file()]
        if len(npz) < 2:
            continue
        for L in range(3):
            Ya, Yb, cl, uids0 = [], [], None, None
            for p, q in npz:
                ua, ca, ta = correctness(p, lmap, L)
                ub, cb, _ = correctness(q, lmap, L)
                if uids0 is None:
                    uids0, cl = ua, ta
                if not (np.array_equal(ua, uids0) and np.array_equal(ub, uids0)):
                    raise SystemExit(f"protein order differs between runs ({p}, {q})")
                Ya.append(ca)
                Yb.append(cb)
            Ya, Yb = np.stack(Ya), np.stack(Yb)
            prow.append({"contrast": f"{x}-{y}", "level": LEVELS[L],
                         **cluster_seed_bootstrap(Ya, Yb, cl, n_boot=a.n_boot)})
            if ref_mask is None:
                # descriptor mask from the 'on' arm's records (zero arm is blank by design)
                on_npz = next((run_dir(root, ARMS["on"], s) / f"{SPLIT}_pred.npz" for s in common
                               if (run_dir(root, ARMS["on"], s) / f"{SPLIT}_pred.npz").is_file()), None)
                if on_npz is not None:
                    ref_mask = np.load(on_npz)["cofactor_present"].astype(bool)
            if ref_mask is not None:
                for name, m in (("cofactor_bearing", ref_mask), ("cofactor_absent", ~ref_mask)):
                    if m.sum() == 0:
                        continue
                    da = 100 * (Ya[:, m].mean(1) - Yb[:, m].mean(1))
                    strat.append({"contrast": f"{x}-{y}", "level": LEVELS[L], "stratum": name,
                                  "n_proteins": int(m.sum()), "n_pairs": len(da),
                                  "delta_pp": float(da.mean()),
                                  "paired_sd_pp": float(da.std(ddof=1)) if len(da) > 1 else math.nan})
    for name, tab in (("protein_level_intervals.csv", prow), ("stratified.csv", strat)):
        if tab:
            with open(out / name, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(tab[0].keys()))
                w.writeheader()
                for r in tab:
                    w.writerow(_fmt(r))
    print(f"wrote {out}/per_run.csv contrasts.csv"
          + (" protein_level_intervals.csv" if prow else "") + (" stratified.csv" if strat else ""))
    return 0


def cmd_power(a) -> int:
    for n in a.n:
        print(f"n={n:2d} paired_sd={a.paired_sd:.2f} pp -> minimum detectable effect "
              f"{power_paired(a.paired_sd, n):.2f} pp (two-sided alpha 0.05, power 0.80)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reduce")
    r.add_argument("--root", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--ec-mapping", default=None)
    r.add_argument("--n-boot", type=int, default=10000)
    p = sub.add_parser("power")
    p.add_argument("--paired-sd", type=float, required=True)
    p.add_argument("--n", type=int, nargs="+", default=[3, 5, 8, 10, 12])
    a = ap.parse_args(argv)
    return cmd_reduce(a) if a.cmd == "reduce" else cmd_power(a)


if __name__ == "__main__":
    sys.exit(main())
