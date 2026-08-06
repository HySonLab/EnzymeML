#!/usr/bin/env python3
"""Does ForgeAS embedding similarity carry information about shared catalysis?

Why this script exists
----------------------
The original analysis (``scripts/analysis_convergent_evolution.py``) claimed
five "convergent evolution" pairs at <16% sequence identity with ForgeAS cosine
similarity >0.98. Its ``pairwise_sequence_identity`` was not an alignment -- it
zipped two unaligned sequences position-by-position from index 0, so a single
indel collapses any pair to the ~5% random-coincidence rate. Realigned, all five
pairs are ordinary homologs (``--exemplars`` below reproduces this). That claim
is withdrawn in Supplementary Section S12.

This script replaces it with the controlled version the original lacked:

* pairs are *not* selected by the similarity being tested (the original picked
  pairs by maximum ForgeAS similarity, which guarantees a high answer);
* sequence identity comes from a real Smith--Waterman alignment;
* there is a background set of different-EC pairs passing the *same* identity
  filter, so neither set is advantaged by the cutoff;
* the background is additionally identity-matched, because cosine similarity in
  this embedding rises with sequence identity, and an unmatched background
  confounds "shares catalysis" with "is slightly more similar".

Reported quantity: AUROC for discriminating same-EC pairs from background using
cosine similarity alone. 0.5 means the embedding carries no information about
shared catalysis beyond what the identity filter already fixed.

Protein-level embedding: ForgeAS caches ``[L, 130]`` per residue, where columns
0:2 are the calibrated catalytic score and its uncertainty and columns 2:130 are
the 128-d active-site embedding. The paper's claim is about the embedding, so
the primary definition is the residue-mean of columns 2:130, L2-normalised.
``--pooling catalytic`` re-runs with a catalytic-score-weighted mean as a
robustness check, since a mean over mostly non-catalytic residues could dilute
whatever signal the embedding holds.

Usage:
    python scripts/analysis_convergent_controlled.py              # full screen
    python scripts/analysis_convergent_controlled.py --exemplars  # Table S12
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from Bio.Align import PairwiseAligner, substitution_matrices

ROOT = Path(__file__).resolve().parent.parent
RECORDS = ROOT / "data/enzymeforge/processed/clean_records.pkl"
FEATS = ROOT / "data/generated/forgeas_features"
OUT = ROOT / "reports/convergent_controlled"

# Fixed so the sampled pair sets are reproducible; the screen is a sample of a
# pair space too large to enumerate (~10^6 same-EC pairs), not a full census.
SEED = 42
IDENTITY_MAX = 0.30       # "distantly related" cutoff, applied to BOTH sets
HIGH_SIM = 0.98           # the threshold the withdrawn claim used
TARGET_PAIRS = 25_000     # per set, before the identity filter
EMB_LO, EMB_HI = 2, 130   # the 128-d embedding block within [L, 130]

# The five pairs the original analysis reported as convergent, with the
# identities it published. --exemplars realigns them. Each pair's EC is read
# from the dataset rather than restated here, so the table cannot drift from
# the labels the models were actually trained on.
WITHDRAWN = [
    ("P05105", "P50717", 0.058),
    ("Q9MYW3", "Q9WV82", 0.070),
    ("Q5WF60", "B1YLQ2", 0.081),
    ("Q59685", "Q59119", 0.089),
    ("E3M3V1", "Q9TZQ3", 0.159),
]


def _aligner() -> PairwiseAligner:
    """Local (Smith--Waterman) protein aligner, BLOSUM62, standard gap costs."""
    al = PairwiseAligner()
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score = -11
    al.extend_gap_score = -1
    al.mode = "local"
    return al


_AL: PairwiseAligner | None = None


_SANITISE = str.maketrans({"U": "C", "O": "K", "B": "X", "Z": "X", "J": "X"})
_STANDARD = set("ACDEFGHIKLMNPQRSTVWYX")


def sanitise(seq: str) -> str:
    """Map non-standard residues onto BLOSUM62's alphabet.

    Selenocysteine/pyrrolysine become their closest standard residue and
    ambiguity codes become X; anything else is dropped. Without this the
    aligner raises on the ~0.1% of UniProt sequences containing U or O.
    """
    s = seq.upper().translate(_SANITISE)
    return "".join(c for c in s if c in _STANDARD)


def sw_identity(a: str, b: str) -> dict:
    """Smith--Waterman identity, reported two ways.

    ``identity_aligned`` is identical columns / aligned columns -- the
    MMseqs2 ``fident`` convention. On its own it is a trap for this analysis:
    local alignment happily returns a 12-column fragment at 40% identity
    between unrelated proteins, so filtering on it would let short spurious
    hits dominate the background and would *reject* genuine background pairs
    as "too similar".

    ``identity`` therefore normalises identical columns by the shorter
    sequence's length, which charges a pair for the part of the protein that
    did not align. This is the value the <30% filter uses.
    """
    global _AL
    if _AL is None:
        _AL = _aligner()
    a, b = sanitise(a), sanitise(b)
    short = min(len(a), len(b))
    if short == 0:
        return {"identity": 0.0, "identity_aligned": 0.0, "columns": 0,
                "coverage_short": 0.0}
    aln = _AL.align(a, b)[0]
    ta, tb = aln[0], aln[1]
    cols = len(ta)
    same = sum(1 for x, y in zip(ta, tb) if x == y and x != "-")
    return {"identity": same / short,
            "identity_aligned": (same / cols) if cols else 0.0,
            "columns": cols,
            "coverage_short": cols / short}


def _identity_job(args: tuple[str, str, str, str]) -> tuple[str, str, dict]:
    pa, pb, sa, sb = args
    return pa, pb, sw_identity(sa, sb)


def load_records() -> dict[str, dict]:
    """Accessions with a full 4-level EC, a sequence, and a cached ForgeAS tensor."""
    recs = pickle.load(open(RECORDS, "rb"))
    out = {}
    for r in recs:
        acc, ec, seq = r["entry"], r.get("ec"), r.get("sequence")
        if not acc or not ec or not seq or len(ec.split(".")) != 4:
            continue
        if "-" in ec or "n" in ec.split(".")[-1]:
            continue                      # partial/preliminary EC
        if not (FEATS / f"{acc}.pt").exists():
            continue
        out[acc] = {"ec": ec, "seq": seq}
    return out


def embed(acc: str, pooling: str) -> np.ndarray | None:
    """Protein-level ForgeAS embedding, L2-normalised."""
    try:
        t = torch.load(FEATS / f"{acc}.pt", map_location="cpu")
    except Exception:
        return None
    if t.ndim != 2 or t.shape[1] < EMB_HI:
        return None
    emb = t[:, EMB_LO:EMB_HI].to(torch.float32)
    if pooling == "catalytic":
        w = t[:, 0].to(torch.float32).clamp_min(0)
        if float(w.sum()) <= 0:
            return None
        v = (emb * w[:, None]).sum(0) / w.sum()
    else:
        v = emb.mean(0)
    v = v.numpy()
    n = np.linalg.norm(v)
    return None if n == 0 else v / n


def sample_pairs(recs: dict[str, dict], rng: random.Random
                 ) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Candidate same-EC and different-EC-L1 pairs, before the identity filter."""
    by_ec: dict[str, list[str]] = defaultdict(list)
    for acc, r in recs.items():
        by_ec[r["ec"]].append(acc)
    multi = {ec: sorted(v) for ec, v in by_ec.items() if len(v) >= 2}

    # Same-EC: spread the budget across classes so one huge class cannot
    # dominate, then sample pairs within each class.
    same: set[tuple[str, str]] = set()
    ecs = sorted(multi)
    rng.shuffle(ecs)
    per_ec = max(2, TARGET_PAIRS // max(1, len(ecs)))
    for ec in ecs:
        members = multi[ec]
        want = min(per_ec, len(members) * (len(members) - 1) // 2)
        tries = 0
        got = 0
        while got < want and tries < want * 20:
            tries += 1
            a, b = rng.sample(members, 2)
            key = (a, b) if a < b else (b, a)
            if key not in same:
                same.add(key)
                got += 1
        if len(same) >= TARGET_PAIRS * 2:
            break

    # Background: different EC L1 entirely, so no shared chemistry at any level.
    accs = sorted(recs)
    diff: set[tuple[str, str]] = set()
    tries = 0
    while len(diff) < TARGET_PAIRS * 2 and tries < TARGET_PAIRS * 60:
        tries += 1
        a, b = rng.sample(accs, 2)
        if recs[a]["ec"].split(".")[0] == recs[b]["ec"].split(".")[0]:
            continue
        key = (a, b) if a < b else (b, a)
        diff.add(key)
    return sorted(same), sorted(diff)


def score_identities(pairs: list[tuple[str, str]], recs: dict[str, dict],
                     workers: int, tag: str) -> list[tuple[str, str, dict]]:
    jobs = [(a, b, recs[a]["seq"], recs[b]["seq"]) for a, b in pairs]
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_identity_job, jobs, chunksize=32), 1):
            out.append(res)
            if i % 5000 == 0:
                print(f"  [{tag}] aligned {i}/{len(jobs)}", flush=True)
    return out


def identity_matched(same: list[dict], diff: list[dict], rng: random.Random
                     ) -> list[dict]:
    """Resample the background so its identity histogram matches the same-EC set.

    Without this, "same-EC at <30%" still sits at a higher mean identity than a
    random different-EC pair, and any embedding that tracks identity at all
    would look like it tracks catalysis.
    """
    bins = np.arange(0, IDENTITY_MAX + 1e-9, 0.02)
    want = np.histogram([p["identity"] for p in same], bins=bins)[0]
    pool: dict[int, list[dict]] = defaultdict(list)
    for p in diff:
        pool[int(np.digitize(p["identity"], bins) - 1)].append(p)
    out = []
    for b, n in enumerate(want):
        avail = pool.get(b, [])
        rng.shuffle(avail)
        out.extend(avail[:n])
    return out


def stratified(same: list[dict], diff: list[dict]) -> list[dict]:
    """AUROC inside narrow identity bands, where identity is equal by construction.

    Histogram matching is not enough here: the background simply does not
    contain many pairs above ~10% identity, so the "matched" set still sits at a
    lower mean identity than the same-EC set and any separation could be
    residual homology rather than shared catalysis. Within a band both sides
    have the same identity to within the band width, so an AUROC that survives
    stratification cannot be explained by identity alone.
    """
    from sklearn.metrics import roc_auc_score
    bands = [(0.00, 0.05), (0.05, 0.10), (0.10, 0.15),
             (0.15, 0.20), (0.20, 0.30)]
    out = []
    for lo, hi in bands:
        s = [p["cosine"] for p in same if lo <= p["identity"] < hi]
        d = [p["cosine"] for p in diff if lo <= p["identity"] < hi]
        row = {"band": f"{lo:.2f}-{hi:.2f}", "n_same_ec": len(s),
               "n_background": len(d)}
        if len(s) >= 30 and len(d) >= 30:
            y = np.concatenate([np.ones(len(s)), np.zeros(len(d))])
            row["auroc"] = round(float(roc_auc_score(y, np.array(s + d))), 4)
            row["median_cosine_same_ec"] = round(float(np.median(s)), 4)
            row["median_cosine_background"] = round(float(np.median(d)), 4)
            row["mean_identity_same_ec"] = round(
                float(np.mean([p["identity"] for p in same
                               if lo <= p["identity"] < hi])), 4)
            row["mean_identity_background"] = round(
                float(np.mean([p["identity"] for p in diff
                               if lo <= p["identity"] < hi])), 4)
        else:
            row["auroc"] = None       # too few pairs to estimate
        out.append(row)
    return out


def summarise(name: str, same: list[dict], diff: list[dict]) -> dict:
    from sklearn.metrics import roc_auc_score
    ss = np.array([p["cosine"] for p in same])
    dd = np.array([p["cosine"] for p in diff])
    y = np.concatenate([np.ones_like(ss), np.zeros_like(dd)])
    s = np.concatenate([ss, dd])
    return {
        "comparison": name,
        "n_same_ec": int(ss.size),
        "n_background": int(dd.size),
        "median_cosine_same_ec": round(float(np.median(ss)), 4),
        "median_cosine_background": round(float(np.median(dd)), 4),
        "frac_same_ec_above_0.98": round(float((ss > HIGH_SIM).mean()), 4),
        "frac_background_above_0.98": round(float((dd > HIGH_SIM).mean()), 4),
        "mean_identity_same_ec": round(float(np.mean([p["identity"] for p in same])), 4),
        "mean_identity_background": round(float(np.mean([p["identity"] for p in diff])), 4),
        "auroc": round(float(roc_auc_score(y, s)), 4),
    }


def _write(payload: dict, results: list[dict], strata: list[dict],
           suffix: str) -> None:
    payload["results"] = results
    payload["stratified_by_identity"] = strata
    (OUT / f"summary{suffix}.json").write_text(json.dumps(payload, indent=2))
    for r in results:
        print(f"== {r['comparison']}")
        print(f"   n same-EC {r['n_same_ec']}, background {r['n_background']}")
        print(f"   median cosine {r['median_cosine_same_ec']} vs "
              f"{r['median_cosine_background']}")
        print(f"   >{HIGH_SIM}: {r['frac_same_ec_above_0.98']:.1%} vs "
              f"{r['frac_background_above_0.98']:.1%}")
        print(f"   mean identity {r['mean_identity_same_ec']} vs "
              f"{r['mean_identity_background']}")
        print(f"   AUROC {r['auroc']}")
    print("== within identity bands (identity equal by construction)")
    print(f"   {'band':<12}{'n same':>8}{'n bg':>8}{'AUROC':>8}"
          f"{'med same':>10}{'med bg':>9}")
    for s in strata:
        a = "n/a" if s["auroc"] is None else f"{s['auroc']:.3f}"
        ms = s.get("median_cosine_same_ec", "")
        mb = s.get("median_cosine_background", "")
        print(f"   {s['band']:<12}{s['n_same_ec']:>8}{s['n_background']:>8}"
              f"{a:>8}{ms:>10}{mb:>9}")


def resummarise(pooling: str, rng: random.Random) -> int:
    """Recompute the summaries from the saved pair table."""
    suffix = "" if pooling == "mean" else f"_{pooling}"
    path = OUT / f"pairs{suffix}.csv.gz"
    if not path.exists():
        print(f"ERROR: {path.relative_to(ROOT)} missing; run without "
              f"--from-pairs first")
        return 1
    same, diff = [], []
    with gzip.open(path, "rt") as fh:
        next(fh)
        for ln in fh:
            tag, a, b, ident, ident_aln, cols, cos = ln.rstrip("\n").split(",")
            rec = {"a": a, "b": b, "identity": float(ident),
                   "identity_aligned": float(ident_aln),
                   "aligned_columns": int(cols), "cosine": float(cos)}
            (same if tag == "same_ec" else diff).append(rec)
    print(f"loaded {len(same)} same-EC and {len(diff)} background pairs")
    matched = identity_matched(same, diff, rng)
    payload = json.loads((OUT / f"summary{suffix}.json").read_text())
    _write(payload,
           [summarise("unmatched background", same, diff),
            summarise("identity-matched background", same, matched)],
           stratified(same, diff), suffix)
    print(f"\nwrote {(OUT / f'summary{suffix}.json').relative_to(ROOT)}")
    return 0


def run_exemplars() -> int:
    """Realign the five withdrawn pairs (Supplementary Table S12)."""
    recs = pickle.load(open(RECORDS, "rb"))
    seqs = {r["entry"]: r.get("sequence") for r in recs}
    ecs = {r["entry"]: r.get("ec") for r in recs}
    rows = []
    print(f"{'pair':<18}{'EC':<12}{'published':>10}{'realigned':>11}{'cols':>7}")
    for a, b, published in WITHDRAWN:
        sa, sb = seqs.get(a), seqs.get(b)
        if not sa or not sb:
            print(f"{a}/{b}: sequence missing")
            continue
        ec = ecs.get(a)
        if ec != ecs.get(b):
            print(f"{a}/{b}: EC mismatch ({ec} vs {ecs.get(b)}); not a same-EC pair")
            continue
        m = sw_identity(sa, sb)
        rows.append({"a": a, "b": b, "ec": ec, "published_identity": published,
                     "realigned_identity_aligned": round(m["identity_aligned"], 4),
                     "realigned_identity_over_shorter": round(m["identity"], 4),
                     "aligned_columns": m["columns"],
                     "coverage_shorter": round(m["coverage_short"], 4)})
        print(f"{a}/{b:<11}{ec:<12}{published:>9.1%}"
              f"{m['identity_aligned']:>10.1%}{m['columns']:>7}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "withdrawn_pairs_realigned.json").write_text(json.dumps(
        {"method": "Smith-Waterman local, BLOSUM62, gap open -11 extend -1. "
                   "identity_aligned = identical/aligned columns (MMseqs2 "
                   "fident convention, quoted in Table S12); "
                   "identity_over_shorter = identical columns / shorter "
                   "sequence length",
         "pairs": rows}, indent=2))
    print(f"\nwrote {(OUT / 'withdrawn_pairs_realigned.json').relative_to(ROOT)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exemplars", action="store_true",
                    help="only realign the five withdrawn pairs (Table S12)")
    ap.add_argument("--pooling", default="mean", choices=["mean", "catalytic"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--from-pairs", action="store_true",
                    help="re-summarise the saved pairs instead of realigning "
                         "(the alignment pass is the expensive part)")
    args = ap.parse_args()

    if args.exemplars:
        return run_exemplars()

    rng = random.Random(SEED)
    if args.from_pairs:
        return resummarise(args.pooling, rng)
    recs = load_records()
    print(f"{len(recs)} proteins with a 4-level EC, a sequence and ForgeAS features")

    same_c, diff_c = sample_pairs(recs, rng)
    print(f"sampled {len(same_c)} same-EC and {len(diff_c)} different-EC-L1 "
          f"candidate pairs; aligning")

    same_id = score_identities(same_c, recs, args.workers, "same-EC")
    diff_id = score_identities(diff_c, recs, args.workers, "background")

    # The same filter on both sides. This is the point of the redo.
    same_lo = [(a, b, m) for a, b, m in same_id if m["identity"] < IDENTITY_MAX]
    diff_lo = [(a, b, m) for a, b, m in diff_id if m["identity"] < IDENTITY_MAX]
    print(f"after the <{IDENTITY_MAX:.0%} identity filter: "
          f"{len(same_lo)} same-EC, {len(diff_lo)} background")

    need = {p for a, b, _ in same_lo + diff_lo for p in (a, b)}
    print(f"loading {len(need)} ForgeAS embeddings ({args.pooling} pooling)")
    emb = {}
    for n, acc in enumerate(sorted(need), 1):
        v = embed(acc, args.pooling)
        if v is not None:
            emb[acc] = v
        if n % 5000 == 0:
            print(f"  loaded {n}/{len(need)}", flush=True)

    def build(rows):
        out = []
        for a, b, m in rows:
            if a in emb and b in emb:
                out.append({"a": a, "b": b,
                            "identity": round(m["identity"], 4),
                            "identity_aligned": round(m["identity_aligned"], 4),
                            "aligned_columns": m["columns"],
                            "cosine": round(float(emb[a] @ emb[b]), 6)})
        return out

    same = build(same_lo)
    diff = build(diff_lo)
    matched = identity_matched(same, diff, rng)

    results = [summarise("unmatched background", same, diff),
               summarise("identity-matched background", same, matched)]
    strata = stratified(same, diff)

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": SEED,
        "pooling": args.pooling,
        "identity_max": IDENTITY_MAX,
        "identity_method": ("Smith-Waterman local, BLOSUM62, gap open -11 "
                            "extend -1; identical columns / shorter sequence"),
        "embedding": (f"residue-{args.pooling} of ForgeAS columns "
                      f"{EMB_LO}:{EMB_HI} (the 128-d active-site embedding), "
                      f"L2-normalised; cosine similarity"),
        "n_proteins_eligible": len(recs),
    }
    suffix = "" if args.pooling == "mean" else f"_{args.pooling}"
    with gzip.open(OUT / f"pairs{suffix}.csv.gz", "wt") as fh:
        fh.write("set,a,b,identity,identity_aligned,aligned_columns,cosine\n")
        for tag, rows in (("same_ec", same), ("background", diff)):
            for p in rows:
                fh.write(f"{tag},{p['a']},{p['b']},{p['identity']},"
                         f"{p['identity_aligned']},{p['aligned_columns']},"
                         f"{p['cosine']}\n")
    _write(payload, results, strata, suffix)
    print(f"\nwrote {(OUT / f'summary{suffix}.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
