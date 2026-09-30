#!/usr/bin/env python3
"""Stratified and protein-paired reading of the controlled cofactor ablation.

Why this exists
---------------
`scripts/cofactor_delta.py` reduces the ablation the way Table 3 is read: a
3-seed mean of a scalar metric, against a seed-level noise scale. On MechSplit
that scale is ~2.15 pp per arm, so a delta must exceed roughly 4.3 pp to clear
two pooled SD. A real but modest cofactor effect cannot be resolved that way,
and "inside the noise band" would be the only honest thing to report.

This script adds two readings that cost no additional training, because every
completed row already writes `checkpoint.pt`:

1. STRATIFICATION. The AlphaFill descriptor is all-zero for proteins with no
   placed cofactor. Those proteins cannot be helped by the cofactor branch, so
   including them dilutes the pooled delta by construction. The delta is
   therefore reported separately on the cofactor-bearing and cofactor-absent
   subsets. A positive delta concentrated on the bearing subset, with the
   absent subset flat, is evidence the branch is doing what it claims; a delta
   spread evenly across both is evidence it is not.

2. PROTEIN-LEVEL PAIRING. Both arms are evaluated on the identical test set,
   so correctness can be compared protein by protein rather than only through
   the aggregate. The unit of analysis becomes the protein (n in the
   thousands) instead of the seed (n = 3), and the seed-to-seed checkpoint
   selection noise that dominates the aggregate is averaged over rather than
   inherited. Reported as a Wilcoxon signed-rank test over per-protein
   seed-averaged correctness, plus a per-seed exact McNemar on discordant
   pairs.

These are SUPPORTING readings. The number that matches the paper's published
convention is the 3-seed mean from cofactor_delta.py; nothing here replaces
it, and a protein-level p-value is not a licence to call a seed-level delta
significant. State the metric, the split and the stratum on every number.

Usage
-----
    # login node, no GPU: what fraction of the test split carries a descriptor
    python scripts/cofactor_stratified.py coverage --split mechsplit

    # GPU: re-score the six runs under the sklearn convention, save per-sample
    python scripts/cofactor_stratified.py score \\
        --run-dir reports/cofactor_delta_20260927 --split mechsplit --device cuda:0

    # anywhere: reduce the saved predictions to the stratified tables
    python scripts/cofactor_stratified.py reduce \\
        --run-dir reports/cofactor_delta_20260927 --split mechsplit \\
        --csv reports/cofactor_stratified.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SEEDS = (42, 43, 44)
# split -> (cofactor-ON row, cofactor-OFF row); mirrors scripts/cofactor_delta.py
PAIRS = {
    "mechsplit": ("ar_scalar_forgeas", "ar_scalar_forgeas_nocofactor"),
    "standard": ("gated_ar_forgeas", "gated_ar_forgeas_nocofactor"),
}
IDS = {"mechsplit": "enzymeforge_v2/ablation/ids/mechsplit.txt",
       "standard": "enzymeforge_v2/ablation/ids/standard.txt"}
PROC = ROOT / "data/enzymeforge/processed"
LEVELS = (1, 2, 3)


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------
def level_arrays(idx_to_ec: dict[int, str], num_classes: int) -> list[np.ndarray]:
    """Per-level prefix codes; equality means 'same EC prefix at this depth'.

    Identical construction to scripts/recompute_ground_truth.py, so acc_L* here
    is the same quantity as in reports/ground_truth/.
    """
    out = []
    for lvl in range(4):
        vocab: dict[str, int] = {}
        arr = np.zeros(num_classes, dtype=np.int64)
        for i in range(num_classes):
            parts = idx_to_ec.get(i, "0.0.0.0").split(".")
            while len(parts) < 4:
                parts.append("0")
            arr[i] = vocab.setdefault(".".join(parts[: lvl + 1]), len(vocab))
        out.append(arr)
    return out


def out_dir(run_dir: Path, split: str) -> Path:
    return run_dir / "stratified" / split


def _same_state(a: dict, b: dict) -> bool:
    """True when two state dicts hold identical tensors under identical keys."""
    import torch
    if a.keys() != b.keys():
        return False
    return all(torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k]
               for k in a)


def pred_suffix(weights: str) -> str:
    """`best` keeps the original filenames; `final` files sit alongside them."""
    return "" if weights == "best" else f"_{weights}"


# --------------------------------------------------------------------------
# coverage
# --------------------------------------------------------------------------
def cmd_coverage(args) -> int:
    """Fraction of the test split whose AlphaFill descriptor is not all-zero.

    Reads all_cofactors.pkl directly rather than building full records, so it
    runs on a login node without loading the structure pickle.
    """
    ids = [ln.strip() for ln in open(ROOT / IDS[args.split]) if ln.strip()]
    with open(PROC / "all_cofactors.pkl", "rb") as fh:
        cof = pickle.load(fh)
    present, absent, unknown = [], [], []
    for uid in ids:
        v = cof.get(uid)
        if v is None:
            unknown.append(uid)
            continue
        arr = np.asarray(v, dtype=np.float32)
        (present if np.abs(arr).sum() > 0 else absent).append(uid)
    n_known = len(present) + len(absent)
    print(f"split            {args.split}")
    print(f"test ids         {len(ids)}")
    print(f"no descriptor    {len(unknown)}  (absent from all_cofactors.pkl)")
    print(f"all-zero         {len(absent)}")
    print(f"non-zero         {len(present)}")
    if n_known:
        print(f"coverage         {100 * len(present) / n_known:.1f}% of {n_known} "
              f"proteins carrying a descriptor entry")
        print("A pooled delta is diluted by the all-zero fraction: the cofactor "
              "branch cannot act on a zero vector, so those proteins contribute "
              "noise to the numerator and nothing to the effect.")
    return 0


# --------------------------------------------------------------------------
# score
# --------------------------------------------------------------------------
def cmd_score(args) -> int:
    import torch
    from torch.utils.data import DataLoader

    from enzymeforge_v2.data_loader import (
        EnzymeForgeV2Dataset, build_records_from_pickles, enzymeforge_v2_collate,
    )
    from enzymeforge_v2.ec_tree import build_ec_tree_from_mapping
    from enzymeforge_v2.train import V2TrainingConfig

    split = args.split
    on_row, off_row = PAIRS[split]
    dst = out_dir(args.run_dir, split)
    dst.mkdir(parents=True, exist_ok=True)

    ecm = pickle.load(open(PROC / "ec_mapping.pkl", "rb"))
    ec_label_map = ecm["ec_to_idx"]
    idx_to_ec = {v: k for k, v in ec_label_map.items()}
    num_classes = ecm["num_classes"]
    ec_tree, ec_level_sizes = build_ec_tree_from_mapping(idx_to_ec)

    ck_name = args.checkpoint_name
    sfx = pred_suffix(args.weights)
    todo = [(row, seed) for seed in SEEDS for row in (on_row, off_row)
            if (args.run_dir / f"{split}_seed{seed}" / row / ck_name).is_file()
            and (args.force or not (dst / f"{row}_seed{seed}{sfx}_pred.npz").is_file())]
    have = [(row, seed) for seed in SEEDS for row in (on_row, off_row)
            if (args.run_dir / f"{split}_seed{seed}" / row / ck_name).is_file()]
    print(f"{len(have)}/6 checkpoints present, {len(todo)} to score", flush=True)
    if not todo:
        return 0

    ids = [ln.strip() for ln in open(ROOT / IDS[split]) if ln.strip()]
    records = build_records_from_pickles(
        ids, clean_records_pkl=PROC / "clean_records.pkl",
        structures_pkl=PROC / "all_structures.pkl",
        cofactors_pkl=PROC / "all_cofactors.pkl",
        embeddings_pt_dir=ROOT / "data/generated/esm2_650m_pt",
        ec_label_map=ec_label_map)
    # Evaluation order is the record order (shuffle=False), so this mask lines
    # up with every prediction array written below.
    mask = np.array([float(r.cofactor.abs().sum()) > 0 for r in records], dtype=bool)
    uids = np.array([r.uniprot_id for r in records])
    np.savez_compressed(dst / "eval_index.npz", cofactor_present=mask, uniprot_ids=uids)
    print(f"{len(records)} records, {int(mask.sum())} carry a non-zero descriptor "
          f"({100 * mask.mean():.1f}%)", flush=True)

    levels = level_arrays(idx_to_ec, num_classes)
    for row, seed in todo:
        ckpt = args.run_dir / f"{split}_seed{seed}" / row / ck_name
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfgd = ck["config"]
        fields = V2TrainingConfig.__dataclass_fields__
        skip = {"ec_tree", "ec_level_sizes", "active_site_cache_dir",
                "clean_records_pkl", "structures_pkl", "cofactors_pkl",
                "embeddings_pt_dir", "uniprot_ids_file", "output_dir"}
        cfg = V2TrainingConfig(
            **{k: v for k, v in cfgd.items() if k in fields and k not in skip})
        cfg.num_ec_classes = num_classes
        if cfg.autoregressive_head:
            cfg.ec_tree, cfg.ec_level_sizes = ec_tree, ec_level_sizes
        # The toggle under test must be the one the checkpoint was trained with.
        expect = row == PAIRS[split][0]
        if bool(cfg.use_cofactor) is not expect:
            print(f"  REFUSING {row} seed{seed}: checkpoint has "
                  f"use_cofactor={cfg.use_cofactor}, expected {expect}")
            continue
        model = cfg.new_model()
        # Early stopping picks `best_model_state` off an in-distribution 10%
        # training holdout, and that choice is the largest single source of
        # run-to-run spread on MechSplit. `final` scores the last-epoch weights
        # from the same checkpoint instead, so the delta can be read under both
        # selection rules at no extra training cost. A delta that survives both
        # is not an artefact of which epoch happened to win on validation.
        best, final = ck.get("best_model_state"), ck["model_state_dict"]
        if args.weights == "final" and best is not None and _same_state(best, final):
            # run_sweep calls trainer.restore_best_model() BEFORE its final
            # save (run_sweep.py:614), so model_state_dict in a completed
            # checkpoint.pt already holds the best weights. The two keys are
            # the same tensors and the last-epoch weights were never persisted
            # — the selection sensitivity this flag was meant to test cannot be
            # recovered post hoc. Refuse rather than write a duplicate file.
            print(f"  SKIP {row} seed{seed}: best_model_state and "
                  f"model_state_dict are identical in this checkpoint, so "
                  f"--weights final is a no-op here")
            continue
        model.load_state_dict(best or final if args.weights == "best" else final)
        model.eval().to(args.device)

        cache = cfgd.get("active_site_cache_dir") or ""
        cache = (Path(cache) if cache and Path(cache).exists()
                 else ROOT / "data/generated/forgeas_features")
        ds = EnzymeForgeV2Dataset(
            records, active_site_cache_dir=cache,
            active_site_dim=cfg.active_site_dim, missing_policy="zero",
            expected_input_dim=cfg.input_dim)

        P, Y = [], []
        with torch.no_grad():
            for b in DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers,
                                collate_fn=enzymeforge_v2_collate):
                o = model(
                    embeddings=b["embedding"].to(args.device),
                    structure_feats=b["structure"].to(args.device),
                    adj_matrix=b["adj_matrix"].to(args.device),
                    cofactor_feats=b["cofactor"].to(args.device) if cfg.use_cofactor else None,
                    active_site_feats=b["active_site"].to(args.device) if cfg.use_active_site else None,
                    mask=b["mask"].to(args.device))
                lg = o["logits"] if isinstance(o, dict) else o
                P.append(lg.argmax(-1).cpu())
                Y.append(b["ec_labels"].cpu())
        pred = torch.cat(P).numpy().astype(np.int32)
        y = torch.cat(Y).numpy().astype(np.int32)
        np.savez_compressed(dst / f"{row}_seed{seed}{sfx}_pred.npz", preds=pred, targets=y)

        # Cross-check against what the training run itself logged, so a scoring
        # mismatch is visible instead of silently changing the delta.
        logged = ckpt.parent / "metrics.json"
        repro = None
        # Only the `best` weights are what the training run itself evaluated,
        # so a mismatch under `final` would be expected, not informative.
        if logged.is_file() and args.weights == "best":
            blk = json.load(open(logged))["eval"]
            blk = blk.get(split) or next(iter(blk.values()))
            repro = abs(blk["accuracy"] - float((pred == y).mean())) < 1e-6
        hier = " ".join(f"acc_L{lvl}={float((levels[lvl-1][pred] == levels[lvl-1][y]).mean()):.4f}"
                        for lvl in (1, 2, 3))
        print(f"  {row} seed{seed} [{ck_name}:{args.weights}]: "
              f"acc={float((pred == y).mean()):.4f} "
              f"{hier} reproduces_logged={repro}", flush=True)
    return 0


# --------------------------------------------------------------------------
# reduce
# --------------------------------------------------------------------------
def _sd(vals: list[float]) -> float | None:
    return st.stdev(vals) if len(vals) > 1 else None


def _mcnemar_exact(b: int, c: int) -> float | None:
    """Two-sided exact McNemar p-value on discordant counts (binomial, p=0.5)."""
    n = b + c
    if n == 0:
        return None
    from math import comb
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def cmd_reduce(args) -> int:
    split = args.split
    on_row, off_row = PAIRS[split]
    src = out_dir(args.run_dir, split)
    idx_path = src / "eval_index.npz"
    if not idx_path.is_file():
        print(f"no eval_index.npz under {src} — run `score` first", file=sys.stderr)
        return 2
    mask = np.load(idx_path, allow_pickle=True)["cofactor_present"].astype(bool)

    ecm = pickle.load(open(PROC / "ec_mapping.pkl", "rb"))
    idx_to_ec = {v: k for k, v in ecm["ec_to_idx"].items()}
    levels = level_arrays(idx_to_ec, ecm["num_classes"])

    sfx = pred_suffix(args.weights)

    def load(row: str, seed: int):
        p = src / f"{row}_seed{seed}{sfx}_pred.npz"
        if not p.is_file():
            return None
        d = np.load(p)
        return d["preds"], d["targets"]

    strata = {"all": np.ones_like(mask), "cofactor_bearing": mask,
              "cofactor_absent": ~mask}
    rows_out: list[dict] = []
    # per-protein correctness at L1, averaged over seeds, for the paired test
    per_protein = {on_row: [], off_row: []}
    mcnemar: list[dict] = []
    paired_seeds = 0

    for seed in SEEDS:
        a, b = load(on_row, seed), load(off_row, seed)
        if a is None or b is None:
            continue
        paired_seeds += 1
        (pa, ya), (pb, yb) = a, b
        assert np.array_equal(ya, yb), f"seed {seed}: arms scored different targets"
        assert len(ya) == len(mask), "prediction length does not match eval_index"
        ca = levels[0][pa] == levels[0][ya]
        cb = levels[0][pb] == levels[0][yb]
        per_protein[on_row].append(ca.astype(float))
        per_protein[off_row].append(cb.astype(float))
        for sname, sel in strata.items():
            nb = int((ca[sel] & ~cb[sel]).sum())
            nc = int((~ca[sel] & cb[sel]).sum())
            mcnemar.append({"seed": seed, "stratum": sname, "n": int(sel.sum()),
                            "on_only_correct": nb, "off_only_correct": nc,
                            "p_exact": _mcnemar_exact(nb, nc)})

    # stratified 3-seed aggregate, same conventions as cofactor_delta.py
    for sname, sel in strata.items():
        for lvl in LEVELS:
            on_v, off_v, diffs = [], [], []
            for seed in SEEDS:
                a, b = load(on_row, seed), load(off_row, seed)
                if a is None or b is None:
                    continue
                (pa, ya), (pb, yb) = a, b
                va = float((levels[lvl - 1][pa[sel]] == levels[lvl - 1][ya[sel]]).mean())
                vb = float((levels[lvl - 1][pb[sel]] == levels[lvl - 1][yb[sel]]).mean())
                on_v.append(va)
                off_v.append(vb)
                diffs.append((va - vb) * 100)
            rec = {"split": split, "stratum": sname, "n": int(sel.sum()),
                   "metric": f"acc_L{lvl}", "n_paired_seeds": len(on_v),
                   "on_mean": None, "off_mean": None, "delta_pp": None,
                   "pooled_sd_pp": None, "delta_over_pooled_sd": None,
                   "paired_sd_pp": None, "delta_over_paired_sd": None}
            if len(on_v) == len(SEEDS):
                pooled = ((st.stdev(on_v) ** 2 + st.stdev(off_v) ** 2) / 2) ** 0.5 * 100
                paired = st.stdev(diffs)
                delta = st.mean(diffs)
                rec.update(on_mean=st.mean(on_v), off_mean=st.mean(off_v),
                           delta_pp=delta, pooled_sd_pp=pooled,
                           delta_over_pooled_sd=delta / pooled if pooled > 0 else None,
                           paired_sd_pp=paired,
                           delta_over_paired_sd=delta / paired if paired > 0 else None)
            rows_out.append(rec)

    def f(v, spec):
        return "MISSING" if v is None else format(v, spec)

    hdr = (f"{'stratum':17s} {'n':>6s} {'metric':7s} {'ON':>7s} {'OFF':>7s} "
           f"{'delta_pp':>9s} {'pooledSD':>9s} {'d/pSD':>6s} {'pairSD':>7s} {'d/rSD':>6s}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows_out:
        print(f"{r['stratum']:17s} {r['n']:6d} {r['metric']:7s} "
              f"{f(r['on_mean'], '.4f'):>7s} {f(r['off_mean'], '.4f'):>7s} "
              f"{f(r['delta_pp'], '+.2f'):>9s} {f(r['pooled_sd_pp'], '.2f'):>9s} "
              f"{f(r['delta_over_pooled_sd'], '+.2f'):>6s} "
              f"{f(r['paired_sd_pp'], '.2f'):>7s} "
              f"{f(r['delta_over_paired_sd'], '+.2f'):>6s}")
    print(f"\npaired seeds scored: {paired_seeds}/{len(SEEDS)}")

    if paired_seeds == len(SEEDS):
        print("\nper-seed exact McNemar at L1 (discordant proteins only):")
        print(f"{'seed':>5s} {'stratum':17s} {'n':>6s} {'ON only':>8s} {'OFF only':>9s} {'p':>9s}")
        for m in mcnemar:
            print(f"{m['seed']:5d} {m['stratum']:17s} {m['n']:6d} "
                  f"{m['on_only_correct']:8d} {m['off_only_correct']:9d} "
                  f"{f(m['p_exact'], '.4f'):>9s}")
        # protein as the unit: seed-averaged L1 correctness, paired over proteins
        A = np.mean(per_protein[on_row], axis=0)
        B = np.mean(per_protein[off_row], axis=0)
        print("\nprotein-level paired reading at L1 "
              "(seed-averaged correctness, protein is the unit):")
        for sname, sel in strata.items():
            d = A[sel] - B[sel]
            nz = d[d != 0]
            line = (f"  {sname:17s} n={int(sel.sum()):5d} "
                    f"mean_delta={100 * d.mean():+.2f} pp  discordant={len(nz)}")
            try:
                from scipy.stats import wilcoxon
                if len(nz) > 0:
                    line += f"  wilcoxon_p={wilcoxon(d[d != 0]).pvalue:.4g}"
            except Exception:
                line += "  (scipy unavailable: wilcoxon skipped)"
            print(line)
        print("  A protein-level p-value describes this test set under these "
              "checkpoints; it does not upgrade a seed-level delta that sits "
              "inside the seed noise band.")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)
        print(f"\nwrote {args.csv}")
        if mcnemar:
            mc = args.csv.with_name(args.csv.stem + "_mcnemar.csv")
            with mc.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(mcnemar[0].keys()))
                w.writeheader()
                w.writerows(mcnemar)
            print(f"wrote {mc}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("coverage", help="descriptor coverage on a test split")
    c.add_argument("--split", default="mechsplit", choices=sorted(PAIRS))
    c.set_defaults(fn=cmd_coverage)

    s = sub.add_parser("score", help="re-score the run's checkpoints (needs GPU)")
    s.add_argument("--run-dir", type=Path, required=True)
    s.add_argument("--split", default="mechsplit", choices=sorted(PAIRS))
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--num-workers", type=int, default=2)
    s.add_argument("--checkpoint-name", default="checkpoint.pt",
                   help="'checkpoint.pt' for a completed row; 'checkpoint_resume.pt' "
                        "to score a run that was killed before it reached eval")
    s.add_argument("--weights", default="best", choices=["best", "final"],
                   help="'best' = the early-stopped weights the run evaluated; "
                        "'final' = last-epoch weights from the same checkpoint, "
                        "as a sensitivity check on checkpoint selection")
    s.add_argument("--force", action="store_true", help="re-score runs already saved")
    s.set_defaults(fn=cmd_score)

    r = sub.add_parser("reduce", help="reduce saved predictions to the tables")
    r.add_argument("--run-dir", type=Path, required=True)
    r.add_argument("--split", default="mechsplit", choices=sorted(PAIRS))
    r.add_argument("--weights", default="best", choices=["best", "final"])
    r.add_argument("--csv", type=Path, default=None)
    r.set_defaults(fn=cmd_reduce)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
