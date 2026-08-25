#!/usr/bin/env python3
"""Recompute every reported metric from the saved checkpoints, under one
consistent, standard (scikit-learn) convention.

Why this exists
---------------
EnzymeForge, CLEAN and GraphEC were each scored by different code, and no test
tied any of them to a reference implementation. `enzymeforge_v2/train.py` still
computes two metrics differently from every baseline it is compared against:

  * macro F1 averages only over classes present in y_true, whereas
    scripts/eval_clean_baseline.py uses sklearn's default (y_true union y_pred);
  * AUROC uses a tie-unaware trapezoid, which is order-dependent on the
    autoregressive rows because their masked softmax is ~98% exact zeros.

This script bypasses both: it reloads each checkpoint, re-runs inference on the
real test set, and computes everything with sklearn. It also emits the lenient
macro-F1 alongside the standard one so the gap is visible rather than implicit.

Every run is cross-checked against the accuracy logged by the original training
run; `reproduces` in each output file records whether it matched bit-for-bit.

Usage
-----
    python scripts/recompute_ground_truth.py --split standard
    python scripts/recompute_ground_truth.py --split mechsplit
    python scripts/recompute_ground_truth.py --split both

Output, per run, under reports/ground_truth/<split>/ (existing runs are skipped):
    <row>_seed<n>.json      aggregate metrics, both conventions
    <row>_seed<n>_pred.npz  per-sample preds + targets, for paired tests
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from enzymeforge_v2.data_loader import (  # noqa: E402
    EnzymeForgeV2Dataset, build_records_from_pickles, enzymeforge_v2_collate,
)
from enzymeforge_v2.ec_tree import build_ec_tree_from_mapping  # noqa: E402
from enzymeforge_v2.train import V2TrainingConfig  # noqa: E402

SEEDS = [42, 43, 44]
# gated_baseline is not in a main-text table, but Table 3's "+G vs base" delta
# and the Discussion's standard-split gated-fusion claim both rest on it, so it
# needs ground truth too.
ROWS = {
    "standard": ["baseline_no_forgeas", "gated_baseline", "gated_forgeas",
                 "gated_ar_baseline", "gated_ar_forgeas"],
    # gated_ar_* are not in main-text Table 2 either, but the MechSplit claim is
    # stated at the architecture level ("configurations carrying the AR head"),
    # so every AR-bearing row needs ground truth for that claim to be checkable.
    "mechsplit": ["baseline_no_forgeas", "gated_baseline", "ar_baseline",
                  "ar_scalar_forgeas", "gated_forgeas",
                  "gated_ar_baseline", "gated_ar_forgeas"],
}
# seed 42 lives in the original sweep; 43/44 in the reviewer multi-seed dirs
SWEEP_DIR = {"standard": "reports/ablation_sweep_standard",
             "mechsplit": "reports/ablation_sweep_mechsplit"}
MULTI_DIR = {"standard": "reports/reviewer_experiments/multiseed_standard",
             "mechsplit": "reports/reviewer_experiments/multiseed"}
IDS = {"standard": "enzymeforge_v2/ablation/ids/standard.txt",
       "mechsplit": "enzymeforge_v2/ablation/ids/mechsplit.txt"}


def checkpoint_path(split: str, row: str, seed: int) -> Path:
    if seed == 42:
        return ROOT / SWEEP_DIR[split] / row / "checkpoint.pt"
    return ROOT / MULTI_DIR[split] / f"{row}_seed{seed}" / row / "checkpoint.pt"


def build_level_arrays(idx_to_ec: dict[int, str], num_classes: int) -> list[np.ndarray]:
    """Per-level prefix codes: equality means 'same EC prefix at this depth'."""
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


def metrics(probs: np.ndarray | None, pred: np.ndarray, y: np.ndarray,
            levels: list[np.ndarray]) -> dict:
    """sklearn metrics, plus the lenient macro-F1 for comparison."""
    m: dict[str, float | int | bool] = {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "macro_f1_sklearn": float(f1_score(y, pred, average="macro", zero_division=0)),
        "macro_f1_lenient": float(
            f1_score(y, pred, average="macro", labels=np.unique(y), zero_division=0)),
    }
    if probs is not None:
        present = [c for c in np.unique(y) if 0 < (y == c).sum() < len(y)]
        m["auroc_sklearn"] = float(np.mean(
            [roc_auc_score((y == c).astype(int), probs[:, c]) for c in present]))
        m["frac_prob_exactly_zero"] = float((probs == 0).mean())
    for lvl in range(4):
        pl, yl = levels[lvl][pred], levels[lvl][y]
        m[f"acc_L{lvl + 1}"] = float((pl == yl).mean())
        if lvl < 3:
            m[f"f1_L{lvl + 1}_sklearn"] = float(
                f1_score(yl, pl, average="macro", zero_division=0))
            m[f"f1_L{lvl + 1}_lenient"] = float(
                f1_score(yl, pl, average="macro", labels=np.unique(yl), zero_division=0))
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="both", choices=["standard", "mechsplit", "both"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-probs", action="store_true",
                    help="skip AUROC (saves memory on the 6,309-protein split)")
    args = ap.parse_args()

    proc = ROOT / "data/enzymeforge/processed"
    ecm = pickle.load(open(proc / "ec_mapping.pkl", "rb"))
    ec_label_map = ecm["ec_to_idx"]
    idx_to_ec = {v: k for k, v in ec_label_map.items()}
    num_classes = ecm["num_classes"]
    ec_tree, ec_level_sizes = build_ec_tree_from_mapping(idx_to_ec)
    levels = build_level_arrays(idx_to_ec, num_classes)

    splits = ["standard", "mechsplit"] if args.split == "both" else [args.split]
    for split in splits:
        outdir = ROOT / "reports/ground_truth" / split
        outdir.mkdir(parents=True, exist_ok=True)
        todo = [(r, s) for r in ROWS[split] for s in SEEDS
                if not ((outdir / f"{r}_seed{s}.json").exists()
                        and (outdir / f"{r}_seed{s}_pred.npz").exists())
                and checkpoint_path(split, r, s).exists()]
        if not todo:
            print(f"[{split}] nothing to do")
            continue

        ids = [ln.strip() for ln in open(ROOT / IDS[split]) if ln.strip()]
        records = build_records_from_pickles(
            ids, clean_records_pkl=proc / "clean_records.pkl",
            structures_pkl=proc / "all_structures.pkl",
            cofactors_pkl=proc / "all_cofactors.pkl",
            embeddings_pt_dir=ROOT / "data/generated/esm2_650m_pt",
            ec_label_map=ec_label_map)
        print(f"[{split}] {len(records)} records, {len(todo)} runs to compute", flush=True)

        for row, seed in todo:
            ck = torch.load(checkpoint_path(split, row, seed),
                            map_location="cpu", weights_only=False)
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
            model = cfg.new_model()
            model.load_state_dict(ck["best_model_state"] or ck["model_state_dict"])
            model.eval().to(args.device)

            cache = cfgd.get("active_site_cache_dir") or ""
            cache = (Path(cache) if cache and Path(cache).exists()
                     else ROOT / "data/generated/forgeas_features")
            ds = EnzymeForgeV2Dataset(
                records, active_site_cache_dir=cache,
                active_site_dim=cfg.active_site_dim, missing_policy="zero",
                expected_input_dim=cfg.input_dim)

            keep_probs = not args.no_probs
            P, PR, Y = [], [], []
            with torch.no_grad():
                for b in DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                    num_workers=4, collate_fn=enzymeforge_v2_collate):
                    o = model(
                        embeddings=b["embedding"].to(args.device),
                        structure_feats=b["structure"].to(args.device),
                        adj_matrix=b["adj_matrix"].to(args.device),
                        cofactor_feats=b["cofactor"].to(args.device) if cfg.use_cofactor else None,
                        active_site_feats=b["active_site"].to(args.device) if cfg.use_active_site else None,
                        mask=b["mask"].to(args.device))
                    lg = o["logits"] if isinstance(o, dict) else o
                    if keep_probs:
                        PR.append(torch.softmax(lg, -1).float().cpu())
                    P.append(lg.argmax(-1).cpu())
                    Y.append(b["ec_labels"].cpu())
            pred = torch.cat(P).numpy()
            y = torch.cat(Y).numpy()
            probs = torch.cat(PR).numpy().astype(np.float64) if keep_probs else None

            m = metrics(probs, pred, y, levels)
            m.update(row=row, seed=seed, split=split,
                     ar_head=bool(cfg.autoregressive_head))
            logged_path = checkpoint_path(split, row, seed).parent / "metrics.json"
            if logged_path.exists():
                logged = json.load(open(logged_path))["eval"][split]
                m["logged_accuracy"] = logged["accuracy"]
                m["reproduces"] = abs(logged["accuracy"] - m["accuracy"]) < 1e-6
            (outdir / f"{row}_seed{seed}.json").write_text(json.dumps(m, indent=2))
            # Per-sample predictions, for paired significance tests (McNemar).
            # Aggregate metrics cannot support those: they need to know which
            # individual proteins each model got right.
            np.savez_compressed(outdir / f"{row}_seed{seed}_pred.npz",
                                preds=pred.astype(np.int32),
                                targets=y.astype(np.int32))
            print(f"  {row} seed{seed}: acc={m['accuracy']:.4f} "
                  f"mF1={m['macro_f1_sklearn']:.4f} accL1={m['acc_L1']:.4f} "
                  f"repro={m.get('reproduces')}", flush=True)
    print("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
