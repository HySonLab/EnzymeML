#!/usr/bin/env python3
"""Test-time cofactor controls on the published MechSplit checkpoints (J-BHI M6).

No retraining. For each published ar_scalar_forgeas checkpoint (seed 42 in
reports/ablation_sweep_mechsplit, seeds 43/44 in reports/reviewer_experiments/
multiseed -- the same paths scripts/recompute_ground_truth.py reads), evaluate
the MechSplit test set with cofactor features
  normal  : as trained (must reproduce reports/ground_truth preds exactly),
  zero    : every cofactor matrix set to zero,
  shuffle : cofactor matrices permuted across test proteins (seeded),
using enzymeforge_v2.data_loader.apply_cofactor_input_mode.

If the model's accuracy is unchanged under zero/shuffle, the cofactor input
carries no protein-specific information the trained model uses -- so AlphaFill
template leakage through that input cannot be inflating its scores.

Outputs (new files only) under reports/jbhi_revision/mustfix/cofactor_testtime/:
  <row>_seed<S>_<mode>.json / _pred.npz, summary.csv, delta_cluster_ci.csv,
  manifest.json. Refuses to overwrite an existing output directory.

Usage (GPU node):
  python scripts/jbhi_cofactor_testtime.py --device cuda:0
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from enzymeforge_v2.data_loader import (  # noqa: E402
    EnzymeForgeV2Dataset, apply_cofactor_input_mode, build_records_from_pickles,
    enzymeforge_v2_collate,
)
from enzymeforge_v2.ec_tree import build_ec_tree_from_mapping  # noqa: E402
from enzymeforge_v2.train import V2TrainingConfig  # noqa: E402
import recompute_ground_truth as rgt  # noqa: E402  (checkpoint_path, metrics, levels)

SPLIT = "mechsplit"


def load_model(path: Path, num_classes, ec_tree, ec_level_sizes, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfgd = ck["config"]
    fields = V2TrainingConfig.__dataclass_fields__
    skip = {"ec_tree", "ec_level_sizes", "active_site_cache_dir", "clean_records_pkl",
            "structures_pkl", "cofactors_pkl", "embeddings_pt_dir", "uniprot_ids_file",
            "output_dir"}
    cfg = V2TrainingConfig(**{k: v for k, v in cfgd.items() if k in fields and k not in skip})
    cfg.num_ec_classes = num_classes
    if cfg.autoregressive_head:
        cfg.ec_tree, cfg.ec_level_sizes = ec_tree, ec_level_sizes
    model = cfg.new_model()
    model.load_state_dict(ck["best_model_state"] or ck["model_state_dict"])
    return model.eval().to(device), cfg, cfgd


def predict(model, cfg, cfgd, records, device, batch_size):
    cache = cfgd.get("active_site_cache_dir") or ""
    cache = (Path(cache) if cache and Path(cache).exists()
             else ROOT / "data/generated/forgeas_features")
    ds = EnzymeForgeV2Dataset(records, active_site_cache_dir=cache,
                              active_site_dim=cfg.active_site_dim, missing_policy="zero",
                              expected_input_dim=cfg.input_dim)
    P, Y = [], []
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4,
                            collate_fn=enzymeforge_v2_collate):
            o = model(embeddings=b["embedding"].to(device),
                      structure_feats=b["structure"].to(device),
                      adj_matrix=b["adj_matrix"].to(device),
                      cofactor_feats=b["cofactor"].to(device) if cfg.use_cofactor else None,
                      active_site_feats=b["active_site"].to(device) if cfg.use_active_site else None,
                      mask=b["mask"].to(device))
            lg = o["logits"] if isinstance(o, dict) else o
            P.append(lg.argmax(-1).cpu())
            Y.append(b["ec_labels"].cpu())
    return torch.cat(P).numpy().astype(np.int32), torch.cat(Y).numpy().astype(np.int32)


def cluster_ci(a, b, clusters, n_boot, rng_seed):
    """Paired cluster bootstrap of mean(a) - mean(b), resampling target-EC clusters."""
    ids, inv = np.unique(clusters, return_inverse=True)
    k = len(ids)
    sa = np.bincount(inv, weights=a, minlength=k)
    sb = np.bincount(inv, weights=b, minlength=k)
    cnt = np.bincount(inv, minlength=k).astype(float)
    rng = np.random.default_rng(rng_seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        j = rng.integers(0, k, k)
        out[i] = (sa[j].sum() - sb[j].sum()) / cnt[j].sum()
    d = (a.sum() - b.sum()) / len(a)
    return d, np.percentile(out, 2.5), np.percentile(out, 97.5), k


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", default="ar_scalar_forgeas")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--shuffle-seeds", default="0,1,2",
                    help="permutation seeds for the shuffle control")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default="reports/jbhi_revision/mustfix/cofactor_testtime")
    args = ap.parse_args()

    out = ROOT / args.out
    if out.exists() and any(out.iterdir()):
        print(f"REFUSING: {out} exists and is not empty"); return 2
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    shuffle_seeds = [int(s) for s in args.shuffle_seeds.split(",")]

    proc = ROOT / "data/enzymeforge/processed"
    ecm = pickle.load(open(proc / "ec_mapping.pkl", "rb"))
    idx_to_ec = {v: k for k, v in ecm["ec_to_idx"].items()}
    num_classes = ecm["num_classes"]
    ec_tree, ec_level_sizes = build_ec_tree_from_mapping(idx_to_ec)
    levels = rgt.build_level_arrays(idx_to_ec, num_classes)

    ids = [ln.strip() for ln in open(ROOT / rgt.IDS[SPLIT]) if ln.strip()]
    records = build_records_from_pickles(
        ids, clean_records_pkl=proc / "clean_records.pkl",
        structures_pkl=proc / "all_structures.pkl", cofactors_pkl=proc / "all_cofactors.pkl",
        embeddings_pt_dir=ROOT / "data/generated/esm2_650m_pt",
        ec_label_map=ecm["ec_to_idx"])
    print(f"records {len(records)} of {len(ids)} test ids", flush=True)
    n_zero_cof = sum(1 for r in records if not r.cofactor.any())
    print(f"records with all-zero cofactor matrix: {n_zero_cof}", flush=True)

    variants = [("normal", None, records), ("zero", None,
                apply_cofactor_input_mode(records, "zero", seed=0))]
    for ss in shuffle_seeds:
        variants.append((f"shuffle{ss}", ss, apply_cofactor_input_mode(records, "shuffle", seed=ss)))

    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                         text=True).stdout.strip()
    manifest = {"git_sha": sha, "command": " ".join(sys.argv), "host": platform.node(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "n_records": len(records), "n_all_zero_cofactor": n_zero_cof, "runs": []}
    rows, correct = [], {}
    for seed in seeds:
        ckp = rgt.checkpoint_path(SPLIT, args.row, seed)
        if not ckp.exists():
            print(f"MISSING checkpoint {ckp}"); manifest["runs"].append(
                {"seed": seed, "status": "MISSING", "checkpoint": str(ckp)}); continue
        model, cfg, cfgd = load_model(ckp, num_classes, ec_tree, ec_level_sizes, args.device)
        if not cfg.use_cofactor:
            print(f"REFUSING: {ckp} has use_cofactor=False"); return 3
        gt = ROOT / "reports/ground_truth" / SPLIT / f"{args.row}_seed{seed}_pred.npz"
        gt_preds = np.load(gt)["preds"] if gt.exists() else None
        for name, ss, recs in variants:
            t0 = time.time()
            pred, y = predict(model, cfg, cfgd, recs, args.device, args.batch_size)
            m = rgt.metrics(None, pred, y, levels)
            m.update(row=args.row, seed=seed, mode=name, shuffle_seed=ss,
                     checkpoint=str(ckp.relative_to(ROOT)), wall_s=round(time.time() - t0, 1))
            if name == "normal":
                m["matches_ground_truth_preds"] = (
                    None if gt_preds is None else float((gt_preds == pred).mean()))
            (out / f"{args.row}_seed{seed}_{name}.json").write_text(json.dumps(m, indent=2))
            np.savez_compressed(out / f"{args.row}_seed{seed}_{name}_pred.npz",
                                preds=pred, targets=y)
            for lvl in range(4):
                correct.setdefault((name, lvl), []).append(
                    (levels[lvl][pred] == levels[lvl][y]).astype(float))
            correct.setdefault("targets", y)
            rows.append(m)
            manifest["runs"].append({k: m.get(k) for k in (
                "seed", "mode", "shuffle_seed", "checkpoint", "wall_s",
                "matches_ground_truth_preds")} | {"status": "OK"})
            print(f"  seed{seed} {name}: accL1={m['acc_L1']:.4f} accL2={m['acc_L2']:.4f} "
                  f"accL3={m['acc_L3']:.4f} accL4={m['acc_L4']:.4f} "
                  f"gt_match={m.get('matches_ground_truth_preds')}", flush=True)
        del model
        torch.cuda.empty_cache()

    keys = ["row", "seed", "mode", "shuffle_seed", "acc_L1", "acc_L2", "acc_L3", "acc_L4",
            "matches_ground_truth_preds", "wall_s"]
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader()
        w.writerows(rows)

    if "targets" in correct:
        cl = correct["targets"]  # cluster = target L4 class, as scripts/cluster_bootstrap.py
        with open(out / "delta_cluster_ci.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["level", "control", "n_seeds", "delta_pp_control_minus_normal",
                        "ci_lo_pp", "ci_hi_pp", "n_clusters", "ci_excludes_0"])
            for lvl in range(3):
                base = np.mean(correct[("normal", lvl)], axis=0)
                for name, _, _ in variants[1:]:
                    c = np.mean(correct[(name, lvl)], axis=0)
                    d, lo, hi, k = cluster_ci(c, base, cl, args.n_boot, 0)
                    w.writerow([f"acc_L{lvl+1}", name, len(correct[(name, lvl)]),
                                round(100 * d, 2), round(100 * lo, 2), round(100 * hi, 2), k,
                                bool(lo > 0 or hi < 0)])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
