#!/usr/bin/env python3
"""Recompute every reported AUROC with the tie-corrected estimator.

The `auroc` values stored in `ablation_sweep_standard/*/metrics.json` and the
seed-43/44 multiseed runs were produced by the pre-fix `_macro_auroc`, which
integrated the ROC curve over descending-sorted scores with no tie
correction. That inflated AUROC on rows with the autoregressive head, whose
masked softmax emits many exactly-tied probabilities (0.9497 vs 0.9436 for
`gated_ar_forgeas` on NEW-392). The baselines it is compared against
(`baselines/run_graphec_eval.py`, `baselines/fair_comparison.py`) always used
sklearn's tie-corrected `roc_auc_score`, so the paper was comparing across
estimators.

This script reloads each checkpoint, re-evaluates with the fixed estimator,
and writes the authoritative AUROC values to
`reports/auroc_tiecorrected.json`. The stored `metrics.json` files are left
untouched; `collect_all_multiseed.py` and `verify_paper_tables.py` read the
AUROC from this file instead.

Every row is gated on reproducing its logged accuracy and macro F1, so a bad
reload can't quietly land a wrong number.

Usage:
    python scripts/recompute_auroc.py --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from reeval_seed42_auroc import (  # noqa: E402
    EMBEDDINGS_DIR, PROCESSED, TEST_IDS, build_model, make_loader,
)
from enzymeforge_v2.data_loader import build_records_from_pickles  # noqa: E402
from enzymeforge_v2.train import evaluate_on_loader  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

SWEEP_DIR = PROJECT_ROOT / "reports/ablation_sweep_standard"
MULTISEED_DIR = PROJECT_ROOT / "reports/reviewer_experiments/multiseed_standard"

# Every row in supplementary Table S4 (seed 42).
S4_ROWS = [
    "gated_forgeas", "gated_ar_baseline", "ar_forgeas", "gated_ar_forgeas",
    "stage2_forgeas", "gated_baseline", "forgeas_scalar_only",
    "mechcon_forgeas", "forgeas_full_frozen", "mechcon_low_weight",
    "sigmoid_forgeas", "sigmoid_ar_forgeas", "baseline_no_forgeas",
    "ar_baseline", "ar_scalar_forgeas", "sigmoid_baseline", "edl_forgeas",
]
# Main Table 1 rows also need seeds 43 and 44.
TABLE1_ROWS = [
    "baseline_no_forgeas", "gated_forgeas", "gated_ar_baseline",
    "gated_ar_forgeas",
]
TOL = 5e-3


def checkpoint_dir(row: str, seed: int) -> Path:
    if seed == 42:
        return SWEEP_DIR / row
    return MULTISEED_DIR / f"{row}_seed{seed}" / row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT_ROOT / "reports/auroc_tiecorrected.json",
    )
    args = parser.parse_args()

    with open(PROCESSED / "ec_mapping.pkl", "rb") as fh:
        mapping = pickle.load(fh)
    ec_to_idx = mapping["ec_to_idx"]
    idx_to_ec = {v: k for k, v in ec_to_idx.items()}

    ids = [line.strip() for line in TEST_IDS.read_text().splitlines() if line.strip()]
    records = build_records_from_pickles(
        ids,
        clean_records_pkl=PROCESSED / "clean_records.pkl",
        structures_pkl=PROCESSED / "all_structures.pkl",
        cofactors_pkl=PROCESSED / "all_cofactors.pkl",
        embeddings_pt_dir=EMBEDDINGS_DIR,
        ec_label_map=ec_to_idx,
    )
    logger.info("Loaded %d/%d standard test records", len(records), len(ids))

    jobs = [(row, 42) for row in S4_ROWS]
    jobs += [(row, seed) for row in TABLE1_ROWS for seed in (43, 44)]

    results: dict[str, dict] = {}
    skipped: list[str] = []
    for row, seed in jobs:
        ckpt_dir = checkpoint_dir(row, seed)
        if not (ckpt_dir / "checkpoint.pt").exists():
            logger.warning("%s seed %d: no checkpoint at %s", row, seed, ckpt_dir)
            skipped.append(f"{row}/seed{seed}")
            continue

        model, config = build_model(ckpt_dir, idx_to_ec, args.device)
        metrics = evaluate_on_loader(
            model,
            make_loader(records, config, row, args.batch_size),
            device=args.device,
            use_cofactor=config.get("use_cofactor", True),
            use_active_site=config.get("use_active_site", False),
            idx_to_ec=idx_to_ec,
        ).to_dict()

        logged = json.loads((ckpt_dir / "metrics.json").read_text())["eval"]["standard"]
        checks = {}
        for key in ("accuracy", "macro_f1", "acc_L1", "f1_L1"):
            if logged.get(key) is None or metrics.get(key) is None:
                continue
            delta = abs(metrics[key] - logged[key])
            checks[key] = {
                "logged": round(logged[key], 4),
                "recomputed": round(metrics[key], 4),
                "ok": delta <= TOL,
            }
        reproduced = bool(checks) and all(c["ok"] for c in checks.values())

        entry = results.setdefault(row, {"seeds": {}})
        entry["seeds"][str(seed)] = {
            "auroc": metrics.get("auroc"),
            "auroc_pre_fix": logged.get("auroc"),
            "reproduced": reproduced,
            "checks": checks,
        }
        pre = logged.get("auroc")
        logger.info(
            "%-22s seed %d: auroc %.4f (was %s, Δ%s)  reproduced=%s",
            row, seed, metrics["auroc"],
            f"{pre:.4f}" if pre is not None else "absent",
            f"{metrics['auroc'] - pre:+.4f}" if pre is not None else " n/a",
            reproduced,
        )
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    payload = {
        "note": (
            "Tie-corrected macro OvR AUROC (rank-based, matches sklearn "
            "roc_auc_score). Authoritative for main Table 1 and "
            "supplementary Table S4; supersedes the `auroc` field in "
            "metrics.json, which came from the pre-fix estimator."
        ),
        "rows": results,
        "skipped": skipped,
    }
    args.output.write_text(json.dumps(payload, indent=2))
    logger.info("Wrote %s", args.output)

    unverified = [
        f"{row}/seed{seed}"
        for row, e in results.items()
        for seed, d in e["seeds"].items()
        if not d["reproduced"]
    ]
    if skipped:
        print(f"\nSKIPPED (no checkpoint): {skipped}")
    if unverified:
        print(f"\nFAILED REPRODUCTION: {unverified}")
        return 1
    print(f"\nOK — {sum(len(e['seeds']) for e in results.values())} evaluations, "
          f"all reproduced their logged metrics")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
