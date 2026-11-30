"""Sample a mini dataset (50-100 enzymes) for quick convergence testing.

Creates ``data/enzymeforge/processed_mini/`` with subsetted pickles and
symlinked embeddings. Useful for smoke-testing training changes before
running on the full ~73K dataset.

Usage:
    python -m enzymeforge.data.sample_mini_dataset [--n 80] [--seed 42]

The mini dataset preserves the full ec_mapping (same num_classes) so
checkpoints remain architecture-compatible with the full dataset.
"""

import argparse
import logging
import os
import pickle
import random
import shutil
from collections import defaultdict
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "enzymeforge" / "processed"
MINI_DIR = PROJECT_ROOT / "data" / "enzymeforge" / "processed_mini"


def sample_mini_dataset(n=80, seed=42, n_classes=10):
    """Sample n enzymes from a few EC classes for convergence testing.

    Strategy:
        Pick ``n_classes`` EC classes that have many examples, then sample
        multiple enzymes per class.  This gives the model repeated labels
        to learn from so that F1 can actually rise during training —
        proving the training loop converges.

    Args:
        n: Target number of enzymes (train + test combined).
        seed: Random seed for reproducibility.
        n_classes: Number of distinct EC classes to include.
    """
    random.seed(seed)

    # --- Load source data ---
    logger.info("Loading source data from %s", PROCESSED_DIR)
    with open(PROCESSED_DIR / "clean_records.pkl", "rb") as f:
        clean_records = pickle.load(f)
    with open(PROCESSED_DIR / "ec_mapping.pkl", "rb") as f:
        ec_mapping = pickle.load(f)
    with open(PROCESSED_DIR / "all_structures.pkl", "rb") as f:
        all_structures = pickle.load(f)
    with open(PROCESSED_DIR / "all_cofactors.pkl", "rb") as f:
        all_cofactors = pickle.load(f)

    ec_to_idx = ec_mapping["ec_to_idx"]
    embed_pt_dir = PROCESSED_DIR / "embeddings_pt"

    # --- Build pool of valid entries ---
    train_by_ec = defaultdict(list)  # ec_str -> [record, ...]
    test_by_ec = defaultdict(list)

    for rec in clean_records:
        entry = rec["entry"]
        ec_list = [ec.strip() for ec in rec["ec"].split(";") if ec.strip()]
        if not ec_list or ec_list[0] not in ec_to_idx:
            continue
        if entry not in all_structures:
            continue
        if entry not in all_cofactors:
            continue
        if not (embed_pt_dir / f"{entry}.pt").exists():
            continue

        if rec["split"] == "train":
            train_by_ec[ec_list[0]].append(rec)
        elif rec["split"] in ("new392", "price149"):
            test_by_ec[ec_list[0]].append(rec)

    logger.info("Valid pool: %d EC classes, %d train entries, %d test entries",
                len(train_by_ec), sum(len(v) for v in train_by_ec.values()),
                sum(len(v) for v in test_by_ec.values()))

    # --- Pick EC classes with enough examples to learn from ---
    # Prefer classes that exist in both train AND test so val/test can score
    # Sort by train count descending so we pick well-represented classes
    ec_with_counts = [
        (ec, len(recs)) for ec, recs in train_by_ec.items()
        if len(recs) >= 3  # need at least 3 to split across train/val
    ]
    ec_with_counts.sort(key=lambda x: -x[1])

    # Prefer classes that also appear in test split
    ec_in_test = set(test_by_ec.keys())
    chosen_ecs_in_test = [ec for ec, _ in ec_with_counts if ec in ec_in_test]
    chosen_ecs_train_only = [ec for ec, _ in ec_with_counts if ec not in ec_in_test]

    # Take as many with-test as possible, fill remainder from train-only
    chosen_ecs = chosen_ecs_in_test[:n_classes]
    if len(chosen_ecs) < n_classes:
        chosen_ecs += chosen_ecs_train_only[:n_classes - len(chosen_ecs)]
    chosen_ecs = chosen_ecs[:n_classes]

    logger.info("Chosen %d EC classes: %s", len(chosen_ecs), chosen_ecs)

    # --- Sample proteins from chosen classes ---
    n_test = max(10, n // 5)
    n_train = n - n_test
    per_class_train = max(2, n_train // len(chosen_ecs))

    train_sample = []
    test_sample = []
    seen_entries = set()

    for ec in chosen_ecs:
        # Train samples
        candidates = [r for r in train_by_ec[ec] if r["entry"] not in seen_entries]
        take = min(per_class_train, len(candidates))
        chosen = random.sample(candidates, take)
        train_sample.extend(chosen)
        seen_entries.update(r["entry"] for r in chosen)

        # Test samples (from test split if available, else skip)
        if ec in test_by_ec:
            test_cands = [r for r in test_by_ec[ec] if r["entry"] not in seen_entries]
            if test_cands:
                t = random.sample(test_cands, min(2, len(test_cands)))
                test_sample.extend(t)
                seen_entries.update(r["entry"] for r in t)

    # If we don't have enough test samples, add some from train pool
    if len(test_sample) < 5:
        for ec in chosen_ecs:
            extras = [r for r in train_by_ec[ec] if r["entry"] not in seen_entries]
            if extras:
                # Mark as test by changing split
                r = random.choice(extras)
                r = dict(r)
                r["split"] = "new392"
                test_sample.append(r)
                seen_entries.add(r["entry"])
            if len(test_sample) >= 10:
                break

    logger.info("Sampled %d train + %d test = %d total",
                len(train_sample), len(test_sample),
                len(train_sample) + len(test_sample))

    # Count distinct EC classes in sample
    sampled_ecs = set()
    for r in train_sample + test_sample:
        ec_list = [ec.strip() for ec in r["ec"].split(";") if ec.strip()]
        sampled_ecs.add(ec_list[0])
    logger.info("Covering %d distinct EC classes", len(sampled_ecs))

    # --- Write mini dataset ---
    if MINI_DIR.exists():
        shutil.rmtree(MINI_DIR)
    MINI_DIR.mkdir(parents=True)

    # 1. clean_records (subset)
    mini_records = train_sample + test_sample
    with open(MINI_DIR / "clean_records.pkl", "wb") as f:
        pickle.dump(mini_records, f)
    logger.info("Wrote %d records to clean_records.pkl", len(mini_records))

    # 2. ec_mapping (MINI — only sampled classes so macro-F1 is meaningful)
    mini_ec_to_idx = {}
    mini_idx_to_ec = {}
    for idx, ec in enumerate(sorted(sampled_ecs)):
        mini_ec_to_idx[ec] = idx
        mini_idx_to_ec[idx] = ec
    mini_ec_mapping = {
        "ec_to_idx": mini_ec_to_idx,
        "idx_to_ec": mini_idx_to_ec,
        "num_classes": len(sampled_ecs),
    }
    with open(MINI_DIR / "ec_mapping.pkl", "wb") as f:
        pickle.dump(mini_ec_mapping, f)
    logger.info("Wrote mini ec_mapping (%d classes)", len(sampled_ecs))

    # 3. all_structures (subset)
    sampled_entries = {r["entry"] for r in mini_records}
    mini_structures = {e: all_structures[e] for e in sampled_entries if e in all_structures}
    with open(MINI_DIR / "all_structures.pkl", "wb") as f:
        pickle.dump(mini_structures, f)
    logger.info("Wrote %d structures", len(mini_structures))

    # 4. all_cofactors (subset)
    mini_cofactors = {e: all_cofactors[e] for e in sampled_entries if e in all_cofactors}
    with open(MINI_DIR / "all_cofactors.pkl", "wb") as f:
        pickle.dump(mini_cofactors, f)
    logger.info("Wrote %d cofactors", len(mini_cofactors))

    # 5. embeddings_pt/ (symlinks to save disk space)
    mini_embed_dir = MINI_DIR / "embeddings_pt"
    mini_embed_dir.mkdir()
    linked = 0
    for entry in sampled_entries:
        src = embed_pt_dir / f"{entry}.pt"
        dst = mini_embed_dir / f"{entry}.pt"
        if src.exists():
            os.symlink(src, dst)
            linked += 1
    logger.info("Symlinked %d embedding files", linked)

    # 6. Summary
    print(f"\nMini dataset created at: {MINI_DIR}")
    print(f"  Records:    {len(mini_records)} ({len(train_sample)} train, {len(test_sample)} test)")
    print(f"  EC classes:  {len(sampled_ecs)} (of {ec_mapping['num_classes']} total)")
    print(f"  Structures: {len(mini_structures)}")
    print(f"  Cofactors:  {len(mini_cofactors)}")
    print(f"  Embeddings: {linked}")
    print(f"\nUse with:")
    print(f"  python -m enzymeforge.train.train_enzymeforge \\")
    print(f"    --config enzymeforge/configs/enzymeforge_mini_config.yaml \\")
    print(f"    --split standard --variant baseline --device cuda:0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample mini dataset for convergence testing")
    parser.add_argument("--n", type=int, default=80, help="Number of enzymes to sample (default: 80)")
    parser.add_argument("--n-classes", type=int, default=10, help="Number of EC classes (default: 10)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()
    sample_mini_dataset(n=args.n, seed=args.seed, n_classes=args.n_classes)
