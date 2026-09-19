"""Expand MechSplit training set with homologs from unused CLEAN entries.

NOT USED FOR ANY PUBLISHED RESULT.  The expansion excludes candidates that
share an EC with the MechSplit test set, but applies no mechanism-entry and no
sequence-identity criterion, so training on its output breaks both the
mechanism disjointness of the benchmark and the 30%-identity filter every
reported MechSplit run was trained under.  The shipped
enzymeforge_v2/ablation/ids/train_mechsplit_expanded.txt (66,040 ids) is its
output and produced no number in the paper.

Mining strategy: the CLEAN dataset has 75,028 entries but MechSplit only uses
34,644 (46%). The remaining 40,384 entries have pre-computed embeddings,
structures, and cofactors. We can safely add entries whose EC numbers don't
overlap with MechSplit test ECs.

Two expansion modes:
  - "ec_match": Only add entries whose EC matches a MechSplit train EC (conservative).
  - "all_safe": Add all entries that don't share any EC with MechSplit test (aggressive).

Reference: DeepEC (Ryu et al., PNAS 2019) trained on 1.4M sequences from
Swiss-Prot + TrEMBL. CLEAN (Yu et al., Science 2023) trained on ~220K
Swiss-Prot entries. The MechSplit training partition is 28,335 proteins
(25,923 after the 30%-identity filter), which is what motivated this
experiment.

Usage:
    python -m enzymeforge.data.mechsplit_expand --mode all_safe
    python -m enzymeforge.data.mechsplit_expand --mode ec_match
"""

import argparse
import os
import pickle
from pathlib import Path


def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def save_pickle(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved: {path}")


def expand_mechsplit(processed_dir, mode="all_safe"):
    """Build expanded MechSplit training set.

    Args:
        processed_dir: Path to data/enzymeforge/processed/.
        mode: "ec_match" (only entries matching train ECs) or
              "all_safe" (all entries not matching test ECs).

    Returns:
        Dict with same structure as mechsplit.pkl.
    """
    processed_dir = Path(processed_dir)

    # Load data
    records = load_pickle(processed_dir / 'clean_records.pkl')
    mechsplit = load_pickle(processed_dir / 'mechsplit.pkl')

    rec_by_id = {r['entry']: r for r in records}
    train_set = set(mechsplit['train_entries'])
    test_set = set(mechsplit['test_entries'])
    mechsplit_all = train_set | test_set

    # Collect test ECs (must NEVER appear in expanded train)
    test_ecs = set()
    for entry_id in mechsplit['test_entries']:
        if entry_id in rec_by_id:
            for ec in rec_by_id[entry_id]['ec'].split(';'):
                test_ecs.add(ec.strip())

    # Collect train ECs (for ec_match mode)
    train_ecs = set()
    for entry_id in mechsplit['train_entries']:
        if entry_id in rec_by_id:
            for ec in rec_by_id[entry_id]['ec'].split(';'):
                train_ecs.add(ec.strip())

    # Check feature availability
    embed_dir = processed_dir / 'embeddings_pt'
    structs = load_pickle(processed_dir / 'all_structures.pkl')
    cofactors = load_pickle(processed_dir / 'all_cofactors.pkl')

    # Find expansion candidates
    expansion = []
    skipped_no_features = 0
    skipped_test_ec_leak = 0
    skipped_no_ec_match = 0

    for rec in records:
        entry_id = rec['entry']

        # Skip entries already in MechSplit
        if entry_id in mechsplit_all:
            continue

        # Parse ECs for this entry
        entry_ecs = set(ec.strip() for ec in rec['ec'].split(';'))

        # CRITICAL: exclude if ANY EC overlaps with test ECs
        if entry_ecs & test_ecs:
            skipped_test_ec_leak += 1
            continue

        # In ec_match mode, require overlap with train ECs
        if mode == "ec_match" and not (entry_ecs & train_ecs):
            skipped_no_ec_match += 1
            continue

        # Check all features exist
        has_embed = os.path.exists(embed_dir / f'{entry_id}.pt')
        has_struct = entry_id in structs
        has_cof = entry_id in cofactors
        if not (has_embed and has_struct and has_cof):
            skipped_no_features += 1
            continue

        expansion.append(entry_id)

    # Build expanded mechsplit
    expanded_train = list(mechsplit['train_entries']) + expansion

    result = {
        'train_entries': expanded_train,
        'test_entries': mechsplit['test_entries'],  # unchanged
        'num_clusters': mechsplit['num_clusters'],
        'stats': {
            **mechsplit['stats'],
            'expansion_mode': mode,
            'original_train': len(mechsplit['train_entries']),
            'added_entries': len(expansion),
            'expanded_train': len(expanded_train),
            'skipped_test_ec_leak': skipped_test_ec_leak,
            'skipped_no_features': skipped_no_features,
            'skipped_no_ec_match': skipped_no_ec_match,
            'test_ecs_excluded': len(test_ecs),
            'train_ecs': len(train_ecs),
        },
    }

    print(f"\n=== MechSplit Expansion ({mode}) ===")
    print(f"Original train: {len(mechsplit['train_entries']):,}")
    print(f"Added entries:  {len(expansion):,}")
    print(f"Expanded train: {len(expanded_train):,}")
    print(f"Test entries:   {len(mechsplit['test_entries']):,} (unchanged)")
    print(f"Expansion ratio: {len(expanded_train) / len(mechsplit['train_entries']):.2f}x")
    print(f"\nSkipped (test EC leak): {skipped_test_ec_leak:,}")
    print(f"Skipped (no features): {skipped_no_features:,}")
    if mode == "ec_match":
        print(f"Skipped (no EC match): {skipped_no_ec_match:,}")
    print(f"Test ECs excluded: {len(test_ecs)}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Expand MechSplit training set with unused CLEAN entries"
    )
    parser.add_argument(
        "--mode", type=str, default="all_safe",
        choices=["ec_match", "all_safe"],
        help="Expansion mode: 'ec_match' (conservative) or 'all_safe' (aggressive)",
    )
    parser.add_argument(
        "--processed-dir", type=str,
        default="data/enzymeforge/processed",
        help="Path to processed data directory",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output pickle path (default: mechsplit_expanded_{mode}.pkl)",
    )
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    if not processed_dir.is_absolute():
        # Resolve relative to project root
        project_root = Path(__file__).resolve().parent.parent.parent
        processed_dir = project_root / processed_dir

    result = expand_mechsplit(processed_dir, mode=args.mode)

    output_path = args.output
    if output_path is None:
        output_path = processed_dir / f'mechsplit_expanded_{args.mode}.pkl'
    save_pickle(result, output_path)


if __name__ == "__main__":
    main()
