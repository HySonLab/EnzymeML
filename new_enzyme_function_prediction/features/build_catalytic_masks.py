"""Build per-residue catalytic attention masks for EnzymeForge proteins.

Sources (priority order):
1. M-CSA direct UniProt match -> exact catalytic residue positions
2. UniProt active site annotations -> residue positions
3. UniProt binding site annotations -> residue positions (binary mask only)

Output: dict keyed by UniProt ID, value = tensor [L, 5] analogous to all_cofactors.pkl.
Feature channels:
  0: binary catalytic mask (1 if residue is M-CSA catalytic or UniProt active site)
  1: binary binding mask (1 if residue is UniProt binding site)
  2: proximity mask (1.0 within 6A of catalytic residue, linear decay to 0 at 10A)
  3: normalized distance to nearest catalytic residue (0=at site, 1=farthest)
  4: has_annotation flag (1 if protein has any catalytic/active site annotation)
"""

import pickle
import torch
import os
import sys
import time

BASE_DIR = "/home/hanlehngoc080601@gmail.com/Documents/ai-researcher/EnzymeML"
OUTPUT_DIR = os.path.join(BASE_DIR, "new_enzyme_function_prediction/data/catalytic_masks")
FEAT_DIM = 5
INNER_RADIUS = 6.0
OUTER_RADIUS = 10.0
CA_ATOM_IDX = 1  # N=0, CA=1, C=2, O=3, CB=4


def load_data():
    proc = os.path.join(BASE_DIR, "data/enzymeforge/processed")
    feat = os.path.join(BASE_DIR, "new_enzyme_function_prediction/data")

    with open(os.path.join(proc, "all_structures.pkl"), "rb") as f:
        structures = pickle.load(f)
    with open(os.path.join(proc, "clean_records.pkl"), "rb") as f:
        records = pickle.load(f)
    with open(os.path.join(feat, "mcsa/protein_mcsa_mapping.pkl"), "rb") as f:
        mcsa_mapping = pickle.load(f)
    with open(os.path.join(feat, "uniprot_active_sites/uniprot_active_sites.pkl"), "rb") as f:
        uniprot_active = pickle.load(f)
    with open(os.path.join(feat, "uniprot_active_sites/uniprot_binding_sites.pkl"), "rb") as f:
        uniprot_binding = pickle.load(f)
    return structures, records, mcsa_mapping, uniprot_active, uniprot_binding


def get_catalytic_positions(uid, seq_len, mcsa_mapping, uniprot_active):
    """Get catalytic/active site residue positions (0-indexed)."""
    positions = set()

    # M-CSA direct match (highest priority)
    if uid in mcsa_mapping and mcsa_mapping[uid].get("direct_uniprot_match", False):
        for res in mcsa_mapping[uid].get("catalytic_residues", []):
            pos = res.get("auth_resid", res.get("resid", None))
            if pos is not None:
                idx = pos - 1  # 1-indexed to 0-indexed
                if 0 <= idx < seq_len:
                    positions.add(idx)

    # UniProt active sites (1-indexed)
    if uid in uniprot_active:
        for site in uniprot_active[uid]:
            start = site["start"] - 1
            end = site["end"]
            for idx in range(max(0, start), min(end, seq_len)):
                positions.add(idx)

    return positions


def get_binding_positions(uid, seq_len, uniprot_binding):
    """Get binding site residue positions (0-indexed)."""
    positions = set()
    if uid in uniprot_binding:
        for site in uniprot_binding[uid]:
            start = site["start"] - 1
            end = site["end"]
            for idx in range(max(0, start), min(end, seq_len)):
                positions.add(idx)
    return positions


def compute_min_distances(ca_coords, site_indices):
    """Compute min CA-CA distance from each residue to nearest site residue.

    ca_coords: [L, 3] tensor
    site_indices: list of 0-indexed positions
    Returns: [L] tensor of distances
    """
    min_d = torch.full((ca_coords.shape[0],), float("inf"))
    for i in site_indices:
        d = torch.norm(ca_coords - ca_coords[i : i + 1], dim=1)
        min_d = torch.minimum(min_d, d)
    return min_d


def build_mask(ca_coords, catalytic_pos, binding_pos, seq_len):
    """Build [L, FEAT_DIM] feature tensor."""
    features = torch.zeros(seq_len, FEAT_DIM, dtype=torch.float32)

    # Channel 0: binary catalytic mask
    for pos in catalytic_pos:
        if pos < seq_len:
            features[pos, 0] = 1.0

    # Channel 1: binary binding mask
    for pos in binding_pos:
        if pos < seq_len:
            features[pos, 1] = 1.0

    # Channels 2-3: proximity features based on catalytic sites only
    has_catalytic = len(catalytic_pos) > 0
    features[:, 4] = 1.0 if has_catalytic else 0.0

    if has_catalytic:
        site_idx = sorted(idx for idx in catalytic_pos if idx < seq_len)
        if site_idx:
            min_dists = compute_min_distances(ca_coords, site_idx)

            # Channel 2: graded proximity mask
            proximity = torch.zeros(seq_len)
            within_inner = min_dists <= INNER_RADIUS
            in_transition = (min_dists > INNER_RADIUS) & (min_dists <= OUTER_RADIUS)
            proximity[within_inner] = 1.0
            proximity[in_transition] = 1.0 - (min_dists[in_transition] - INNER_RADIUS) / (
                OUTER_RADIUS - INNER_RADIUS
            )
            features[:, 2] = proximity

            # Channel 3: normalized distance
            max_dist = min_dists.max()
            if max_dist > 0:
                features[:, 3] = min_dists / max_dist

    return features


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    t0 = time.time()
    sys.stdout.write("Loading data...\n")
    sys.stdout.flush()
    structures, records, mcsa_mapping, uniprot_active, uniprot_binding = load_data()
    sys.stdout.write(f"Data loaded in {time.time()-t0:.1f}s\n")
    sys.stdout.flush()

    all_ids = sorted(structures.keys())
    sys.stdout.write(f"Total proteins with structures: {len(all_ids)}\n")
    sys.stdout.flush()

    catalytic_masks = {}
    stats = {
        "total": 0,
        "has_mcsa_direct": 0,
        "has_uniprot_active": 0,
        "has_uniprot_binding": 0,
        "has_catalytic": 0,
        "has_any_annotation": 0,
        "no_annotation": 0,
    }

    t1 = time.time()
    for i, uid in enumerate(all_ids):
        if (i + 1) % 10000 == 0 or i == 0:
            elapsed = time.time() - t1
            sys.stdout.write(f"Processing {i+1}/{len(all_ids)} ({elapsed:.1f}s elapsed)...\n")
            sys.stdout.flush()

        coords_tensor, seq = structures[uid]
        seq_len = len(seq)
        ca_coords = coords_tensor[:, CA_ATOM_IDX, :]
        stats["total"] += 1

        catalytic_pos = get_catalytic_positions(uid, seq_len, mcsa_mapping, uniprot_active)
        binding_pos = get_binding_positions(uid, seq_len, uniprot_binding)

        # Stats
        if uid in mcsa_mapping and mcsa_mapping[uid].get("direct_uniprot_match", False):
            stats["has_mcsa_direct"] += 1
        if uid in uniprot_active:
            stats["has_uniprot_active"] += 1
        if uid in uniprot_binding:
            stats["has_uniprot_binding"] += 1
        if catalytic_pos:
            stats["has_catalytic"] += 1
        if catalytic_pos or binding_pos:
            stats["has_any_annotation"] += 1
        else:
            stats["no_annotation"] += 1

        mask = build_mask(ca_coords, catalytic_pos, binding_pos, seq_len)
        catalytic_masks[uid] = mask

    sys.stdout.write(f"Processing complete in {time.time()-t1:.1f}s\n")
    sys.stdout.flush()

    # Save
    output_path = os.path.join(OUTPUT_DIR, "all_catalytic_masks.pkl")
    sys.stdout.write(f"Saving to {output_path}...\n")
    sys.stdout.flush()
    with open(output_path, "wb") as f:
        pickle.dump(catalytic_masks, f)

    # Coverage report
    total = stats["total"]
    sample_lines = []
    for k in list(catalytic_masks.keys())[:5]:
        sample_lines.append(f"  {k}: {catalytic_masks[k].shape}")

    report = f"""Catalytic Attention Mask Coverage Report
=========================================
Total proteins processed: {total}

Annotation sources:
  M-CSA direct UniProt match: {stats['has_mcsa_direct']} ({100*stats['has_mcsa_direct']/total:.1f}%)
  UniProt active sites: {stats['has_uniprot_active']} ({100*stats['has_uniprot_active']/total:.1f}%)
  UniProt binding sites: {stats['has_uniprot_binding']} ({100*stats['has_uniprot_binding']/total:.1f}%)

Combined coverage:
  Has catalytic/active site annotations: {stats['has_catalytic']} ({100*stats['has_catalytic']/total:.1f}%)
  Has any annotation (catalytic or binding): {stats['has_any_annotation']} ({100*stats['has_any_annotation']/total:.1f}%)
  No annotations (zero mask): {stats['no_annotation']} ({100*stats['no_annotation']/total:.1f}%)

Output format:
  Dict keyed by UniProt ID -> tensor [L, {FEAT_DIM}]
  Channel 0: binary catalytic mask (M-CSA + UniProt active sites)
  Channel 1: binary binding site mask (UniProt binding sites)
  Channel 2: proximity mask (1.0 within {INNER_RADIUS}A, linear decay to 0 at {OUTER_RADIUS}A from catalytic sites)
  Channel 3: normalized distance to nearest catalytic site (0=at site, 1=farthest)
  Channel 4: has_catalytic_annotation flag

Sample tensor shapes:
{chr(10).join(sample_lines)}
"""
    sys.stdout.write(report)
    sys.stdout.flush()
    with open(os.path.join(OUTPUT_DIR, "coverage_report.txt"), "w") as f:
        f.write(report)

    sys.stdout.write("Done!\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
