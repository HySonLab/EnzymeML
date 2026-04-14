"""
Build per-residue catalytic attention features for EnzymeForge proteins.

For each protein, produces a [L, 5] numpy array with columns:
  0: is_catalytic   — binary, 1 if M-CSA catalytic or UniProt active site
  1: is_binding     — binary, 1 if UniProt binding site
  2: dist_to_nearest_active — Angstroms to nearest catalytic/active CA
  3: active_site_proximity  — exp(-dist/6.0), smooth proximity score
  4: source_confidence      — 1.0 M-CSA direct, 0.8 UniProt active, 0.6 binding, 0.4 EC-transfer, 0.0 none

Priority for catalytic/active annotations:
  1. Direct M-CSA match (by UniProt ID)
  2. UniProt active site annotations
  3. UniProt binding site annotations (is_binding only, not is_catalytic)
  4. M-CSA EC-based transfer
  5. No annotation
"""

import pickle
import numpy as np
import torch
import os
import sys
from collections import defaultdict


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PATHS = {
    "mcsa_entries": os.path.join(BASE_DIR, "new_enzyme_function_prediction/data/mcsa/mcsa_entries.pkl"),
    "mcsa_mapping": os.path.join(BASE_DIR, "new_enzyme_function_prediction/data/mcsa/protein_mcsa_mapping.pkl"),
    "uniprot_active": os.path.join(BASE_DIR, "new_enzyme_function_prediction/data/uniprot_active_sites/uniprot_active_sites.pkl"),
    "uniprot_binding": os.path.join(BASE_DIR, "new_enzyme_function_prediction/data/uniprot_active_sites/uniprot_binding_sites.pkl"),
    "structures": os.path.join(BASE_DIR, "data/enzymeforge/processed/all_structures.pkl"),
    "records": os.path.join(BASE_DIR, "data/enzymeforge/processed/clean_records.pkl"),
    "output_features": os.path.join(BASE_DIR, "new_enzyme_function_prediction/data/active_site_features.pkl"),
    "output_report": os.path.join(BASE_DIR, "new_enzyme_function_prediction/data/active_site_coverage.txt"),
}


def load_data():
    """Load all prerequisite data files."""
    data = {}
    for name, path in PATHS.items():
        if name.startswith("output"):
            continue
        print(f"Loading {name} from {path}...")
        with open(path, "rb") as f:
            data[name] = pickle.load(f)
    return data


def get_sequence_length(entry_id, data):
    """Get sequence length for a protein. Try structures first, then records."""
    if entry_id in data["structures"]:
        coords, seq = data["structures"][entry_id]
        return len(seq), coords
    # Fallback to records
    for rec in data["_records_by_entry"].get(entry_id, []):
        return len(rec["sequence"]), None
    return None, None


def extract_mcsa_direct_residues(entry_id, data):
    """Get catalytic residue positions from direct M-CSA UniProt match.

    Returns set of 0-indexed residue positions, or None if no direct match.
    """
    mapping = data["mcsa_mapping"]
    if entry_id not in mapping:
        return None
    info = mapping[entry_id]
    if not info.get("direct_uniprot_match", False):
        return None

    residues = set()
    for res in info.get("catalytic_residues", []):
        # auth_resid is 1-indexed PDB numbering; resid is internal
        # For direct UniProt matches, use auth_resid as 1-indexed position
        pos = res.get("auth_resid", res.get("resid"))
        if pos is not None:
            residues.add(int(pos) - 1)  # Convert to 0-indexed
    return residues if residues else None


def extract_mcsa_ec_transfer_residues(entry_id, data):
    """Get catalytic residue positions from EC-based M-CSA transfer.

    Returns set of 0-indexed residue positions, or None if no EC match.
    """
    mapping = data["mcsa_mapping"]
    if entry_id not in mapping:
        return None
    info = mapping[entry_id]
    if info.get("direct_uniprot_match", False):
        return None  # Already handled by direct match
    if not info.get("ec_match", False):
        return None

    residues = set()
    for res in info.get("catalytic_residues", []):
        pos = res.get("auth_resid", res.get("resid"))
        if pos is not None:
            residues.add(int(pos) - 1)  # Convert to 0-indexed
    return residues if residues else None


def extract_uniprot_active_sites(entry_id, data):
    """Get active site positions from UniProt annotations.

    Returns set of 0-indexed residue positions, or None if not available.
    """
    active_sites = data["uniprot_active"]
    if entry_id not in active_sites:
        return None

    residues = set()
    for ann in active_sites[entry_id]:
        start = ann["start"]
        end = ann["end"]
        for pos in range(start, end + 1):
            residues.add(pos - 1)  # Convert to 0-indexed
    return residues if residues else None


def extract_uniprot_binding_sites(entry_id, data):
    """Get binding site positions from UniProt annotations.

    Returns set of 0-indexed residue positions, or None if not available.
    """
    binding_sites = data["uniprot_binding"]
    if entry_id not in binding_sites:
        return None

    residues = set()
    for ann in binding_sites[entry_id]:
        start = ann["start"]
        end = ann["end"]
        for pos in range(start, end + 1):
            residues.add(pos - 1)  # Convert to 0-indexed
    return residues if residues else None


def compute_ca_distances(coords, active_positions, seq_len):
    """Compute distance from each residue CA to nearest active site CA.

    Args:
        coords: torch tensor [L, 5, 3] — backbone atoms (CA is index 1 typically,
                 but we use index 0 as the first atom which is often N; let's check)
                 Actually the structure is [L, 5, 3] for 5 backbone atoms.
                 We'll use the CA atom (index 1) for distance calculations.
        active_positions: set of 0-indexed active residue positions
        seq_len: sequence length

    Returns:
        numpy array [L] of distances in Angstroms
    """
    if coords is None or len(active_positions) == 0:
        return np.full(seq_len, 999.0)

    # Extract CA coordinates (index 1 = CA in standard backbone ordering N, CA, C, O, CB)
    if isinstance(coords, torch.Tensor):
        ca_coords = coords[:, 1, :]  # [L, 3] — keep as torch tensor
    else:
        ca_coords = torch.tensor(coords, dtype=torch.float32)[:, 1, :]

    L = ca_coords.shape[0]

    # Filter active positions to valid range
    valid_active = [p for p in active_positions if 0 <= p < L]
    if not valid_active:
        return np.full(seq_len, 999.0, dtype=np.float32)

    active_ca = ca_coords[valid_active]  # [N_active, 3]

    # Compute pairwise distances using torch (avoids numpy internal issues with large memory)
    dists = torch.cdist(ca_coords.unsqueeze(0), active_ca.unsqueeze(0)).squeeze(0)  # [L, N_active]
    min_dists = dists.min(dim=1).values.numpy()  # [L]

    # Pad or truncate to seq_len if needed
    if len(min_dists) < seq_len:
        result = np.full(seq_len, 999.0, dtype=np.float32)
        result[:len(min_dists)] = min_dists
        return result
    return min_dists[:seq_len]


def build_features_for_protein(entry_id, data):
    """Build [L, 5] feature array for a single protein.

    Returns:
        features: numpy array [L, 5]
        source: str — annotation source used
    """
    seq_len, coords = get_sequence_length(entry_id, data)
    if seq_len is None:
        return None, "missing"

    features = np.zeros((seq_len, 5), dtype=np.float32)

    # Determine catalytic/active site residues with priority
    catalytic_positions = set()
    binding_positions = set()
    source = "none"
    confidence = 0.0

    # Priority 1: Direct M-CSA match
    mcsa_direct = extract_mcsa_direct_residues(entry_id, data)
    if mcsa_direct is not None:
        catalytic_positions = mcsa_direct
        source = "mcsa_direct"
        confidence = 1.0
    else:
        # Priority 2: UniProt active sites
        uniprot_active = extract_uniprot_active_sites(entry_id, data)
        if uniprot_active is not None:
            catalytic_positions = uniprot_active
            source = "uniprot_active"
            confidence = 0.8
        else:
            # Priority 4: M-CSA EC-based transfer
            mcsa_ec = extract_mcsa_ec_transfer_residues(entry_id, data)
            if mcsa_ec is not None:
                catalytic_positions = mcsa_ec
                source = "mcsa_ec_transfer"
                confidence = 0.4

    # Priority 3: UniProt binding sites (always check, independent channel)
    uniprot_binding = extract_uniprot_binding_sites(entry_id, data)
    if uniprot_binding is not None:
        binding_positions = uniprot_binding
        # If no catalytic source yet, use binding as catalytic fallback
        if source == "none":
            source = "uniprot_binding"
            confidence = 0.6

    # Filter positions to valid range
    catalytic_positions = {p for p in catalytic_positions if 0 <= p < seq_len}
    binding_positions = {p for p in binding_positions if 0 <= p < seq_len}

    # Column 0: is_catalytic
    for p in catalytic_positions:
        features[p, 0] = 1.0

    # Column 1: is_binding
    for p in binding_positions:
        features[p, 1] = 1.0

    # All active positions (union of catalytic and binding for distance calc)
    all_active = catalytic_positions | binding_positions

    # Column 2: dist_to_nearest_active
    if all_active:
        dists = compute_ca_distances(coords, all_active, seq_len)
        features[:, 2] = dists
        # Set distance to 0 for active site residues themselves
        for p in all_active:
            if p < seq_len:
                features[p, 2] = 0.0
    else:
        features[:, 2] = 999.0

    # Column 3: active_site_proximity = exp(-dist/6.0)
    features[:, 3] = np.exp(-features[:, 2] / 6.0)

    # Column 4: source_confidence
    features[:, 4] = confidence

    return features, source


def build_all_features():
    """Build features for all proteins in the dataset."""
    data = load_data()

    # Index records by entry for fast lookup
    data["_records_by_entry"] = defaultdict(list)
    for rec in data["records"]:
        data["_records_by_entry"][rec["entry"]].append(rec)

    # Get all unique protein IDs from records
    all_entries = list({rec["entry"] for rec in data["records"]})
    all_entries.sort()
    print(f"\nTotal unique proteins in dataset: {len(all_entries)}")

    # Build features
    all_features = {}
    source_counts = defaultdict(int)
    active_residue_counts = []
    binding_residue_counts = []
    feature_shapes = []
    missing_count = 0

    for i, entry_id in enumerate(all_entries):
        if (i + 1) % 10000 == 0:
            print(f"  Processing {i+1}/{len(all_entries)}...")

        features, source = build_features_for_protein(entry_id, data)
        if features is None:
            missing_count += 1
            continue

        all_features[entry_id] = features
        source_counts[source] += 1
        feature_shapes.append(features.shape)

        n_catalytic = int(features[:, 0].sum())
        n_binding = int(features[:, 1].sum())
        active_residue_counts.append(n_catalytic)
        binding_residue_counts.append(n_binding)

    print(f"\nBuilt features for {len(all_features)} proteins")
    print(f"Missing (no sequence): {missing_count}")

    # Generate report
    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("Active Site Feature Coverage Report")
    report_lines.append("=" * 60)
    report_lines.append(f"Total proteins in dataset: {len(all_entries)}")
    report_lines.append(f"Proteins with features: {len(all_features)}")
    report_lines.append(f"Missing proteins: {missing_count}")
    report_lines.append("")
    report_lines.append("Annotation Source Breakdown:")
    for src in ["mcsa_direct", "uniprot_active", "uniprot_binding", "mcsa_ec_transfer", "none"]:
        cnt = source_counts.get(src, 0)
        pct = 100.0 * cnt / len(all_features) if all_features else 0
        report_lines.append(f"  {src:25s}: {cnt:6d} ({pct:5.1f}%)")
    report_lines.append("")

    has_annotation = sum(1 for s in ["mcsa_direct", "uniprot_active", "uniprot_binding", "mcsa_ec_transfer"]
                         for _ in range(source_counts.get(s, 0)))
    pct_annotated = 100.0 * has_annotation / len(all_features) if all_features else 0
    report_lines.append(f"Total with any annotation: {has_annotation} ({pct_annotated:.1f}%)")
    report_lines.append("")

    arr_cat = np.array(active_residue_counts)
    arr_bind = np.array(binding_residue_counts)
    has_cat = (arr_cat > 0).sum()
    has_bind = (arr_bind > 0).sum()
    report_lines.append("Residue Statistics:")
    report_lines.append(f"  Proteins with catalytic residues: {has_cat}")
    if has_cat > 0:
        report_lines.append(f"  Avg catalytic residues (when present): {arr_cat[arr_cat > 0].mean():.1f}")
        report_lines.append(f"  Max catalytic residues: {arr_cat.max()}")
    report_lines.append(f"  Proteins with binding residues: {has_bind}")
    if has_bind > 0:
        report_lines.append(f"  Avg binding residues (when present): {arr_bind[arr_bind > 0].mean():.1f}")
        report_lines.append(f"  Max binding residues: {arr_bind.max()}")
    report_lines.append("")

    shapes_arr = np.array([(s[0], s[1]) for s in feature_shapes])
    report_lines.append("Feature Shape Statistics:")
    report_lines.append(f"  Feature dimension: 5 (is_catalytic, is_binding, dist_to_nearest_active, active_site_proximity, source_confidence)")
    report_lines.append(f"  Sequence length — min: {shapes_arr[:,0].min()}, max: {shapes_arr[:,0].max()}, mean: {shapes_arr[:,0].mean():.1f}")
    report_lines.append(f"  All features have shape [L, 5]: {all(s[1] == 5 for s in feature_shapes)}")

    report = "\n".join(report_lines)
    print("\n" + report)

    # Save outputs
    print(f"\nSaving features to {PATHS['output_features']}...")
    with open(PATHS["output_features"], "wb") as f:
        pickle.dump(all_features, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Saving report to {PATHS['output_report']}...")
    with open(PATHS["output_report"], "w") as f:
        f.write(report + "\n")

    # Verification
    print("\n--- Verification ---")
    record_entries = {rec["entry"] for rec in data["records"]}
    feature_entries = set(all_features.keys())
    # Check that all entries with structures have features
    struct_entries = set(data["structures"].keys())
    in_both = record_entries & struct_entries
    missing_features = in_both - feature_entries
    print(f"Records: {len(record_entries)}, Structures: {len(struct_entries)}, Features: {len(feature_entries)}")
    print(f"Proteins with both record+structure but missing features: {len(missing_features)}")
    if missing_features:
        print(f"  Sample missing: {list(missing_features)[:5]}")

    # Check shape consistency
    bad_shapes = [(k, v.shape) for k, v in all_features.items() if v.shape[1] != 5]
    print(f"Features with wrong dimension: {len(bad_shapes)}")

    return all_features, report


if __name__ == "__main__":
    build_all_features()
