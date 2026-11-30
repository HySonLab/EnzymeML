"""Extract per-residue cofactor proximity features from AlphaFill.

Downloads AlphaFill-enriched mmCIF files (which contain transplanted ligands)
and computes distance-based cofactor features for each residue.

Output per residue: [normalized_distance, one_hot_cofactor_type[20]] → 21-dim.
"""

import logging
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import torch

logger = logging.getLogger(__name__)

# 20 common cofactor/metal types with index mapping
COFACTOR_TYPES = {
    'HEM': 0, 'FAD': 1, 'FMN': 2, 'NAD': 3, 'NAP': 4,  # NAP = NADP
    'PLP': 5, 'TPP': 6, 'COA': 7, 'SAM': 8, 'ATP': 9,
    'MG': 10, 'ZN': 11, 'FE': 12, 'FE2': 13, 'MN': 14,
    'CU': 15, 'CA': 16, 'MO': 17, 'NI': 18, 'CO': 19,
}

NUM_COFACTOR_TYPES = len(COFACTOR_TYPES)
COFACTOR_DIM = 1 + NUM_COFACTOR_TYPES  # 1 distance + 20 one-hot = 21

ALPHAFILL_BASE_URL = "https://alphafill.eu/v1/aff"
FETCH_TIMEOUT = 30
REQUEST_DELAY = 0.05  # rate-limit between requests
COFACTOR_DISTANCE_CUTOFF = 20.0  # Angstroms


def fetch_alphafill_cif(uniprot_id, cache_dir=None):
    """Download AlphaFill-enriched mmCIF file for a UniProt ID.

    The default ``/v1/aff/{id}`` endpoint returns mmCIF with transplanted
    ligand HETATM records included.

    Args:
        uniprot_id: UniProt accession string.
        cache_dir: Optional directory for caching CIF files.

    Returns:
        CIF text (str) on success, None on failure.
    """
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f"{uniprot_id}.cif"
        if cache_path.exists() and cache_path.stat().st_size > 0:
            try:
                with open(cache_path, 'r') as f:
                    return f.read()
            except OSError as e:
                logger.warning("Failed to read cache for %s: %s", uniprot_id, e)

    url = f"{ALPHAFILL_BASE_URL}/{uniprot_id}"
    try:
        time.sleep(REQUEST_DELAY)
        req = Request(url, headers={"User-Agent": "EnzymeML/1.0"})
        with urlopen(req, timeout=FETCH_TIMEOUT) as response:
            cif_text = response.read().decode("utf-8")
    except HTTPError as e:
        if e.code == 404:
            logger.info("No AlphaFill model for %s (404)", uniprot_id)
        else:
            logger.warning("AlphaFill HTTP error for %s: %s", uniprot_id, e.code)
        return None
    except (URLError, OSError, TimeoutError) as e:
        logger.warning("AlphaFill fetch failed for %s: %s", uniprot_id, e)
        return None

    if not cif_text or not cif_text.startswith("data_"):
        logger.warning("Invalid CIF response for %s", uniprot_id)
        return None

    if cache_dir is not None:
        try:
            cache_path = Path(cache_dir) / f"{uniprot_id}.cif"
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, 'w') as f:
                f.write(cif_text)
        except OSError as e:
            logger.warning("Failed to cache CIF for %s: %s", uniprot_id, e)

    return cif_text


# Regex for HETATM lines in mmCIF _atom_site loop
# Format: HETATM id element atom_name alt_id comp_id asym_id entity_id seq_id ins_code x y z ...
_HETATM_RE = re.compile(
    r"^HETATM\s+\d+\s+\S+\s+\S+\s+\S+\s+(\S+)\s+\S+\s+\S+\s+\S+\s+\S+"
    r"\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)"
)


def parse_transplanted_ligands(cif_text):
    """Extract transplanted ligand coordinates from AlphaFill CIF.

    Parses HETATM records from the mmCIF text. Each HETATM belongs to a
    transplanted compound. Groups atoms by compound ID and collects
    their 3D coordinates.

    Args:
        cif_text: Raw mmCIF text from AlphaFill.

    Returns:
        List of dicts with ``"type"`` (str) and ``"positions"``
        (np.ndarray [N, 3]). Empty list if no ligands found.
    """
    if not cif_text:
        return []

    # Group atom positions by compound ID
    compound_atoms = {}

    for line in cif_text.splitlines():
        if not line.startswith("HETATM"):
            continue

        match = _HETATM_RE.match(line)
        if match is None:
            continue

        comp_id = match.group(1).upper()
        try:
            x = float(match.group(2))
            y = float(match.group(3))
            z = float(match.group(4))
        except ValueError:
            continue

        if comp_id not in compound_atoms:
            compound_atoms[comp_id] = []
        compound_atoms[comp_id].append([x, y, z])

    ligands = []
    for comp_id, positions in compound_atoms.items():
        ligands.append({
            "type": comp_id,
            "positions": np.array(positions, dtype=np.float32),
        })

    return ligands


def compute_residue_cofactor_features(ca_coords, ligands):
    """Compute per-residue cofactor proximity features.

    For each residue, finds the nearest ligand atom across all transplanted
    compounds and creates a feature vector with the normalized distance and
    a one-hot encoding of the nearest cofactor type.

    Args:
        ca_coords: np.ndarray [L, 3] — CA atom positions for each residue.
        ligands: List of dicts from parse_transplanted_ligands.

    Returns:
        torch.FloatTensor [L, COFACTOR_DIM] (21-dim per residue).
    """
    num_residues = ca_coords.shape[0]

    if not ligands:
        return torch.zeros(num_residues, COFACTOR_DIM, dtype=torch.float32)

    # Collect all ligand atoms with their cofactor type index
    all_positions = []
    all_type_indices = []

    for ligand in ligands:
        cofactor_type = ligand["type"]
        type_idx = COFACTOR_TYPES.get(cofactor_type, -1)
        positions = ligand["positions"]  # [N_atoms, 3]

        for pos in positions:
            all_positions.append(pos)
            all_type_indices.append(type_idx)

    if not all_positions:
        return torch.zeros(num_residues, COFACTOR_DIM, dtype=torch.float32)

    ligand_positions = np.array(all_positions, dtype=np.float32)  # [M, 3]
    type_indices = np.array(all_type_indices, dtype=np.int32)     # [M]

    # Compute pairwise distances: [L, M]
    diff = ca_coords[:, None, :] - ligand_positions[None, :, :]  # [L, M, 3]
    distances = np.sqrt(np.sum(diff ** 2, axis=2))                # [L, M]

    # Find nearest ligand atom per residue
    nearest_atom_idx = np.argmin(distances, axis=1)               # [L]
    min_distances = distances[np.arange(num_residues), nearest_atom_idx]  # [L]
    nearest_types = type_indices[nearest_atom_idx]                # [L]

    # Normalize distances: divide by cutoff, clip to [0, 1]
    normalized_distances = np.clip(
        min_distances / COFACTOR_DISTANCE_CUTOFF, 0.0, 1.0
    )

    # Build feature vectors: [distance, one_hot_type[20]]
    features = np.zeros((num_residues, COFACTOR_DIM), dtype=np.float32)
    features[:, 0] = normalized_distances

    # One-hot encode cofactor type (only for known types with index >= 0)
    for i in range(num_residues):
        type_idx = nearest_types[i]
        if 0 <= type_idx < NUM_COFACTOR_TYPES:
            features[i, 1 + type_idx] = 1.0

    return torch.tensor(features, dtype=torch.float32)


def extract_cofactor_features(uniprot_id, structure_tensor, cache_dir=None):
    """Extract cofactor features for a single protein.

    Args:
        uniprot_id: UniProt accession string.
        structure_tensor: torch.Tensor [L, 5, 3] — backbone atom coordinates.
            Index 1 (CA atom) is used for distance computation.
        cache_dir: Optional directory for caching AlphaFill CIF files.

    Returns:
        torch.FloatTensor [L, COFACTOR_DIM] — per-residue cofactor features.
        Returns zeros on any failure.
    """
    num_residues = structure_tensor.shape[0]

    try:
        # Extract CA coordinates (index 1 in the 5-atom backbone representation)
        if isinstance(structure_tensor, torch.Tensor):
            ca_coords = structure_tensor[:, 1, :].numpy()
        else:
            ca_coords = np.asarray(structure_tensor)[:, 1, :]

        cif_text = fetch_alphafill_cif(uniprot_id, cache_dir=cache_dir)
        ligands = parse_transplanted_ligands(cif_text)
        features = compute_residue_cofactor_features(ca_coords, ligands)

        if ligands:
            logger.debug(
                "Cofactor features for %s: %d ligand groups, %d total atoms",
                uniprot_id,
                len(ligands),
                sum(len(lig["positions"]) for lig in ligands),
            )

        return features

    except Exception as e:
        logger.warning(
            "Cofactor feature extraction failed for %s: %s", uniprot_id, e
        )
        return torch.zeros(num_residues, COFACTOR_DIM, dtype=torch.float32)


def extract_cofactor_features_batch(protein_ids, structure_dict, cache_dir=None):
    """Extract cofactor features for multiple proteins.

    Args:
        protein_ids: List of UniProt accession strings.
        structure_dict: Dict mapping protein_id to structure tensor ``[L, 5, 3]``
            or tuple ``(ndarray [L, 5, 3], pdb_seq_str)`` (both accepted).
        cache_dir: Optional directory for caching AlphaFill CIF files.

    Returns:
        Dict mapping protein_id to torch.FloatTensor [L, COFACTOR_DIM].
    """
    results = {}
    total = len(protein_ids)

    for idx, pid in enumerate(protein_ids):
        logger.info("Processing cofactor features: %s (%d/%d)", pid, idx + 1, total)

        structure_data = structure_dict.get(pid)
        if structure_data is None:
            logger.warning("No structure data for %s, returning zero features", pid)
            results[pid] = torch.zeros(1, COFACTOR_DIM, dtype=torch.float32)
            continue

        # Handle (structure_tensor, pdb_seq) tuple format
        if isinstance(structure_data, (tuple, list)):
            structure_data = structure_data[0]

        # Convert to tensor if needed
        if not isinstance(structure_data, torch.Tensor):
            structure_data = torch.tensor(structure_data, dtype=torch.float32)

        features = extract_cofactor_features(pid, structure_data, cache_dir=cache_dir)
        results[pid] = features

    logger.info(
        "Cofactor feature extraction complete: %d/%d proteins processed",
        len(results),
        total,
    )

    return results
