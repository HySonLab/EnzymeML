"""Feature extraction utilities for the EnzymeML pipeline.

Provides adjacency matrix computation from 3D structure coordinates,
sequence-to-structure alignment for embeddings, and a placeholder
FeatureExtractor class.
"""

import torch

CA_ATOM_INDEX = 1  # Backbone atom order: N=0, CA=1, C=2, O=3, R-group=4


# ---------------------------------------------------------------------------
# Adjacency matrix
# ---------------------------------------------------------------------------

def get_adjacency_matrix(structure, threshold=8.0):
    """Build a binary adjacency matrix from CA-CA pairwise distances.

    Args:
        structure: Tensor of shape ``[B, L, 5, 3]`` where the 5 backbone
            atoms are ordered (N, CA, C, O, R-group) and 3 = xyz coords.
        threshold: Distance cutoff in Angstroms.  Residue pairs whose
            CA atoms are closer than *threshold* are connected (1.0),
            otherwise disconnected (0.0).

    Returns:
        Tensor of shape ``[B, L, L]`` with values in {0.0, 1.0}.
        Rows / columns corresponding to residues with NaN CA coordinates
        are set to 0.
    """
    ca_coords = structure[:, :, CA_ATOM_INDEX, :]             # [B, L, 3]

    nan_mask = torch.isnan(ca_coords).any(dim=-1)           # [B, L]

    safe_coords = torch.where(
        nan_mask.unsqueeze(-1),
        torch.full_like(ca_coords, 1e6),
        ca_coords,
    )

    distances = torch.cdist(safe_coords, safe_coords)       # [B, L, L]

    adjacency = (distances < threshold).float()              # [B, L, L]

    row_valid = (~nan_mask).float()                          # [B, L]
    valid_mask = row_valid.unsqueeze(-1) * row_valid.unsqueeze(-2)  # [B, L, L]

    return adjacency * valid_mask


# ---------------------------------------------------------------------------
# Embedding ↔ structure alignment
# ---------------------------------------------------------------------------

def _find_substring_offset(full_seq, sub_seq):
    """Return the start index of *sub_seq* inside *full_seq*, or -1."""
    return full_seq.find(sub_seq)


def align_embedding_to_structure(embedding, seq, pdb_seq):
    """Align an embedding (or label) tensor to match PDB structure length.

    The full protein sequence (*seq*) may be longer than the region
    resolved in the PDB (*pdb_seq*).  This function extracts the
    portion of *embedding* that corresponds to the PDB region.

    Args:
        embedding: Tensor of shape ``[L1, D]`` (2-D) or ``[L1]`` (1-D),
            where *L1* == ``len(seq)``.
        seq: Full amino-acid sequence string.
        pdb_seq: Amino-acid sequence extracted from the PDB structure.

    Returns:
        Tensor whose first dimension equals ``len(pdb_seq)``.
    """
    if embedding.dim() not in (1, 2):
        raise ValueError(
            f"embedding must be 1-D [L] or 2-D [L, D], got {embedding.dim()}-D"
        )

    target_len = len(pdb_seq)
    source_len = embedding.shape[0]

    if source_len == target_len:
        return embedding.clone()

    offset = _find_substring_offset(seq, pdb_seq)

    if offset >= 0 and offset + target_len <= source_len:
        return embedding[offset:offset + target_len].clone()

    reverse_offset = _find_substring_offset(pdb_seq, seq)
    if reverse_offset >= 0:
        pad_before = reverse_offset
        pad_after = target_len - source_len - pad_before
        pad_before = max(pad_before, 0)
        pad_after = max(pad_after, 0)
        if embedding.dim() == 1:
            return torch.nn.functional.pad(embedding, (pad_before, pad_after))
        return torch.nn.functional.pad(embedding, (0, 0, pad_before, pad_after))

    if source_len > target_len:
        return embedding[:target_len].clone()

    if embedding.dim() == 1:
        return torch.nn.functional.pad(embedding, (0, target_len - source_len))
    return torch.nn.functional.pad(embedding, (0, 0, 0, target_len - source_len))
