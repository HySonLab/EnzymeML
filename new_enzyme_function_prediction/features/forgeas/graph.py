"""Residue graph builder for ForgeAS (milestone M2).

Per ``new_enzyme_function_prediction/docs/forgeas_design.md`` §4.3, each
protein is converted into a residue-level graph used by the structure
branch of ForgeAS:

- **Nodes**: one per residue (``L`` nodes for a length-``L`` protein).
  Features are the concatenation of:

  - AA one-hot over the 20 canonical amino acids (20 dim)
  - BLOSUM62 row for that AA (20 dim)
  - 8-class DSSP secondary-structure one-hot (8 dim)

  Total node-feature dim: **48**.

- **Edges**: the union of three edge sets, deduplicated:

  1. **k-nearest neighbours** by Cα-Cα distance (``k = 16`` by default),
     computed only between residues with valid 3D coordinates.
  2. **Sequence-local edges** at ``±1, ±2, ±3`` (both directions).
  3. **Self-loops** on every residue.

- **Edge features**:

  - Cα-Cα distance encoded as a 16-bin RBF kernel (range 0–32 Å, bandwidth 2 Å)
  - Local-frame orientation as a 4-d unit quaternion expressing the
    rotation from residue-i's backbone frame (built from N, Cα, C) to
    residue-j's backbone frame
  - Sequence separation as a **long** index in ``[0, 64]`` ready to feed
    into a learnable ``nn.Embedding(65, 8)`` in the model (§4.3)

## Output format

The builder returns a :class:`ProteinGraph` dataclass containing plain
PyTorch tensors (not a ``torch_geometric.data.Data`` object). The
downstream GNN (M3) can construct PyG objects on the fly if needed; we
avoid the hard dependency here to match the existing EnzymeForge code
style, which uses plain adjacency/edge-index tensors throughout.

## NaN handling

Real PDB structures have unresolved residues. The builder treats any
residue whose N/Cα/C coordinates contain NaN as a "3D-invalid" node:

- It is still a node with valid sequence-derived features (AA, BLOSUM).
- It is excluded from k-NN edge computation (both as source and target).
- Sequence-local edges and self-loops involving it are still added.
- For such edges, the RBF features are all-zero and the orientation
  quaternion is the identity ``(1, 0, 0, 0)`` — the model can learn to
  ignore them or the downstream masking can do so.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import torch

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INDEX = {aa: i for i, aa in enumerate(AA_ALPHABET)}
NUM_AA = len(AA_ALPHABET)  # 20

DSSP_ALPHABET = "HBEGITS-"
DSSP_TO_INDEX = {c: i for i, c in enumerate(DSSP_ALPHABET)}
NUM_DSSP = len(DSSP_ALPHABET)  # 8

NUM_GEO_NODE_FEAT = 9  # 6 dihedral sin/cos (φ,ψ,ω) + 3 bond angles (N-CA-C, CA-C-N+, C-N+-CA+)
NODE_FEATURE_DIM = NUM_AA + NUM_AA + NUM_DSSP  # 20 + 20 + 8 = 48 (no geo)
NODE_FEATURE_DIM_GEO = NODE_FEATURE_DIM + NUM_GEO_NODE_FEAT  # 48 + 9 = 57 (with geo)

# Atom ordering in backbone_coords: [N, CA, C, O, R-group]
# Matches enzymeforge/utils/features_extractors.py: CA_ATOM_INDEX = 1
ATOM_N = 0
ATOM_CA = 1
ATOM_C = 2

DEFAULT_K_NEIGHBORS = 16
DEFAULT_SEQ_LOCAL_OFFSETS: tuple[int, ...] = (1, 2, 3)
DEFAULT_RBF_BINS = 16
DEFAULT_RBF_RANGE: tuple[float, float] = (0.0, 32.0)
DEFAULT_RBF_BANDWIDTH = 2.0
DEFAULT_MAX_SEQ_SEP = 32

_BLOSUM62_CACHE: Optional[torch.Tensor] = None


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass
class ProteinGraph:
    """Per-protein graph representation produced by :func:`build_protein_graph`.

    Attributes
    ----------
    node_features : Tensor
        ``[L, NODE_FEATURE_DIM]`` float. Concat of AA one-hot, BLOSUM62 row,
        and DSSP one-hot.
    edge_index : LongTensor
        ``[2, E]``. Row 0 = source residue indices, row 1 = target.
    edge_rbf : Tensor
        ``[E, num_rbf_bins]`` float. Distance RBF features (all zeros for
        edges where either endpoint has NaN 3D coordinates).
    edge_orient : Tensor
        ``[E, 4]`` float. Unit quaternion ``(w, x, y, z)`` expressing the
        relative rotation from the source residue's local frame to the
        target residue's local frame. Identity for degenerate/NaN edges.
    edge_seq_sep : LongTensor
        ``[E]`` long. Clamped, shifted sequence separation
        ``sign(j-i) * min(|j-i|, max_seq_sep) + max_seq_sep``, suitable
        for lookup in ``nn.Embedding(2*max_seq_sep + 1, D)``.
    num_nodes : int
        Number of residues ``L``.
    valid_mask_3d : Tensor
        ``[L]`` bool. True for residues whose backbone coords are finite.
        Useful downstream for masking and for diagnostic reporting.
    """

    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_rbf: torch.Tensor
    edge_orient: torch.Tensor
    edge_seq_sep: torch.Tensor
    num_nodes: int
    valid_mask_3d: torch.Tensor

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    def to(self, device: torch.device | str) -> ProteinGraph:
        return ProteinGraph(
            node_features=self.node_features.to(device),
            edge_index=self.edge_index.to(device),
            edge_rbf=self.edge_rbf.to(device),
            edge_orient=self.edge_orient.to(device),
            edge_seq_sep=self.edge_seq_sep.to(device),
            num_nodes=self.num_nodes,
            valid_mask_3d=self.valid_mask_3d.to(device),
        )


# ---------------------------------------------------------------------------
# Node features
# ---------------------------------------------------------------------------

def get_blosum62_matrix() -> torch.Tensor:
    """Return BLOSUM62 as a ``[20, 20]`` float tensor indexed by ``AA_ALPHABET``.

    Loaded once from Biopython and cached at module level. Raw integer
    substitution scores (range roughly -4 to +11) — we deliberately do
    not normalize, so downstream layers can learn their own scaling.
    """
    global _BLOSUM62_CACHE
    if _BLOSUM62_CACHE is not None:
        return _BLOSUM62_CACHE

    from Bio.Align import substitution_matrices

    matrix = substitution_matrices.load("BLOSUM62")
    rows = torch.zeros(NUM_AA, NUM_AA, dtype=torch.float32)
    for i, aa_i in enumerate(AA_ALPHABET):
        for j, aa_j in enumerate(AA_ALPHABET):
            rows[i, j] = float(matrix[aa_i][aa_j])
    _BLOSUM62_CACHE = rows
    return rows


def compute_aa_one_hot(sequence: str) -> torch.Tensor:
    """Return ``[L, 20]`` one-hot tensor over the 20 canonical amino acids.

    Non-standard residues (X, B, Z, U, O, ambiguous, gap) map to the
    all-zero row, following Squidly's treatment of rare residues.
    """
    length = len(sequence)
    out = torch.zeros(length, NUM_AA, dtype=torch.float32)
    for i, aa in enumerate(sequence):
        idx = AA_TO_INDEX.get(aa.upper())
        if idx is not None:
            out[i, idx] = 1.0
    return out


def compute_blosum62_features(sequence: str) -> torch.Tensor:
    """Return ``[L, 20]`` BLOSUM62 row per residue. Non-standard → zeros."""
    blosum = get_blosum62_matrix()
    length = len(sequence)
    out = torch.zeros(length, NUM_AA, dtype=torch.float32)
    for i, aa in enumerate(sequence):
        idx = AA_TO_INDEX.get(aa.upper())
        if idx is not None:
            out[i] = blosum[idx]
    return out


def compute_dssp_one_hot(dssp: Optional[str], length: int) -> torch.Tensor:
    """Return ``[L, 8]`` one-hot tensor of 8-class DSSP codes.

    Parameters
    ----------
    dssp : str or None
        DSSP string with 8 canonical codes: ``H`` (α-helix), ``B`` (β-bridge),
        ``E`` (β-strand), ``G`` (3₁₀-helix), ``I`` (π-helix), ``T`` (turn),
        ``S`` (bend), ``-`` (loop/coil). Spaces and ``C`` are mapped to
        ``-``. If ``None``, all rows are zero (the 9-th implicit "unknown"
        bucket).
    length : int
        Protein length. Must match ``len(dssp)`` when ``dssp`` is given.

    Raises
    ------
    ValueError
        If ``dssp`` is provided and its length does not match ``length``.
    """
    out = torch.zeros(length, NUM_DSSP, dtype=torch.float32)
    if dssp is None:
        return out
    if len(dssp) != length:
        raise ValueError(
            f"DSSP string length {len(dssp)} does not match sequence length {length}"
        )
    for i, code in enumerate(dssp):
        if code in (" ", "C"):
            code = "-"
        idx = DSSP_TO_INDEX.get(code)
        if idx is not None:
            out[i, idx] = 1.0
    return out


def compute_geometric_node_features(backbone_coords: torch.Tensor) -> torch.Tensor:
    """Return ``[L, 9]`` geometric node features from backbone coordinates.

    GraphEC-inspired per-residue geometric descriptors:
    - Dihedral angles φ, ψ, ω as sin/cos pairs (6 dims)
    - Bond angles N-CA-C, CA-C-N(i+1), C(i-1)-N-CA (3 dims, cosine)

    For boundary residues (first/last) and invalid coords, features are zero.
    """
    L = backbone_coords.shape[0]
    feats = torch.zeros(L, NUM_GEO_NODE_FEAT, dtype=torch.float32)

    N = backbone_coords[:, ATOM_N, :]   # [L, 3]
    CA = backbone_coords[:, ATOM_CA, :]  # [L, 3]
    C = backbone_coords[:, ATOM_C, :]   # [L, 3]

    def _dihedral(p0, p1, p2, p3):
        """Compute dihedral angle between 4 points."""
        b1 = p1 - p0
        b2 = p2 - p1
        b3 = p3 - p2
        n1 = torch.cross(b1, b2, dim=-1)
        n2 = torch.cross(b2, b3, dim=-1)
        n1 = n1 / (n1.norm(dim=-1, keepdim=True) + 1e-8)
        n2 = n2 / (n2.norm(dim=-1, keepdim=True) + 1e-8)
        cos_angle = (n1 * n2).sum(dim=-1).clamp(-1, 1)
        b2_norm = b2 / (b2.norm(dim=-1, keepdim=True) + 1e-8)
        sin_angle = (torch.cross(n1, n2, dim=-1) * b2_norm).sum(dim=-1)
        return sin_angle, cos_angle

    def _bond_angle(p0, p1, p2):
        """Compute bond angle at p1."""
        v1 = p0 - p1
        v2 = p2 - p1
        v1 = v1 / (v1.norm(dim=-1, keepdim=True) + 1e-8)
        v2 = v2 / (v2.norm(dim=-1, keepdim=True) + 1e-8)
        return (v1 * v2).sum(dim=-1).clamp(-1, 1)

    valid = torch.isfinite(CA).all(dim=-1) & torch.isfinite(N).all(dim=-1) & torch.isfinite(C).all(dim=-1)

    for i in range(L):
        if not valid[i]:
            continue
        # Phi: C(i-1)-N(i)-CA(i)-C(i)
        if i > 0 and valid[i - 1]:
            s, c = _dihedral(C[i - 1].unsqueeze(0), N[i].unsqueeze(0),
                             CA[i].unsqueeze(0), C[i].unsqueeze(0))
            feats[i, 0] = s.item()
            feats[i, 1] = c.item()
        # Psi: N(i)-CA(i)-C(i)-N(i+1)
        if i < L - 1 and valid[i + 1]:
            s, c = _dihedral(N[i].unsqueeze(0), CA[i].unsqueeze(0),
                             C[i].unsqueeze(0), N[i + 1].unsqueeze(0))
            feats[i, 2] = s.item()
            feats[i, 3] = c.item()
        # Omega: CA(i)-C(i)-N(i+1)-CA(i+1)
        if i < L - 1 and valid[i + 1]:
            s, c = _dihedral(CA[i].unsqueeze(0), C[i].unsqueeze(0),
                             N[i + 1].unsqueeze(0), CA[i + 1].unsqueeze(0))
            feats[i, 4] = s.item()
            feats[i, 5] = c.item()
        # Bond angle N-CA-C
        feats[i, 6] = _bond_angle(N[i].unsqueeze(0), CA[i].unsqueeze(0),
                                  C[i].unsqueeze(0)).item()
        # Bond angle CA-C-N(i+1)
        if i < L - 1 and valid[i + 1]:
            feats[i, 7] = _bond_angle(CA[i].unsqueeze(0), C[i].unsqueeze(0),
                                      N[i + 1].unsqueeze(0)).item()
        # Bond angle C(i-1)-N-CA
        if i > 0 and valid[i - 1]:
            feats[i, 8] = _bond_angle(C[i - 1].unsqueeze(0), N[i].unsqueeze(0),
                                      CA[i].unsqueeze(0)).item()

    return feats


def compute_node_features(
    sequence: str,
    dssp: Optional[str] = None,
    backbone_coords: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return ``[L, D]`` node-feature tensor for a protein.

    Concatenation of :func:`compute_aa_one_hot`,
    :func:`compute_blosum62_features`, :func:`compute_dssp_one_hot`,
    and optionally :func:`compute_geometric_node_features` (when
    ``backbone_coords`` is provided).

    Returns ``[L, 48]`` without geometry or ``[L, 57]`` with geometry.
    """
    length = len(sequence)
    aa = compute_aa_one_hot(sequence)
    blosum = compute_blosum62_features(sequence)
    dssp_oh = compute_dssp_one_hot(dssp, length)
    parts = [aa, blosum, dssp_oh]
    if backbone_coords is not None:
        geo = compute_geometric_node_features(backbone_coords)
        parts.append(geo)
    return torch.cat(parts, dim=-1)


# ---------------------------------------------------------------------------
# Edge construction
# ---------------------------------------------------------------------------

def _valid_ca_mask(backbone_coords: torch.Tensor) -> torch.Tensor:
    """Return ``[L]`` bool mask: True if N, Cα, C are all finite."""
    core = backbone_coords[:, [ATOM_N, ATOM_CA, ATOM_C], :]  # [L, 3, 3]
    return torch.isfinite(core).all(dim=(-1, -2))


def compute_knn_edges(
    ca_coords: torch.Tensor,
    k: int,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Return k-nearest-neighbour edges by Cα-Cα distance.

    Parameters
    ----------
    ca_coords : Tensor
        ``[L, 3]`` Cα coordinates. Rows with NaN are handled via ``valid_mask``.
    k : int
        Number of neighbours per source residue (excluding self).
    valid_mask : Tensor
        ``[L]`` bool. Only residues marked ``True`` appear as edge source
        or target; an invalid source contributes zero edges.

    Returns
    -------
    LongTensor ``[2, E]``. Edges are directed: for each valid source,
    we emit its ``k`` nearest valid targets.
    """
    length = ca_coords.shape[0]
    if length == 0 or k <= 0:
        return torch.zeros(2, 0, dtype=torch.long)

    # Replace NaN with sentinel so cdist returns finite values we can mask.
    safe_coords = torch.where(
        valid_mask.unsqueeze(-1),
        ca_coords,
        torch.full_like(ca_coords, 1e9),
    )
    dist = torch.cdist(safe_coords, safe_coords)  # [L, L]

    # Exclude self from top-k neighbours.
    dist.fill_diagonal_(float("inf"))
    # Invalid targets get infinity so they never appear in top-k.
    invalid_col = (~valid_mask).unsqueeze(0).expand(length, length)
    dist = dist.masked_fill(invalid_col, float("inf"))
    # Invalid sources also get infinity in their row so they emit no edges.
    invalid_row = (~valid_mask).unsqueeze(-1).expand(length, length)
    dist = dist.masked_fill(invalid_row, float("inf"))

    k_actual = min(k, length)
    values, indices = torch.topk(dist, k=k_actual, dim=-1, largest=False)

    source = torch.arange(length, dtype=torch.long).unsqueeze(-1).expand(-1, k_actual)
    edge_index = torch.stack([source.reshape(-1), indices.reshape(-1)], dim=0)

    # Drop edges whose distance is infinite (invalid pairs).
    finite = torch.isfinite(values.reshape(-1))
    edge_index = edge_index[:, finite]
    return edge_index


def compute_sequence_local_edges(
    length: int, offsets: Iterable[int] = DEFAULT_SEQ_LOCAL_OFFSETS
) -> torch.Tensor:
    """Return edges ``(i, i±off)`` for every ``off`` in ``offsets``.

    Emits each pair in both directions. Does not depend on 3D coordinates.
    """
    if length == 0:
        return torch.zeros(2, 0, dtype=torch.long)

    pieces: list[torch.Tensor] = []
    for off in offsets:
        if off <= 0 or off >= length:
            continue
        src = torch.arange(length - off, dtype=torch.long)
        tgt = src + off
        pieces.append(torch.stack([src, tgt], dim=0))
        pieces.append(torch.stack([tgt, src], dim=0))

    if not pieces:
        return torch.zeros(2, 0, dtype=torch.long)
    return torch.cat(pieces, dim=-1)


def compute_self_loop_edges(length: int) -> torch.Tensor:
    """Return self-loop edges ``(i, i)`` for every residue."""
    idx = torch.arange(length, dtype=torch.long)
    return torch.stack([idx, idx], dim=0)


def merge_edges(length: int, *edge_indices: torch.Tensor) -> torch.Tensor:
    """Concatenate and deduplicate edge indices into a single sorted set.

    Sorting by encoded key ``src * length + tgt`` gives a deterministic
    order that is reproducible across runs and platforms.
    """
    if not edge_indices:
        return torch.zeros(2, 0, dtype=torch.long)
    combined = torch.cat(edge_indices, dim=-1)
    if combined.numel() == 0:
        return torch.zeros(2, 0, dtype=torch.long)

    keys = combined[0] * length + combined[1]
    unique_keys = torch.unique(keys, sorted=True)
    srcs = torch.div(unique_keys, length, rounding_mode="floor")
    tgts = unique_keys % length
    return torch.stack([srcs, tgts], dim=0).to(torch.long)


# ---------------------------------------------------------------------------
# Edge features — RBF distance
# ---------------------------------------------------------------------------

def compute_edge_rbf(
    distances: torch.Tensor,
    num_bins: int = DEFAULT_RBF_BINS,
    dist_range: tuple[float, float] = DEFAULT_RBF_RANGE,
    bandwidth: float = DEFAULT_RBF_BANDWIDTH,
) -> torch.Tensor:
    """Encode scalar distances as a Gaussian RBF kernel.

    Parameters
    ----------
    distances : Tensor ``[E]``
    num_bins : int
        Number of evenly-spaced RBF centres.
    dist_range : tuple (min, max)
        Range of centre positions in Å.
    bandwidth : float
        Gaussian width in Å.

    Returns
    -------
    Tensor ``[E, num_bins]``.
    """
    centres = torch.linspace(dist_range[0], dist_range[1], num_bins)
    diff = distances.unsqueeze(-1) - centres
    return torch.exp(-((diff / bandwidth) ** 2))


# ---------------------------------------------------------------------------
# Edge features — local frames & quaternions
# ---------------------------------------------------------------------------

def compute_local_frames(backbone_coords: torch.Tensor) -> torch.Tensor:
    """Build a per-residue orthonormal local frame from N, Cα, C.

    Returns ``[L, 3, 3]`` rotation matrices. Residues with NaN coordinates
    or degenerate (collinear) geometry fall back to the identity matrix —
    callers should check ``valid_mask_3d`` if they need to know which
    residues are fallbacks.
    """
    length = backbone_coords.shape[0]
    identity = torch.eye(3, dtype=backbone_coords.dtype).expand(length, 3, 3).clone()

    n = backbone_coords[:, ATOM_N, :]
    ca = backbone_coords[:, ATOM_CA, :]
    c = backbone_coords[:, ATOM_C, :]

    valid = torch.isfinite(torch.stack([n, ca, c], dim=1)).all(dim=(-1, -2))  # [L]

    v1 = n - ca
    v2 = c - ca

    n1 = v1.norm(dim=-1, keepdim=True)
    b1 = v1 / (n1 + 1e-8)

    v2_proj = v2 - (v2 * b1).sum(dim=-1, keepdim=True) * b1
    n2 = v2_proj.norm(dim=-1, keepdim=True)
    b2 = v2_proj / (n2 + 1e-8)

    b3 = torch.cross(b1, b2, dim=-1)

    frames = torch.stack([b1, b2, b3], dim=-1)  # [L, 3, 3]

    # Degenerate rows (zero-length basis vectors, NaN inputs) → identity.
    bad_norm = (n1.squeeze(-1) < 1e-6) | (n2.squeeze(-1) < 1e-6)
    not_finite = ~torch.isfinite(frames).all(dim=(-1, -2))
    fallback = ~valid | bad_norm | not_finite
    frames = torch.where(fallback.view(-1, 1, 1), identity, frames)

    return frames


def rotation_matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices ``[..., 3, 3]`` to unit quaternions ``[..., 4]``.

    Output order is ``(w, x, y, z)``. The function handles the identity
    matrix and generic rotations; numerical precision degrades for
    rotations near 180°, which are vanishingly rare for valid backbone
    frames and are not a concern for ForgeAS.

    Identity matrix → ``(1, 0, 0, 0)``.
    """
    m00 = R[..., 0, 0]
    m01 = R[..., 0, 1]
    m02 = R[..., 0, 2]
    m10 = R[..., 1, 0]
    m11 = R[..., 1, 1]
    m12 = R[..., 1, 2]
    m20 = R[..., 2, 0]
    m21 = R[..., 2, 1]
    m22 = R[..., 2, 2]

    trace = m00 + m11 + m22
    w = 0.5 * torch.sqrt(torch.clamp(1.0 + trace, min=1e-6))
    # Protect against division by a very small w by clamping separately;
    # the final L2 normalization fixes any small residual error.
    safe_w = w.clamp(min=1e-3)
    inv_4w = 1.0 / (4.0 * safe_w)
    x = (m21 - m12) * inv_4w
    y = (m02 - m20) * inv_4w
    z = (m10 - m01) * inv_4w

    q = torch.stack([w, x, y, z], dim=-1)
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return q


def compute_edge_quaternions(
    frames: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """Return per-edge quaternions for the rotation from source frame to target.

    For edge ``(i, j)`` we compute ``R_rel = R_j @ R_i.T`` and convert to
    a unit quaternion. Self-loops (``i == j``) yield identity rotations,
    hence ``(1, 0, 0, 0)``.
    """
    src_frames = frames[edge_index[0]]  # [E, 3, 3]
    tgt_frames = frames[edge_index[1]]  # [E, 3, 3]
    r_rel = torch.matmul(tgt_frames, src_frames.transpose(-1, -2))
    return rotation_matrix_to_quaternion(r_rel)


# ---------------------------------------------------------------------------
# Edge features — sequence separation (for embedding lookup)
# ---------------------------------------------------------------------------

def compute_edge_seq_separation(
    edge_index: torch.Tensor,
    max_sep: int = DEFAULT_MAX_SEQ_SEP,
) -> torch.Tensor:
    """Return per-edge sequence-separation **indices** for embedding lookup.

    Raw: ``sign(j - i) * min(|j - i|, max_sep)`` (range ``[-max_sep, max_sep]``).
    Shifted: ``raw + max_sep`` (range ``[0, 2 * max_sep]``).

    The shift makes the output a valid long index into a learnable
    ``nn.Embedding(2 * max_sep + 1, D)`` inside the model (§4.3).
    """
    diff = edge_index[1].to(torch.long) - edge_index[0].to(torch.long)
    clamped = diff.clamp(min=-max_sep, max=max_sep)
    return (clamped + max_sep).to(torch.long)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_protein_graph(
    sequence: str,
    backbone_coords: torch.Tensor,
    *,
    dssp_string: Optional[str] = None,
    k_neighbors: int = DEFAULT_K_NEIGHBORS,
    seq_local_offsets: Iterable[int] = DEFAULT_SEQ_LOCAL_OFFSETS,
    rbf_bins: int = DEFAULT_RBF_BINS,
    rbf_range: tuple[float, float] = DEFAULT_RBF_RANGE,
    rbf_bandwidth: float = DEFAULT_RBF_BANDWIDTH,
    max_seq_sep: int = DEFAULT_MAX_SEQ_SEP,
    use_geometric_features: bool = False,
) -> ProteinGraph:
    """Construct a :class:`ProteinGraph` for a single protein.

    Parameters
    ----------
    sequence : str
        Amino-acid sequence (length ``L``).
    backbone_coords : Tensor
        ``[L, 5, 3]`` backbone atom coordinates. Atom order is
        ``(N, CA, C, O, R-group)`` to match the existing enzymeforge
        feature extractors.
    dssp_string : str or None
        Optional DSSP 8-class secondary structure string of length ``L``.
        When ``None``, DSSP one-hot is all zeros for every residue.
    k_neighbors : int
        ``k`` for the k-NN edge component. Default 16 (§4.3).
    seq_local_offsets : iterable of int
        Sequence-local offsets (default ``(1, 2, 3)``).
    rbf_bins, rbf_range, rbf_bandwidth, max_seq_sep : see defaults in the
        module-level constants and in §4.3 of the design doc.

    Returns
    -------
    :class:`ProteinGraph`
    """
    length = len(sequence)
    if backbone_coords.ndim != 3 or backbone_coords.shape != (length, 5, 3):
        raise ValueError(
            f"backbone_coords must have shape [L={length}, 5, 3]; "
            f"got {tuple(backbone_coords.shape)}"
        )
    if not torch.is_tensor(backbone_coords):
        raise TypeError("backbone_coords must be a torch.Tensor")

    node_features = compute_node_features(
        sequence, dssp_string,
        backbone_coords=backbone_coords if use_geometric_features else None,
    )
    valid_mask_3d = _valid_ca_mask(backbone_coords)

    ca_coords = backbone_coords[:, ATOM_CA, :]

    # Build the three edge components.
    knn = compute_knn_edges(ca_coords, k=k_neighbors, valid_mask=valid_mask_3d)
    seqlocal = compute_sequence_local_edges(length, offsets=seq_local_offsets)
    selfloops = compute_self_loop_edges(length)

    # Deduplicate into the final edge_index.
    edge_index = merge_edges(length, knn, seqlocal, selfloops)

    # Compute edge features. For edges involving invalid 3D residues we
    # want zero RBF + identity quaternion; achieve this by (a) using NaN-
    # safe distances in compute_edge_rbf (set distance to infinity so the
    # RBF becomes ~0) and (b) using compute_local_frames which already
    # returns identity for invalid residues.
    src = edge_index[0]
    tgt = edge_index[1]

    ca_src = ca_coords[src]
    ca_tgt = ca_coords[tgt]
    raw_dist = (ca_tgt - ca_src).norm(dim=-1)

    # For NaN-involved edges raw_dist is NaN; replace with a large value
    # so the RBF kernel evaluates to ~0 for every bin.
    edge_valid_3d = valid_mask_3d[src] & valid_mask_3d[tgt]
    safe_dist = torch.where(edge_valid_3d, raw_dist, torch.full_like(raw_dist, 1e9))
    edge_rbf = compute_edge_rbf(
        safe_dist,
        num_bins=rbf_bins,
        dist_range=rbf_range,
        bandwidth=rbf_bandwidth,
    )

    frames = compute_local_frames(backbone_coords)
    edge_orient = compute_edge_quaternions(frames, edge_index)

    edge_seq_sep = compute_edge_seq_separation(edge_index, max_sep=max_seq_sep)

    return ProteinGraph(
        node_features=node_features,
        edge_index=edge_index.to(torch.long),
        edge_rbf=edge_rbf,
        edge_orient=edge_orient,
        edge_seq_sep=edge_seq_sep,
        num_nodes=length,
        valid_mask_3d=valid_mask_3d,
    )
