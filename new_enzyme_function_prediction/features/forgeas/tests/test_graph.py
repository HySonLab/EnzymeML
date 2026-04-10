"""Tests for ForgeAS milestone M2 — residue graph builder.

Covers node features, edge construction, edge features, NaN handling,
and the full ``build_protein_graph`` pipeline. All tests run on tiny
synthetic proteins (L ≤ 20) so the whole suite finishes in well under
a second on CPU.
"""
from __future__ import annotations

import math

import pytest
import torch

from new_enzyme_function_prediction.features.forgeas.graph import (
    AA_ALPHABET,
    DEFAULT_K_NEIGHBORS,
    DEFAULT_MAX_SEQ_SEP,
    DSSP_ALPHABET,
    NODE_FEATURE_DIM,
    NUM_AA,
    NUM_DSSP,
    ProteinGraph,
    build_protein_graph,
    compute_aa_one_hot,
    compute_blosum62_features,
    compute_dssp_one_hot,
    compute_edge_quaternions,
    compute_edge_rbf,
    compute_edge_seq_separation,
    compute_knn_edges,
    compute_local_frames,
    compute_node_features,
    compute_self_loop_edges,
    compute_sequence_local_edges,
    get_blosum62_matrix,
    merge_edges,
    rotation_matrix_to_quaternion,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_linear_backbone(length: int, spacing: float = 3.8) -> torch.Tensor:
    """A length-L backbone along the x-axis, CA spaced at ``spacing`` Å.

    Atoms in order (N, CA, C, O, R-group) with plausible relative offsets.
    Produces a valid local frame at every residue (non-degenerate).
    """
    coords = torch.zeros(length, 5, 3)
    for i in range(length):
        ca = torch.tensor([i * spacing, 0.0, 0.0])
        # N slightly behind CA, C slightly ahead in y to break collinearity.
        coords[i, 0] = ca + torch.tensor([-1.46, 0.0, 0.0])      # N
        coords[i, 1] = ca                                         # CA
        coords[i, 2] = ca + torch.tensor([0.55, 1.40, 0.0])       # C
        coords[i, 3] = ca + torch.tensor([1.75, 1.40, 0.2])       # O
        coords[i, 4] = ca + torch.tensor([0.0, -1.5, 0.0])        # R-group
    return coords


# ---------------------------------------------------------------------------
# Constants sanity
# ---------------------------------------------------------------------------

class TestConstants:
    def test_aa_alphabet_is_canonical_20(self):
        assert len(AA_ALPHABET) == 20
        assert NUM_AA == 20
        assert set(AA_ALPHABET) == set("ACDEFGHIKLMNPQRSTVWY")

    def test_dssp_alphabet_is_8_classes(self):
        assert len(DSSP_ALPHABET) == 8
        assert NUM_DSSP == 8
        assert set(DSSP_ALPHABET) == set("HBEGITS-")

    def test_node_feature_dim_matches_design(self):
        """§4.3 specifies 20 + 20 + 8 = 48-dim node features."""
        assert NODE_FEATURE_DIM == 48


# ---------------------------------------------------------------------------
# Node features — AA one-hot
# ---------------------------------------------------------------------------

class TestAaOneHot:
    def test_shape_and_dtype(self):
        oh = compute_aa_one_hot("ACDEFG")
        assert oh.shape == (6, 20)
        assert oh.dtype == torch.float32

    def test_correct_positions(self):
        """Each canonical AA lights up its index."""
        oh = compute_aa_one_hot(AA_ALPHABET)
        assert torch.equal(oh, torch.eye(20))

    def test_unknown_residue_is_zero_row(self):
        """X, B, Z, U map to all-zero rows."""
        oh = compute_aa_one_hot("AXBZU")
        assert oh[0, 0] == 1.0  # A
        for i in range(1, 5):
            assert oh[i].sum() == 0.0

    def test_case_insensitive(self):
        oh_upper = compute_aa_one_hot("ACDE")
        oh_lower = compute_aa_one_hot("acde")
        assert torch.equal(oh_upper, oh_lower)


# ---------------------------------------------------------------------------
# Node features — BLOSUM62
# ---------------------------------------------------------------------------

class TestBlosum62:
    def test_matrix_shape(self):
        m = get_blosum62_matrix()
        assert m.shape == (20, 20)
        assert m.dtype == torch.float32

    def test_self_similarity_is_positive(self):
        """Every AA has a positive BLOSUM62 diagonal (self-identity score)."""
        m = get_blosum62_matrix()
        for i in range(20):
            assert m[i, i] > 0

    def test_symmetric(self):
        m = get_blosum62_matrix()
        assert torch.allclose(m, m.T)

    def test_known_values(self):
        """Spot-check a few well-known BLOSUM62 values."""
        m = get_blosum62_matrix()
        a_idx = AA_ALPHABET.index("A")
        w_idx = AA_ALPHABET.index("W")
        c_idx = AA_ALPHABET.index("C")
        assert m[a_idx, a_idx].item() == 4.0
        assert m[w_idx, w_idx].item() == 11.0
        assert m[c_idx, c_idx].item() == 9.0

    def test_features_match_row_lookup(self):
        """compute_blosum62_features returns the matrix row for each AA."""
        seq = "ACW"
        feats = compute_blosum62_features(seq)
        m = get_blosum62_matrix()
        for i, aa in enumerate(seq):
            assert torch.equal(feats[i], m[AA_ALPHABET.index(aa)])

    def test_unknown_residue_gets_zero_row(self):
        feats = compute_blosum62_features("AXA")
        assert feats[1].sum() == 0.0


# ---------------------------------------------------------------------------
# Node features — DSSP
# ---------------------------------------------------------------------------

class TestDsspOneHot:
    def test_shape_when_provided(self):
        oh = compute_dssp_one_hot("HHEELL--", length=8)
        assert oh.shape == (8, 8)

    def test_none_returns_zeros(self):
        oh = compute_dssp_one_hot(None, length=5)
        assert oh.shape == (5, 8)
        assert oh.sum() == 0

    def test_correct_column(self):
        """Each DSSP letter lights up its column."""
        oh = compute_dssp_one_hot(DSSP_ALPHABET, length=8)
        assert torch.equal(oh, torch.eye(8))

    def test_space_maps_to_coil(self):
        """Space and 'C' both map to '-'."""
        oh_space = compute_dssp_one_hot(" ", length=1)
        oh_dash = compute_dssp_one_hot("-", length=1)
        oh_c = compute_dssp_one_hot("C", length=1)
        assert torch.equal(oh_space, oh_dash)
        assert torch.equal(oh_c, oh_dash)

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="DSSP string length"):
            compute_dssp_one_hot("HH", length=5)


# ---------------------------------------------------------------------------
# Node features — composition
# ---------------------------------------------------------------------------

class TestNodeFeatures:
    def test_shape_and_composition(self):
        feats = compute_node_features("ACDE", dssp="HHEE")
        assert feats.shape == (4, NODE_FEATURE_DIM)
        # First 20 columns = one-hot, next 20 = blosum, last 8 = dssp.
        assert feats[:, :20].sum() == 4  # four one-hots
        assert feats[0, 20 + AA_ALPHABET.index("A")] == get_blosum62_matrix()[0, 0]
        assert feats[0, 40 + DSSP_ALPHABET.index("H")] == 1.0

    def test_dssp_optional(self):
        feats = compute_node_features("ACDE", dssp=None)
        assert feats.shape == (4, NODE_FEATURE_DIM)
        assert feats[:, 40:].sum() == 0  # all DSSP columns zero


# ---------------------------------------------------------------------------
# Edge construction — k-NN
# ---------------------------------------------------------------------------

class TestKnnEdges:
    def test_linear_chain_nearest_are_neighbours(self):
        """On a line of CAs, the 2 nearest to residue i are i-1 and i+1."""
        ca = torch.tensor([[float(i), 0.0, 0.0] for i in range(10)])
        mask = torch.ones(10, dtype=torch.bool)
        edges = compute_knn_edges(ca, k=2, valid_mask=mask)
        # Residue 5's neighbours should be {4, 6}.
        neighbours_of_5 = edges[1, edges[0] == 5].tolist()
        assert set(neighbours_of_5) == {4, 6}

    def test_no_self_in_knn(self):
        ca = torch.randn(20, 3)
        mask = torch.ones(20, dtype=torch.bool)
        edges = compute_knn_edges(ca, k=5, valid_mask=mask)
        assert (edges[0] != edges[1]).all(), "k-NN must exclude self edges"

    def test_invalid_source_contributes_no_edges(self):
        """A residue with invalid mask is never a k-NN source."""
        ca = torch.randn(10, 3)
        mask = torch.ones(10, dtype=torch.bool)
        mask[3] = False
        edges = compute_knn_edges(ca, k=4, valid_mask=mask)
        assert (edges[0] != 3).all()

    def test_invalid_target_is_excluded(self):
        """An invalid residue is never chosen as a k-NN target."""
        ca = torch.randn(10, 3)
        mask = torch.ones(10, dtype=torch.bool)
        mask[7] = False
        edges = compute_knn_edges(ca, k=4, valid_mask=mask)
        assert (edges[1] != 7).all()

    def test_k_larger_than_length_returns_all_pairs(self):
        """If k >= L-1, every ordered pair of distinct residues is emitted."""
        ca = torch.randn(4, 3)
        mask = torch.ones(4, dtype=torch.bool)
        edges = compute_knn_edges(ca, k=10, valid_mask=mask)
        # 4 sources × 3 targets each = 12 edges
        assert edges.shape[1] == 12
        assert (edges[0] != edges[1]).all()

    def test_empty_input(self):
        edges = compute_knn_edges(torch.zeros(0, 3), k=5, valid_mask=torch.zeros(0, dtype=torch.bool))
        assert edges.shape == (2, 0)


# ---------------------------------------------------------------------------
# Edge construction — sequence-local + self-loops + merge
# ---------------------------------------------------------------------------

class TestSequenceLocalEdges:
    def test_bidirectional_for_each_offset(self):
        edges = compute_sequence_local_edges(length=5, offsets=(1,))
        # L=5 with offset 1: pairs (0,1), (1,2), (2,3), (3,4) × 2 = 8 edges.
        assert edges.shape[1] == 8
        pairs = set(zip(edges[0].tolist(), edges[1].tolist()))
        expected = set()
        for i in range(4):
            expected.add((i, i + 1))
            expected.add((i + 1, i))
        assert pairs == expected

    def test_multiple_offsets(self):
        edges = compute_sequence_local_edges(length=6, offsets=(1, 2, 3))
        # Offset 1: (6-1)*2 = 10 edges
        # Offset 2: (6-2)*2 = 8 edges
        # Offset 3: (6-3)*2 = 6 edges
        # Total: 24
        assert edges.shape[1] == 24

    def test_offset_larger_than_length_is_ignored(self):
        edges = compute_sequence_local_edges(length=3, offsets=(1, 5))
        # Only offset 1 contributes: 2*2 = 4 edges
        assert edges.shape[1] == 4

    def test_empty_length_returns_empty(self):
        edges = compute_sequence_local_edges(length=0)
        assert edges.shape == (2, 0)


class TestSelfLoopEdges:
    def test_one_loop_per_residue(self):
        edges = compute_self_loop_edges(7)
        assert edges.shape == (2, 7)
        assert (edges[0] == edges[1]).all()
        assert edges[0].tolist() == list(range(7))


class TestMergeEdges:
    def test_deduplicates(self):
        a = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        b = torch.tensor([[1, 0], [2, 1]], dtype=torch.long)  # (1,2) is duplicate of a's
        merged = merge_edges(10, a, b)
        # Unique pairs: (0,1), (1,2), (2,3), (0,1) is dup → 4 unique? Wait: b has (1,2) and (0,1)
        # Unique: (0,1), (1,2), (2,3). merged should have 3 edges.
        assert merged.shape[1] == 3
        pairs = set(zip(merged[0].tolist(), merged[1].tolist()))
        assert pairs == {(0, 1), (1, 2), (2, 3)}

    def test_sorted_output(self):
        """Output is sorted by (src, tgt) for determinism."""
        a = torch.tensor([[3, 0, 1], [0, 1, 3]], dtype=torch.long)
        merged = merge_edges(10, a)
        # Expected order: (0,1) < (1,3) < (3,0)
        keys = merged[0] * 10 + merged[1]
        assert torch.equal(keys, keys.sort().values)

    def test_empty_input(self):
        merged = merge_edges(10)
        assert merged.shape == (2, 0)


# ---------------------------------------------------------------------------
# Edge features — RBF
# ---------------------------------------------------------------------------

class TestRbf:
    def test_shape(self):
        d = torch.tensor([1.0, 5.0, 10.0])
        rbf = compute_edge_rbf(d, num_bins=16)
        assert rbf.shape == (3, 16)

    def test_zero_distance_peaks_at_first_bin(self):
        d = torch.tensor([0.0])
        rbf = compute_edge_rbf(d, num_bins=16, dist_range=(0.0, 32.0), bandwidth=2.0)
        assert torch.argmax(rbf[0]) == 0
        assert rbf[0, 0].item() == pytest.approx(1.0, abs=1e-6)

    def test_max_distance_peaks_at_last_bin(self):
        d = torch.tensor([32.0])
        rbf = compute_edge_rbf(d, num_bins=16, dist_range=(0.0, 32.0), bandwidth=2.0)
        assert torch.argmax(rbf[0]) == 15

    def test_huge_distance_is_near_zero(self):
        """NaN-involved edges get distance 1e9 → RBF should be essentially zero."""
        d = torch.tensor([1e9])
        rbf = compute_edge_rbf(d, num_bins=16)
        assert rbf.max().item() < 1e-30


# ---------------------------------------------------------------------------
# Local frames
# ---------------------------------------------------------------------------

class TestLocalFrames:
    def test_shape(self):
        coords = _make_linear_backbone(5)
        frames = compute_local_frames(coords)
        assert frames.shape == (5, 3, 3)

    def test_orthonormal(self):
        """Each frame is an orthonormal matrix (rotation)."""
        coords = _make_linear_backbone(6)
        frames = compute_local_frames(coords)
        for i in range(6):
            product = frames[i] @ frames[i].T
            assert torch.allclose(product, torch.eye(3), atol=1e-5)

    def test_nan_falls_back_to_identity(self):
        coords = _make_linear_backbone(5)
        coords[2] = float("nan")  # break residue 2
        frames = compute_local_frames(coords)
        assert torch.allclose(frames[2], torch.eye(3))

    def test_degenerate_geometry_falls_back_to_identity(self):
        """Three collinear backbone atoms → degenerate frame → identity."""
        coords = _make_linear_backbone(3)
        # Force residue 1's N, CA, C to be collinear along x.
        coords[1, 0] = torch.tensor([0.0, 0.0, 0.0])  # N
        coords[1, 1] = torch.tensor([1.0, 0.0, 0.0])  # CA
        coords[1, 2] = torch.tensor([2.0, 0.0, 0.0])  # C
        frames = compute_local_frames(coords)
        assert torch.allclose(frames[1], torch.eye(3), atol=1e-4)


# ---------------------------------------------------------------------------
# Quaternions
# ---------------------------------------------------------------------------

class TestRotationMatrixToQuaternion:
    def test_identity_matrix(self):
        R = torch.eye(3)
        q = rotation_matrix_to_quaternion(R)
        assert q.shape == (4,)
        assert torch.allclose(q, torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-5)

    def test_unit_norm(self):
        """Random valid rotations produce unit quaternions."""
        torch.manual_seed(0)
        for _ in range(5):
            # Random rotation via QR decomposition of a random matrix.
            R, _ = torch.linalg.qr(torch.randn(3, 3))
            if torch.det(R) < 0:
                R[:, 0] *= -1  # flip to positive determinant
            q = rotation_matrix_to_quaternion(R)
            assert q.shape == (4,)
            assert q.norm().item() == pytest.approx(1.0, abs=1e-4)

    def test_batched(self):
        """Works on leading batch dimensions."""
        R = torch.eye(3).expand(3, 5, 3, 3)
        q = rotation_matrix_to_quaternion(R)
        assert q.shape == (3, 5, 4)
        expected = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(3, 5, 4)
        assert torch.allclose(q, expected, atol=1e-5)

    def test_90_degree_rotation_about_z(self):
        """R = [[0,-1,0],[1,0,0],[0,0,1]] → q = (cos45°, 0, 0, sin45°)."""
        R = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        q = rotation_matrix_to_quaternion(R)
        cos45 = math.cos(math.pi / 4)
        sin45 = math.sin(math.pi / 4)
        expected = torch.tensor([cos45, 0.0, 0.0, sin45])
        assert torch.allclose(q, expected, atol=1e-5)


class TestEdgeQuaternions:
    def test_self_loop_is_identity_quaternion(self):
        """Self-loops → src frame = tgt frame → identity rotation."""
        coords = _make_linear_backbone(5)
        frames = compute_local_frames(coords)
        edge_index = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.long)
        q = compute_edge_quaternions(frames, edge_index)
        assert q.shape == (3, 4)
        expected = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(3, 4)
        assert torch.allclose(q, expected, atol=1e-5)

    def test_output_unit_norm(self):
        coords = _make_linear_backbone(8)
        frames = compute_local_frames(coords)
        edge_index = torch.tensor(
            [[0, 1, 2, 3, 4, 5], [2, 4, 1, 6, 7, 0]], dtype=torch.long
        )
        q = compute_edge_quaternions(frames, edge_index)
        norms = q.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


# ---------------------------------------------------------------------------
# Sequence separation
# ---------------------------------------------------------------------------

class TestSequenceSeparation:
    def test_basic_values(self):
        edge_index = torch.tensor([[0, 5, 3], [1, 2, 3]], dtype=torch.long)
        sep = compute_edge_seq_separation(edge_index, max_sep=32)
        # raw: 1-0=1, 2-5=-3, 3-3=0 → shifted: 33, 29, 32
        expected = torch.tensor([33, 29, 32], dtype=torch.long)
        assert torch.equal(sep, expected)

    def test_clamping_at_max(self):
        edge_index = torch.tensor([[0, 0], [100, 5]], dtype=torch.long)
        sep = compute_edge_seq_separation(edge_index, max_sep=32)
        # raw: 100-0 clamped to 32 → shifted 64; 5-0=5 → 37
        assert sep[0].item() == 64
        assert sep[1].item() == 37

    def test_output_range(self):
        """Every output is a valid index into nn.Embedding(2*max_sep + 1)."""
        edge_index = torch.tensor(
            [[0, 50, 5, 20, 99], [1, 0, 8, 25, 50]], dtype=torch.long
        )
        sep = compute_edge_seq_separation(edge_index, max_sep=32)
        assert (sep >= 0).all()
        assert (sep <= 64).all()


# ---------------------------------------------------------------------------
# End-to-end build_protein_graph
# ---------------------------------------------------------------------------

class TestBuildProteinGraph:
    def test_end_to_end_shapes(self):
        seq = "ACDEFGHIKL"  # length 10
        coords = _make_linear_backbone(10)
        graph = build_protein_graph(seq, coords)

        assert graph.num_nodes == 10
        assert graph.node_features.shape == (10, NODE_FEATURE_DIM)
        assert graph.edge_index.shape[0] == 2
        assert graph.edge_index.dtype == torch.long
        assert graph.edge_rbf.shape[0] == graph.num_edges
        assert graph.edge_rbf.shape[1] == 16
        assert graph.edge_orient.shape == (graph.num_edges, 4)
        assert graph.edge_seq_sep.shape == (graph.num_edges,)
        assert graph.edge_seq_sep.dtype == torch.long

    def test_has_self_loops(self):
        seq = "A" * 8
        coords = _make_linear_backbone(8)
        graph = build_protein_graph(seq, coords)
        self_loops = (graph.edge_index[0] == graph.edge_index[1]).sum().item()
        assert self_loops == 8

    def test_has_sequence_local_edges(self):
        seq = "A" * 5
        coords = _make_linear_backbone(5)
        graph = build_protein_graph(seq, coords, seq_local_offsets=(1,))
        pairs = set(zip(graph.edge_index[0].tolist(), graph.edge_index[1].tolist()))
        for i in range(4):
            assert (i, i + 1) in pairs
            assert (i + 1, i) in pairs

    def test_validation_error_on_wrong_shape(self):
        coords = torch.randn(5, 4, 3)  # wrong atom count
        with pytest.raises(ValueError, match=r"\[L=5, 5, 3\]"):
            build_protein_graph("AAAAA", coords)

    def test_deterministic(self):
        """Same inputs → identical outputs."""
        seq = "ACDEFG"
        coords = _make_linear_backbone(6)
        g1 = build_protein_graph(seq, coords)
        g2 = build_protein_graph(seq, coords)
        assert torch.equal(g1.edge_index, g2.edge_index)
        assert torch.allclose(g1.edge_rbf, g2.edge_rbf)
        assert torch.allclose(g1.edge_orient, g2.edge_orient)
        assert torch.equal(g1.edge_seq_sep, g2.edge_seq_sep)

    def test_nan_residue_still_appears_as_node(self):
        """A NaN residue is excluded from k-NN but keeps its sequence edges and
        still has valid sequence-derived node features."""
        seq = "ACDEFG"
        coords = _make_linear_backbone(6)
        coords[2] = float("nan")
        graph = build_protein_graph(seq, coords, k_neighbors=3)

        # valid_mask_3d is correctly set
        assert graph.valid_mask_3d[2].item() is False
        # Node 2 still has a self-loop and sequence-local edges
        src2 = graph.edge_index[0] == 2
        tgt2 = graph.edge_index[1] == 2
        # Self-loop exists
        self_loop_mask = src2 & tgt2
        assert self_loop_mask.any()
        # Sequence-local edges exist (e.g., (1, 2), (2, 1), (2, 3), (3, 2), ...)
        pairs = set(zip(graph.edge_index[0].tolist(), graph.edge_index[1].tolist()))
        assert (1, 2) in pairs
        assert (2, 3) in pairs
        # Node features for AA 'D' at position 2 are preserved (D = index 2)
        assert graph.node_features[2, AA_ALPHABET.index("D")].item() == 1.0

    def test_nan_edge_has_zero_rbf_and_identity_quaternion(self):
        """Edges touching NaN residues get ~zero RBF and identity quaternion."""
        seq = "AAAAA"
        coords = _make_linear_backbone(5)
        coords[2] = float("nan")
        graph = build_protein_graph(seq, coords, k_neighbors=2)

        # Find an edge involving residue 2 (e.g., sequence-local (1, 2))
        mask = (graph.edge_index[0] == 1) & (graph.edge_index[1] == 2)
        idx = mask.nonzero(as_tuple=True)[0]
        assert len(idx) == 1
        edge_id = idx[0].item()
        # RBF should be essentially zero
        assert graph.edge_rbf[edge_id].max().item() < 1e-30
        # Quaternion should be identity (because target frame is identity)
        expected_q = torch.tensor([1.0, 0.0, 0.0, 0.0])
        assert torch.allclose(graph.edge_orient[edge_id], expected_q, atol=1e-4)

    def test_knn_distances_are_reasonable(self):
        """On a linear chain with 3.8 Å spacing, k-NN RBF should peak at 3.8 Å."""
        seq = "A" * 15
        coords = _make_linear_backbone(15, spacing=3.8)
        graph = build_protein_graph(seq, coords, k_neighbors=4)

        # Pick an interior k-NN edge, e.g., (7, 8). Distance should be 3.8 Å.
        mask = (graph.edge_index[0] == 7) & (graph.edge_index[1] == 8)
        idx = mask.nonzero(as_tuple=True)[0][0].item()
        rbf = graph.edge_rbf[idx]
        # Peak bin should correspond to ~3.8 Å. Bin centres: linspace(0, 32, 16)
        # → bin width 32/15 ≈ 2.13, so 3.8 Å lands in bin 1 or 2.
        peak_bin = torch.argmax(rbf).item()
        assert peak_bin in (1, 2)

    def test_dssp_integration(self):
        """DSSP string flows through to node features."""
        seq = "ACDEF"
        dssp = "HHEEL"  # L is not in alphabet → maps to nothing, stays zero
        coords = _make_linear_backbone(5)
        graph = build_protein_graph(seq, coords, dssp_string=dssp)
        # First residue has H at DSSP offset 40 + index('H') = 40
        assert graph.node_features[0, 40 + DSSP_ALPHABET.index("H")].item() == 1.0
        assert graph.node_features[3, 40 + DSSP_ALPHABET.index("E")].item() == 1.0

    def test_to_device_cpu_noop(self):
        """ProteinGraph.to('cpu') is a no-op and returns a new ProteinGraph."""
        seq = "ACD"
        coords = _make_linear_backbone(3)
        graph = build_protein_graph(seq, coords)
        moved = graph.to("cpu")
        assert isinstance(moved, ProteinGraph)
        assert torch.equal(moved.edge_index, graph.edge_index)
