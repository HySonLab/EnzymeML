"""Tests for ForgeAS milestone M4 — training losses.

Covers catalytic BCE (Head A), EC triplet margin (Head B), masked-LM
cross-entropy (Head C), plus the two sampling helpers
(:func:`sample_hard_negatives`, :func:`sample_mlm_mask`) and the EC
label parser. All tests run on CPU with tiny synthetic tensors.
"""
from __future__ import annotations

import math

import pytest
import torch

from new_enzyme_function_prediction.features.forgeas.losses import (
    DEFAULT_CATALYTIC_POS_WEIGHT,
    DEFAULT_MLM_MASK_PROB,
    catalytic_bce_loss,
    ec_at_level,
    ec_triplet_loss,
    masked_lm_loss,
    sample_hard_negatives,
    sample_mlm_mask,
    sequence_to_mlm_targets,
)


# ---------------------------------------------------------------------------
# Head A — catalytic BCE
# ---------------------------------------------------------------------------


class TestCatalyticBCE:
    def test_scalar_output(self):
        logits = torch.randn(20)
        labels = (torch.rand(20) > 0.8).float()
        loss = catalytic_bce_loss(logits, labels)
        assert loss.shape == ()
        assert torch.isfinite(loss)
        assert loss.item() >= 0

    def test_gradient_flows(self):
        logits = torch.randn(20, requires_grad=True)
        labels = torch.tensor([1.0] * 5 + [0.0] * 15)
        loss = catalytic_bce_loss(logits, labels)
        loss.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()
        assert logits.grad.abs().sum() > 0

    def test_pos_weight_amplifies_positive_errors(self):
        """A large positive-class weight should increase the loss when a positive
        residue is predicted as negative (and only then)."""
        # One true positive residue that the model misses (very negative logit).
        logits = torch.tensor([-5.0])
        labels = torch.tensor([1.0])
        l1 = catalytic_bce_loss(logits, labels, pos_weight=1.0)
        l10 = catalytic_bce_loss(logits, labels, pos_weight=10.0)
        assert l10.item() > l1.item() * 5  # should be ~10× larger

    def test_sampling_mask_reduces_contribution(self):
        logits = torch.tensor([-5.0, 5.0, -5.0, 5.0])
        labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
        mask_all = torch.tensor([True, True, True, True])
        mask_one = torch.tensor([True, False, False, False])
        loss_all = catalytic_bce_loss(logits, labels, sampling_mask=mask_all)
        loss_one = catalytic_bce_loss(logits, labels, sampling_mask=mask_one)
        # The single remaining positive is very wrong, so loss_one should be large;
        # the full-mask case averages in two very-right negatives (loss ≈ 0).
        assert loss_one.item() > loss_all.item()

    def test_empty_mask_returns_differentiable_zero(self):
        logits = torch.randn(10, requires_grad=True)
        labels = torch.randint(0, 2, (10,)).float()
        mask = torch.zeros(10, dtype=torch.bool)
        loss = catalytic_bce_loss(logits, labels, sampling_mask=mask)
        assert loss.item() == 0.0
        loss.backward()  # should not crash
        assert logits.grad is not None

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="must match"):
            catalytic_bce_loss(torch.randn(5), torch.randn(4))

    def test_mask_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="sampling_mask"):
            catalytic_bce_loss(
                torch.randn(5), torch.zeros(5), sampling_mask=torch.zeros(4, dtype=torch.bool)
            )


# ---------------------------------------------------------------------------
# Hard-negative sampling
# ---------------------------------------------------------------------------


class TestHardNegativeSampling:
    def _line_coords(self, length, spacing=3.8):
        return torch.tensor([[i * spacing, 0.0, 0.0] for i in range(length)])

    def test_all_positives_included(self):
        labels = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        coords = self._line_coords(8)
        mask = sample_hard_negatives(
            labels, coords, num_negatives_per_positive=2,
            generator=torch.Generator().manual_seed(0),
        )
        assert mask[0] and mask[4]  # positives included

    def test_negative_count_matches_ratio(self):
        labels = torch.zeros(100)
        labels[[10, 50, 90]] = 1.0  # 3 positives
        coords = torch.randn(100, 3)
        mask = sample_hard_negatives(
            labels, coords, num_negatives_per_positive=5,
            generator=torch.Generator().manual_seed(0),
        )
        num_selected = int(mask.sum())
        # 3 positives + up to 3*5 = 15 negatives = up to 18 total
        assert 3 < num_selected <= 18
        assert int((mask & (labels > 0.5)).sum()) == 3  # all 3 positives present

    def test_hard_negatives_are_near_positives(self):
        """When hard_negative_fraction=1.0, every sampled negative must be within the radius."""
        labels = torch.zeros(30)
        labels[15] = 1.0
        coords = torch.tensor([[float(i), 0.0, 0.0] for i in range(30)])
        mask = sample_hard_negatives(
            labels, coords,
            num_negatives_per_positive=5,
            hard_negative_fraction=1.0,
            hard_negative_radius=6.0,
            generator=torch.Generator().manual_seed(0),
        )
        selected_negatives = (mask & (labels <= 0.5)).nonzero(as_tuple=True)[0]
        # Each selected negative should be within 6 Å of residue 15.
        for idx in selected_negatives:
            assert abs(idx.item() - 15) < 6

    def test_bulk_negatives_fraction(self):
        """When hard_negative_fraction=0.0, every sampled negative should be in the bulk (far from positives)."""
        labels = torch.zeros(30)
        labels[0] = 1.0  # positive at one end
        coords = torch.tensor([[float(i), 0.0, 0.0] for i in range(30)])
        mask = sample_hard_negatives(
            labels, coords,
            num_negatives_per_positive=5,
            hard_negative_fraction=0.0,
            hard_negative_radius=5.0,
            generator=torch.Generator().manual_seed(0),
        )
        selected_negatives = (mask & (labels <= 0.5)).nonzero(as_tuple=True)[0]
        for idx in selected_negatives:
            assert idx.item() >= 5  # not in the rim around residue 0

    def test_no_positives_returns_empty_mask(self):
        labels = torch.zeros(20)
        coords = torch.randn(20, 3)
        mask = sample_hard_negatives(labels, coords)
        assert not mask.any()

    def test_nan_coords_handled(self):
        """NaN CA coords are excluded from rim detection but still eligible as bulk."""
        labels = torch.zeros(10)
        labels[5] = 1.0
        coords = torch.randn(10, 3)
        coords[3] = float("nan")
        mask = sample_hard_negatives(
            labels, coords,
            num_negatives_per_positive=5,
            generator=torch.Generator().manual_seed(0),
        )
        # Should not crash; positives still included
        assert mask[5]
        # NaN residue may or may not be selected; the key is no error
        assert mask.sum() > 0

    def test_deterministic_with_generator(self):
        labels = torch.zeros(50)
        labels[[5, 20, 35]] = 1.0
        coords = torch.randn(50, 3)
        gen1 = torch.Generator().manual_seed(42)
        gen2 = torch.Generator().manual_seed(42)
        m1 = sample_hard_negatives(labels, coords, generator=gen1)
        m2 = sample_hard_negatives(labels, coords, generator=gen2)
        assert torch.equal(m1, m2)


# ---------------------------------------------------------------------------
# Head B — EC triplet margin
# ---------------------------------------------------------------------------


class TestEcAtLevel:
    def test_basic_levels(self):
        assert ec_at_level("2.7.11.1", level=3) == "2.7.11"
        assert ec_at_level("2.7.11.1", level=2) == "2.7"
        assert ec_at_level("2.7.11.1", level=4) == "2.7.11.1"

    def test_short_ec_pads_with_dash(self):
        assert ec_at_level("1", level=3) == "1.-.-"
        assert ec_at_level("2.7", level=4) == "2.7.-.-"

    def test_rejects_non_string(self):
        with pytest.raises(TypeError):
            ec_at_level(12345)  # type: ignore[arg-type]


class TestEcTripletLoss:
    def _unit(self, v):
        return v / v.norm()

    def test_perfect_clusters_return_zero(self):
        """Two well-separated clusters → triplet loss should be ≈ 0."""
        # Cluster A: two embeddings close to (1, 0, 0). Cluster B: close to (-1, 0, 0).
        emb = torch.stack([
            self._unit(torch.tensor([1.0, 0.0, 0.0])),
            self._unit(torch.tensor([0.99, 0.01, 0.0])),
            self._unit(torch.tensor([-1.0, 0.0, 0.0])),
            self._unit(torch.tensor([-0.99, 0.01, 0.0])),
        ])
        labels = ["1.1.1.1", "1.1.1.2", "2.2.2.1", "2.2.2.2"]
        loss = ec_triplet_loss(emb, labels, margin=0.2, ec_digit_level=3)
        assert loss.item() == pytest.approx(0.0, abs=1e-5)

    def test_overlapping_clusters_produce_loss(self):
        """When a negative is closer than a positive, the triplet loss is positive."""
        # Anchor 0 and positive 1 are far apart; negatives 2, 3 are close to anchor 0.
        emb = torch.stack([
            self._unit(torch.tensor([1.0, 0.0, 0.0])),     # anchor (class A)
            self._unit(torch.tensor([0.0, 1.0, 0.0])),     # positive (class A, far)
            self._unit(torch.tensor([0.99, 0.01, 0.0])),   # negative (class B, close)
            self._unit(torch.tensor([0.98, 0.0, 0.02])),   # negative (class B, close)
        ])
        labels = ["1.1.1.1", "1.1.1.2", "2.2.2.1", "2.2.2.2"]
        loss = ec_triplet_loss(emb, labels, margin=0.2, ec_digit_level=3)
        assert loss.item() > 0

    def test_gradient_flows(self):
        emb = torch.randn(6, 32, requires_grad=True)
        emb_norm = torch.nn.functional.normalize(emb, dim=-1)
        labels = ["1.1.1.1", "1.1.1.2", "2.2.2.1", "2.2.2.2", "1.1.1.3", "2.2.2.3"]
        loss = ec_triplet_loss(emb_norm, labels)
        loss.backward()
        assert emb.grad is not None
        assert torch.isfinite(emb.grad).all()

    def test_all_same_class_returns_zero(self):
        """No negatives → no valid triplets → differentiable zero."""
        emb = torch.randn(4, 16, requires_grad=True)
        emb_norm = torch.nn.functional.normalize(emb, dim=-1)
        labels = ["1.1.1.1"] * 4
        loss = ec_triplet_loss(emb_norm, labels)
        assert loss.item() == 0.0
        loss.backward()  # should not crash

    def test_all_different_class_returns_zero(self):
        """No positives per anchor → loss is 0."""
        emb = torch.randn(3, 16, requires_grad=True)
        emb_norm = torch.nn.functional.normalize(emb, dim=-1)
        labels = ["1.1.1.1", "2.2.2.1", "3.3.3.1"]
        loss = ec_triplet_loss(emb_norm, labels)
        assert loss.item() == 0.0

    def test_single_sample_returns_zero(self):
        emb = torch.randn(1, 16, requires_grad=True)
        loss = ec_triplet_loss(emb, ["1.1.1.1"])
        assert loss.item() == 0.0

    def test_level_controls_grouping(self):
        """Different 3-digit groupings at level=3 still collapse at level=2."""
        # ECs: 1.1.1.1, 1.1.2.1 — different at level 3, same at level 2.
        emb = torch.tensor([
            [1.0, 0.0],
            [0.99, 0.14],
        ])
        emb = torch.nn.functional.normalize(emb, dim=-1)
        labels_same = ["1.1.1.1", "1.1.2.1"]

        loss_level3 = ec_triplet_loss(emb, labels_same, ec_digit_level=3)
        loss_level2 = ec_triplet_loss(emb, labels_same, ec_digit_level=2)
        # At level 2 they're the same class → no negatives → zero
        assert loss_level2.item() == 0.0
        # At level 3 they're different → also zero (no positive pairs)
        assert loss_level3.item() == 0.0

    def test_label_length_mismatch_raises(self):
        emb = torch.randn(3, 16)
        with pytest.raises(ValueError, match="does not match"):
            ec_triplet_loss(emb, ["1.1.1.1", "2.2.2.2"])  # length 2 != 3

    def test_wrong_embedding_dim_raises(self):
        emb = torch.randn(3, 4, 16)
        with pytest.raises(ValueError, match=r"\[B, D\]"):
            ec_triplet_loss(emb, ["1.1.1.1"] * 3)


# ---------------------------------------------------------------------------
# Head C — masked-LM loss + mask helper
# ---------------------------------------------------------------------------


class TestMaskedLmLoss:
    def test_shape(self):
        logits = torch.randn(10, 20)
        targets = torch.randint(0, 20, (10,))
        loss = masked_lm_loss(logits, targets)
        assert loss.shape == ()

    def test_zero_loss_on_perfect_predictions(self):
        """Perfectly confident, correct predictions → very small loss."""
        targets = torch.tensor([3, 7, 1])
        logits = torch.full((3, 20), -100.0)
        logits[0, 3] = 100.0
        logits[1, 7] = 100.0
        logits[2, 1] = 100.0
        loss = masked_lm_loss(logits, targets)
        assert loss.item() < 1e-6

    def test_mask_selects_positions(self):
        """Masking to a single correct position → tiny loss; to a single wrong position → larger."""
        logits = torch.zeros(4, 20)
        logits[0, 0] = 100.0  # correct at position 0
        logits[1, 5] = 100.0  # wrong (target 1)
        targets = torch.tensor([0, 1, 2, 3])

        loss_correct = masked_lm_loss(logits, targets, mask=torch.tensor([True, False, False, False]))
        loss_wrong = masked_lm_loss(logits, targets, mask=torch.tensor([False, True, False, False]))
        assert loss_correct.item() < 1e-4
        assert loss_wrong.item() > 1.0

    def test_empty_mask_returns_differentiable_zero(self):
        logits = torch.randn(5, 20, requires_grad=True)
        targets = torch.randint(0, 20, (5,))
        mask = torch.zeros(5, dtype=torch.bool)
        loss = masked_lm_loss(logits, targets, mask=mask)
        assert loss.item() == 0.0
        loss.backward()

    def test_negative_targets_excluded(self):
        """Targets with value -1 are excluded regardless of mask."""
        logits = torch.zeros(3, 20)
        logits[0, 0] = 100.0  # if included, loss ≈ 0
        targets = torch.tensor([-1, -1, -1])
        loss = masked_lm_loss(logits, targets, mask=torch.ones(3, dtype=torch.bool))
        assert loss.item() == 0.0

    def test_shape_mismatch_raises(self):
        logits = torch.randn(5, 20)
        with pytest.raises(ValueError, match="must match"):
            masked_lm_loss(logits, torch.randint(0, 20, (4,)))

    def test_wrong_logits_dimensionality_raises(self):
        with pytest.raises(ValueError, match=r"\[L, num_aa\]"):
            masked_lm_loss(torch.randn(5), torch.randint(0, 20, (5,)))


class TestSampleMlmMask:
    def test_shape_and_dtype(self):
        mask = sample_mlm_mask(20, prob=0.15)
        assert mask.shape == (20,)
        assert mask.dtype == torch.bool

    def test_zero_probability(self):
        mask = sample_mlm_mask(10, prob=0.0)
        assert mask.shape == (10,)
        assert not mask.any()

    def test_zero_length(self):
        mask = sample_mlm_mask(0, prob=0.15)
        assert mask.shape == (0,)

    def test_at_least_one_position_masked_when_nonzero_prob(self):
        """Even an unlucky Bernoulli draw should mask at least one position."""
        mask = sample_mlm_mask(
            3, prob=0.01,  # tiny prob → Bernoulli likely returns all False
            generator=torch.Generator().manual_seed(12345),
        )
        assert mask.any()

    def test_deterministic_with_generator(self):
        g1 = torch.Generator().manual_seed(7)
        g2 = torch.Generator().manual_seed(7)
        m1 = sample_mlm_mask(100, prob=0.5, generator=g1)
        m2 = sample_mlm_mask(100, prob=0.5, generator=g2)
        assert torch.equal(m1, m2)

    def test_approximate_fraction_matches_probability(self):
        """Over a long sequence, the fraction of masked positions is ~prob."""
        mask = sample_mlm_mask(
            10_000, prob=DEFAULT_MLM_MASK_PROB,
            generator=torch.Generator().manual_seed(0),
        )
        frac = mask.float().mean().item()
        assert abs(frac - DEFAULT_MLM_MASK_PROB) < 0.02


# ---------------------------------------------------------------------------
# Sequence encoder helper
# ---------------------------------------------------------------------------


class TestSequenceToMlmTargets:
    def test_known_sequence(self):
        targets = sequence_to_mlm_targets("ACDEFGHIKLMNPQRSTVWY")
        assert torch.equal(targets, torch.arange(20))

    def test_unknown_residues_mapped_to_minus_one(self):
        targets = sequence_to_mlm_targets("AXBZ")
        assert targets[0].item() == 0  # A
        assert targets[1].item() == -1  # X
        assert targets[2].item() == -1  # B
        assert targets[3].item() == -1  # Z

    def test_case_insensitive(self):
        assert torch.equal(
            sequence_to_mlm_targets("ACDE"), sequence_to_mlm_targets("acde")
        )

    def test_empty_sequence(self):
        targets = sequence_to_mlm_targets("")
        assert targets.shape == (0,)


# ---------------------------------------------------------------------------
# Integration: all three losses compose into a weighted total
# ---------------------------------------------------------------------------


class TestComposedLosses:
    def test_weighted_sum_backward(self):
        """A linear combination of all three losses produces finite gradients on a shared parameter."""
        L, D, num_aa = 12, 32, 20

        # Shared "embedding" parameter
        emb = torch.randn(L, D, requires_grad=True)
        embed_norm = torch.nn.functional.normalize(emb, dim=-1)

        # Fake per-residue catalytic logits from the embedding
        cat_head = torch.nn.Linear(D, 1)
        mlm_head = torch.nn.Linear(D, num_aa)
        ec_proj = torch.nn.Linear(D, 16)

        catalytic_logits = cat_head(embed_norm).squeeze(-1)
        catalytic_labels = torch.zeros(L)
        catalytic_labels[[2, 7]] = 1.0

        mlm_logits = mlm_head(embed_norm)
        mlm_targets = torch.arange(L) % num_aa
        mlm_mask = sample_mlm_mask(L, prob=0.3, generator=torch.Generator().manual_seed(0))

        # Batch-of-proteins EC embeddings: pool each half of the sequence as two proteins
        pooled = torch.stack([embed_norm[:6].mean(0), embed_norm[6:].mean(0)], dim=0)
        ec_emb = torch.nn.functional.normalize(ec_proj(pooled), dim=-1)
        ec_labels = ["1.1.1.1", "2.2.2.1"]

        loss_a = catalytic_bce_loss(catalytic_logits, catalytic_labels)
        loss_b = ec_triplet_loss(ec_emb, ec_labels)
        loss_c = masked_lm_loss(mlm_logits, mlm_targets, mask=mlm_mask)

        total = 1.0 * loss_a + 0.5 * loss_b + 0.1 * loss_c
        assert torch.isfinite(total)

        total.backward()
        assert emb.grad is not None
        assert torch.isfinite(emb.grad).all()
        assert emb.grad.abs().sum() > 0

    def test_default_pos_weight_constant(self):
        """Regression test: §4.7 default weighting values must stay put."""
        assert DEFAULT_CATALYTIC_POS_WEIGHT == 10.0
        assert DEFAULT_MLM_MASK_PROB == 0.15
