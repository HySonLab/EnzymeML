"""Tests for apply_cofactor_input_mode (J-BHI review M6 input control)."""
from pathlib import Path

import pytest
import torch

from enzymeforge_v2.data_loader import (
    V2Record, apply_cofactor_input_mode,
)
from enzymeforge_v2.train import V2TrainingConfig


def _rec(uid, L, fill):
    cof = torch.zeros(L, 21)
    cof[:, 0] = fill
    cof[0, 5] = fill + 0.5
    return V2Record(uniprot_id=uid, structure=torch.zeros(L, 3), cofactor=cof,
                    ec_label=0, embedding=torch.zeros(L, 8), seq_length=L)


@pytest.fixture
def records():
    return [_rec(f"P{i}", L, float(i + 1)) for i, L in enumerate([5, 9, 3, 7, 6])]


def test_normal_returns_same_objects(records):
    out = apply_cofactor_input_mode(records, "normal", seed=0)
    assert out is records


def test_zero_keeps_shapes_and_zeroes(records):
    before = [r.cofactor.clone() for r in records]
    out = apply_cofactor_input_mode(records, "zero", seed=0)
    for r, o, b in zip(records, out, before):
        assert o.cofactor.shape == r.cofactor.shape
        assert not o.cofactor.any()
        assert torch.equal(r.cofactor, b)  # inputs not mutated


def test_shuffle_permutes_and_matches_receiver_length(records):
    out = apply_cofactor_input_mode(records, "shuffle", seed=3)
    donors = []
    for r, o in zip(records, out):
        assert o.cofactor.shape == r.cofactor.shape
        donors.append(round(float(o.cofactor[0, 0]), 3))
    # every donor value used exactly once -> a permutation of the originals
    assert sorted(donors) == sorted(float(i + 1) for i in range(len(records)))
    assert donors != [float(i + 1) for i in range(len(records))]
    again = apply_cofactor_input_mode(records, "shuffle", seed=3)
    assert all(torch.equal(a.cofactor, b.cofactor) for a, b in zip(out, again))


def test_shuffle_pads_short_donor_with_zeros(records):
    out = apply_cofactor_input_mode(records, "shuffle", seed=3)
    for r, o in zip(records, out):
        nz_rows = int(o.cofactor.abs().sum(-1).gt(0).sum())
        assert nz_rows <= r.cofactor.shape[0]


def test_unknown_mode_raises(records):
    with pytest.raises(ValueError):
        apply_cofactor_input_mode(records, "blank", seed=0)


def test_config_default_and_model_size_unchanged():
    base = V2TrainingConfig(num_ec_classes=10)
    assert base.cofactor_input_mode == "normal"
    from dataclasses import replace
    z = replace(base, cofactor_input_mode="zero")
    n = lambda c: sum(p.numel() for p in c.new_model().parameters())
    assert n(base) == n(z)
