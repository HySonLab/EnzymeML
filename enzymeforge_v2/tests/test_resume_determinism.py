"""A run resumed from a checkpoint must continue the original run (J-BHI review M7).

Before RNG state was checkpointed, a resume replayed the first epoch's shuffle
order and dropout masks, so resumed runs were not the same experiment as
uninterrupted ones. These tests train three epochs straight through, then
train one, checkpoint, rebuild everything from a *different* seed, resume and
train two more, and require identical weights.
"""
from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from enzymeforge_v2.model import DEFAULT_COFACTOR_DIM
from enzymeforge_v2.train import (
    EnzymeForgeV2Trainer,
    V2TrainingConfig,
    capture_rng_state,
    restore_rng_state,
    seed_everything,
)

NUM_EC, INPUT_DIM, EMBED_DIM, L, N = 7, 64, 32, 6, 24


class _Tiny(Dataset):
    def __init__(self):
        g = torch.Generator().manual_seed(123)
        self.emb = torch.randn(N, L, INPUT_DIM, generator=g)
        self.struct = torch.randn(N, L, 5, 3, generator=g)
        self.cof = torch.randn(N, L, DEFAULT_COFACTOR_DIM, generator=g)
        self.y = torch.randint(0, NUM_EC, (N,), generator=g)

    def __len__(self):
        return N

    def __getitem__(self, i):
        return {
            "embedding": self.emb[i], "structure": self.struct[i],
            "adj_matrix": torch.eye(L), "cofactor": self.cof[i],
            "mask": torch.ones(L, dtype=torch.bool), "ec_labels": self.y[i],
        }


def _config():
    return V2TrainingConfig(
        input_dim=INPUT_DIM, embed_dim=EMBED_DIM, num_ec_classes=NUM_EC,
        use_cofactor=True, use_active_site=False, lr=1e-3, device="cpu",
    )


def _build(seed):
    seed_everything(seed)
    cfg = _config()
    trainer = EnzymeForgeV2Trainer(cfg.new_model(), cfg, device="cpu")
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(_Tiny(), batch_size=4, shuffle=True, generator=gen)
    val = DataLoader(_Tiny(), batch_size=8, shuffle=False)
    return trainer, loader, val, gen


def _epoch(trainer, loader, val):
    trainer.train_epoch(loader)
    for _ in val:  # a generator-less loader draws a base seed from the global RNG
        pass


def _weights(trainer):
    return {k: v.detach().clone() for k, v in trainer.model.state_dict().items()}


def _same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


@pytest.fixture(scope="module")
def straight_through():
    t, loader, val, _ = _build(7)
    for _ in range(3):
        _epoch(t, loader, val)
    return _weights(t)


def _interrupted(tmp_path, *, restore):
    t, loader, val, gen = _build(7)
    _epoch(t, loader, val)
    path = tmp_path / "resume.pt"
    t.save_checkpoint(path, epoch=0, loader_generator=gen)
    t2, loader2, val2, gen2 = _build(999)  # unrelated seed: nothing carries over by luck
    t2.load_checkpoint(path, restore_rng=restore, loader_generator=gen2 if restore else None)
    if not restore:
        # restore the weights only, as the old code path did
        pass
    for _ in range(2):
        _epoch(t2, loader2, val2)
    return _weights(t2)


def test_resume_is_bit_identical_to_uninterrupted_run(tmp_path, straight_through):
    assert _same(_interrupted(tmp_path, restore=True), straight_through)


def test_without_rng_restore_the_resume_diverges(tmp_path, straight_through):
    """Negative control: the test above must be able to fail."""
    assert not _same(_interrupted(tmp_path, restore=False), straight_through)


def test_checkpoint_records_rng_state(tmp_path):
    t, _, _, gen = _build(1)
    p = tmp_path / "c.pt"
    t.save_checkpoint(p, epoch=0, loader_generator=gen)
    st = torch.load(p, weights_only=False)["rng_state"]
    assert {"python", "numpy", "torch_cpu", "loader_generator"} <= set(st)


def test_legacy_checkpoint_resume_warns_instead_of_claiming_identity(tmp_path, caplog):
    t, _, _, gen = _build(1)
    p = tmp_path / "old.pt"
    t.save_checkpoint(p, epoch=0)
    blob = torch.load(p, weights_only=False)
    blob.pop("rng_state")
    torch.save(blob, p)
    t2, _, _, gen2 = _build(2)
    with caplog.at_level("WARNING"):
        t2.load_checkpoint(p, restore_rng=True, loader_generator=gen2)
    assert "not bit-identical" in caplog.text


def test_restore_reports_what_it_skipped():
    seed_everything(0)
    st = capture_rng_state()
    assert restore_rng_state(st) == []
    g = torch.Generator().manual_seed(0)
    assert restore_rng_state(st, g) == ["loader_generator (not in checkpoint)"]
