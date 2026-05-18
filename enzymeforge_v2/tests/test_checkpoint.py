"""Tests for checkpoint save/load round-trip including best_model_state."""
from __future__ import annotations

import copy

import pytest
import torch

from enzymeforge_v2.model import EnzymeForgeV2Predictor
from enzymeforge_v2.train import EnzymeForgeV2Trainer, V2TrainingConfig


NUM_EC = 7
INPUT_DIM = 64
EMBED_DIM = 32


@pytest.fixture
def tiny_config():
    return V2TrainingConfig(
        input_dim=INPUT_DIM,
        embed_dim=EMBED_DIM,
        num_ec_classes=NUM_EC,
        use_cofactor=True,
        use_active_site=False,
        lr=1e-3,
        device="cpu",
    )


@pytest.fixture
def trainer(tiny_config):
    model = tiny_config.new_model()
    return EnzymeForgeV2Trainer(model, tiny_config, device="cpu")


class TestCheckpointRoundTrip:
    """Verify that save_checkpoint → load_checkpoint preserves best_model_state."""

    def test_best_model_state_saved_and_restored(self, trainer, tmp_path):
        # Simulate a val improvement so best_model_state is set
        trainer.check_early_stop(0.5, higher_is_better=True)
        assert trainer.best_model_state is not None
        assert trainer.best_val_metric == 0.5

        # Mutate model weights so current != best
        with torch.no_grad():
            for p in trainer.model.parameters():
                p.add_(1.0)

        # Save
        ckpt_path = tmp_path / "ckpt.pt"
        trainer.save_checkpoint(ckpt_path, epoch=5)

        # Create a fresh trainer and load
        model2 = trainer.config.new_model()
        trainer2 = EnzymeForgeV2Trainer(model2, trainer.config, device="cpu")
        assert trainer2.best_model_state is None  # before load

        ckpt = trainer2.load_checkpoint(ckpt_path)
        assert trainer2.best_model_state is not None
        assert trainer2.best_val_metric == pytest.approx(0.5)
        assert ckpt["epoch"] == 5

        # restore_best_model should now work
        trainer2.restore_best_model()

        # Verify the restored weights match the best (not the mutated current)
        orig_best = trainer.best_model_state
        for key in orig_best:
            assert torch.allclose(
                trainer2.model.state_dict()[key],
                orig_best[key],
            ), f"Mismatch in restored best_model_state for key {key}"

    def test_backward_compat_no_best_model_state(self, trainer, tmp_path):
        """Old checkpoints without best_model_state should load gracefully."""
        # Save a checkpoint manually without best_model_state
        ckpt_path = tmp_path / "old_ckpt.pt"
        torch.save(
            {
                "model_state_dict": trainer.model.state_dict(),
                "optimizer_state_dict": trainer.optimizer.state_dict(),
                "global_step": 0,
                "epoch": 0,
                "config": {},
                "best_val_metric": 0.3,
                "epochs_without_improvement": 2,
            },
            ckpt_path,
        )

        model2 = trainer.config.new_model()
        trainer2 = EnzymeForgeV2Trainer(model2, trainer.config, device="cpu")
        trainer2.load_checkpoint(ckpt_path)

        # best_model_state should be None (old checkpoint)
        assert trainer2.best_model_state is None
        assert trainer2.best_val_metric == pytest.approx(0.3)

        # restore_best_model should be a no-op (not crash)
        trainer2.restore_best_model()

    def test_restore_best_model_noop_when_none(self, trainer):
        """restore_best_model is safe when best_model_state is None."""
        assert trainer.best_model_state is None
        weights_before = copy.deepcopy(trainer.model.state_dict())
        trainer.restore_best_model()
        for key in weights_before:
            assert torch.equal(
                trainer.model.state_dict()[key],
                weights_before[key],
            )
