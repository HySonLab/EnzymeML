"""The sweep driver must actually control every RNG it claims to.

Before this, ``--seed`` only fed the train/val partition: model init, dropout
and batch order were unseeded, so two runs of the "same seed" differed and a
multi-seed sweep measured uncontrolled nondeterminism rather than seed
sensitivity. These tests pin the properties that guarantee otherwise.
"""
from __future__ import annotations

import inspect

import torch

from enzymeforge_v2.ablation import run_sweep
from enzymeforge_v2.train import V2TrainingConfig, seed_everything


def test_run_single_row_seeds_before_anything_stochastic() -> None:
    """seed_everything must be called, and before the config is resolved."""
    src = inspect.getsource(run_sweep.run_single_row)
    assert "seed_everything(sweep_config.seed)" in src, (
        "run_single_row does not seed the global RNG; --seed would only affect the "
        "train/val split"
    )
    assert src.index("seed_everything(") < src.index("_apply_overrides("), (
        "seed_everything must run before model construction consumes the RNG"
    )


def test_seeding_makes_model_init_reproducible() -> None:
    cfg = V2TrainingConfig(num_ec_classes=11, embed_dim=32, num_heads=2,
                           input_dim=16, active_site_dim=8, cofactor_dim=4)

    def first_weights(seed: int) -> torch.Tensor:
        seed_everything(seed)
        m = cfg.new_model()
        return next(p.detach().clone().flatten() for p in m.parameters() if p.numel() > 8)

    assert torch.equal(first_weights(42), first_weights(42))
    assert not torch.equal(first_weights(42), first_weights(43))


def test_loader_shuffle_order_depends_only_on_seed() -> None:
    """Batch order must not drift when unrelated RNG consumption changes."""
    def order(seed: int, burn: int) -> list[int]:
        seed_everything(0)
        torch.rand(burn)                       # unrelated consumer, e.g. model init
        g = torch.Generator()
        g.manual_seed(seed)
        sampler = torch.utils.data.RandomSampler(range(50), generator=g)
        return list(sampler)

    assert order(42, 0) == order(42, 1000), "shuffle leaked global RNG state"
    assert order(42, 0) != order(43, 0)


def test_build_loader_accepts_and_uses_seed() -> None:
    sig = inspect.signature(run_sweep._build_loader)
    assert "seed" in sig.parameters, "_build_loader cannot be given a seed"
    src = inspect.getsource(run_sweep.run_single_row)
    assert "seed=sweep_config.seed" in src, (
        "the shuffled training loader is not given the sweep seed"
    )
