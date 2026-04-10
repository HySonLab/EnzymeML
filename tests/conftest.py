"""Shared pytest fixtures for the EnzymeForge test suite.

Keep fixtures tiny (B=2, L=16) so tests run on CPU in milliseconds.
Per research_code/docs/slides/03-testing.md, fast unit tests should
be cheap enough that running the whole suite on every save is painless.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the top-level `enzymeforge` package importable even when the repo
# has not been `pip install -e .`'d yet. Once `pyproject.toml` ships and
# developers run `uv pip install -e .`, this shim is a no-op.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import torch

# Dimensions shared across the whole fast suite.
TINY_BATCH = 2
TINY_SEQ_LEN = 16
TINY_INPUT_DIM = 1024  # ProtTrans-sized for compatibility with default configs
TINY_COFACTOR_DIM = 21
TINY_NUM_EC_CLASSES = 7


@pytest.fixture
def tiny_dims() -> dict:
    """Canonical tiny-batch shape constants for the fast test suite."""
    return {
        "batch": TINY_BATCH,
        "seq_len": TINY_SEQ_LEN,
        "input_dim": TINY_INPUT_DIM,
        "cofactor_dim": TINY_COFACTOR_DIM,
        "num_ec_classes": TINY_NUM_EC_CLASSES,
    }


@pytest.fixture
def tiny_batch(tiny_dims) -> dict:
    """Dummy model inputs sized for fast CPU forward/backward.

    Returns a dict with keys matching the EnzymeForgePredictor.forward kwargs:
    embeddings, structure, cofactor, mask. Deterministic via a local generator
    so tests are reproducible without leaking into global torch state.
    """
    g = torch.Generator().manual_seed(0)
    embeddings = torch.randn(
        tiny_dims["batch"], tiny_dims["seq_len"], tiny_dims["input_dim"], generator=g
    )
    structure = torch.randn(tiny_dims["batch"], tiny_dims["seq_len"], 5, 3, generator=g)
    cofactor = torch.randn(
        tiny_dims["batch"], tiny_dims["seq_len"], tiny_dims["cofactor_dim"], generator=g
    )
    mask = torch.ones(tiny_dims["batch"], tiny_dims["seq_len"], dtype=torch.bool)
    return {
        "embeddings": embeddings,
        "structure": structure,
        "cofactor": cofactor,
        "mask": mask,
    }


@pytest.fixture
def tiny_ec_labels(tiny_dims) -> dict:
    """EC label fixtures in both single-label and multi-hot formats."""
    g = torch.Generator().manual_seed(1)
    single = torch.randint(
        0, tiny_dims["num_ec_classes"], (tiny_dims["batch"],), generator=g
    )
    multi = torch.zeros(tiny_dims["batch"], tiny_dims["num_ec_classes"])
    multi[0, 0] = 1.0
    multi[0, 2] = 1.0
    multi[1, 1] = 1.0
    return {"single": single, "multi": multi}
