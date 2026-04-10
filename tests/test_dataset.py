"""Regression tests for the EnzymeForge data loader.

Focuses on collate correctness, shape/dtype invariants, and the lazy
embedding loader. Does NOT require the full processed data to be present —
tests that need it are skipped when the directory is missing.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from enzymeforge.train.data_loader_ec import COFACTOR_DIM, LazyEmbeddingDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "enzymeforge" / "processed"
EMB_PT_DIR = PROCESSED_DIR / "embeddings_pt"


def test_cofactor_dim_constant_matches_architecture():
    """The module-level COFACTOR_DIM must match the architecture's cofactor input."""
    assert COFACTOR_DIM == 21, (
        f"COFACTOR_DIM drift: data_loader has {COFACTOR_DIM}, architecture expects 21"
    )


def test_lazy_embedding_dict_smoke(tmp_path):
    """LazyEmbeddingDict reports length and contains keys for on-disk files."""
    # Create two tiny fake embedding files.
    (tmp_path / "PROT_A.pt").write_bytes(b"")  # placeholder, we'll overwrite below
    (tmp_path / "PROT_B.pt").write_bytes(b"")

    torch.save(torch.randn(5, 1024), tmp_path / "PROT_A.pt")
    torch.save(torch.randn(7, 1024), tmp_path / "PROT_B.pt")

    lazy = LazyEmbeddingDict(str(tmp_path), cache_size=2)
    assert len(lazy) == 2
    assert "PROT_A" in lazy
    assert "PROT_B" in lazy
    assert "PROT_C" not in lazy


def test_lazy_embedding_dict_loads_correct_shapes(tmp_path):
    """Loading a key returns the tensor with the expected shape."""
    torch.save(torch.randn(11, 1024), tmp_path / "ENZ1.pt")

    lazy = LazyEmbeddingDict(str(tmp_path), cache_size=1)
    tensor = lazy["ENZ1"]
    assert tensor.shape == (11, 1024)
    assert tensor.dtype == torch.float32


def test_lazy_embedding_dict_cache_eviction(tmp_path):
    """LRU eviction keeps the cache at its size limit."""
    for i in range(4):
        torch.save(torch.randn(3, 1024), tmp_path / f"P{i}.pt")

    lazy = LazyEmbeddingDict(str(tmp_path), cache_size=2)
    for i in range(4):
        _ = lazy[f"P{i}"]
    # Cache should hold only the last 2 accessed items.
    assert len(lazy._cache) <= 2


def test_lazy_embedding_dict_missing_key_raises(tmp_path):
    torch.save(torch.randn(3, 1024), tmp_path / "EXISTS.pt")
    lazy = LazyEmbeddingDict(str(tmp_path), cache_size=1)
    with pytest.raises(KeyError):
        _ = lazy["MISSING"]


@pytest.mark.skipif(
    not PROCESSED_DIR.exists(),
    reason="Processed data dir not populated — integration test",
)
def test_create_dataloaders_smoke():
    """create_dataloaders returns a dict with a train DataLoader when data is present."""
    from enzymeforge.train.data_loader_ec import create_dataloaders

    config_path = PROJECT_ROOT / "enzymeforge" / "configs" / "enzymeforge_config.yaml"
    if not config_path.exists():
        pytest.skip("Config not found")

    try:
        loaders = create_dataloaders(str(config_path), batch_size=2)
    except FileNotFoundError:
        pytest.skip("Required pickle files missing inside processed/")

    assert isinstance(loaders, dict)
    assert "train" in loaders
    assert loaders["train"] is not None
    # val/test may be absent depending on the split; don't assert them.
