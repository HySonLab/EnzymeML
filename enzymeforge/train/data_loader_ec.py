"""EnzymeForge data loader for EC number prediction with cofactor features.

Unlike data_loader.py, this module does NOT load data at module level.
Use ``create_dataloaders(config_path)`` to build train/val/test loaders on demand.
"""

import logging
import pickle

import torch
import yaml
from pathlib import Path
from torch.utils.data import DataLoader, Dataset, random_split

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from enzymeforge.utils.features_extractors import align_embedding_to_structure

logger = logging.getLogger(__name__)

COFACTOR_DIM = 21


class LazyEmbeddingDict:
    """Dict-like wrapper that loads embeddings from individual .pt files on demand.

    Avoids holding all ~120 GB of embeddings in RAM simultaneously.
    Behaves like ``{protein_id: Tensor [L, D]}`` but reads from disk per access.

    Args:
        pt_dir: Directory containing ``{protein_id}.pt`` files.
        cache_size: Number of recently accessed tensors to keep in memory.
    """

    def __init__(self, pt_dir, cache_size=1000):
        self._dir = pt_dir
        self._keys = frozenset(
            f[:-3] for f in os.listdir(pt_dir) if f.endswith(".pt")
        )
        self._cache = {}
        self._cache_order = []
        self._cache_size = cache_size
        logger.info("LazyEmbeddingDict: %d .pt files in %s", len(self._keys), pt_dir)

    def __contains__(self, key):
        return key in self._keys

    def __len__(self):
        return len(self._keys)

    def __getitem__(self, key):
        if key in self._cache:
            return self._cache[key]
        if key not in self._keys:
            raise KeyError(key)
        tensor = torch.load(
            os.path.join(self._dir, f"{key}.pt"),
            map_location="cpu",
            weights_only=True,
        )
        # LRU eviction
        if len(self._cache) >= self._cache_size:
            oldest = self._cache_order.pop(0)
            self._cache.pop(oldest, None)
        self._cache[key] = tensor
        self._cache_order.append(key)
        return tensor

    def keys(self):
        return self._keys

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


class EnzymeForgeDataset(Dataset):
    """Dataset for EC number prediction with cofactor features.

    Each sample yields a tuple of:
        - embedding [L, D]: aligned sequence embedding
        - ec_label: integer class index (scalar tensor)
        - mask [L]: ones for valid residues
        - structure [L, 5, 3]: backbone atom coordinates
        - cofactor_features [L, COFACTOR_DIM]: per-residue cofactor features

    Args:
        data_dict: ``{protein_id: [sequence, ec_label_int]}``
        embed_dict: ``{protein_id: Tensor [L, D]}``
        struct_dict: ``{protein_id: (ndarray [L, 5, 3], pdb_seq_str)}``
        cofactor_dict: Optional ``{protein_id: Tensor [L, 21]}``.
            If None, zero tensors are returned for cofactor features.
    """

    def __init__(self, data_dict, embed_dict, struct_dict, cofactor_dict=None):
        valid_ids = _intersect_keys(data_dict, embed_dict, struct_dict)

        if not valid_ids:
            logger.warning("No overlapping IDs across data/embed/struct dicts")

        self.items = [(pid, data_dict[pid]) for pid in valid_ids]
        self.embed_dict = embed_dict
        self.struct_dict = struct_dict
        self.cofactor_dict = cofactor_dict if cofactor_dict is not None else {}

        logger.info(
            "EnzymeForgeDataset: %d samples (from %d data, %d embed, %d struct)",
            len(self.items), len(data_dict), len(embed_dict), len(struct_dict),
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        protein_id, (seq, ec_label) = self.items[idx]

        # Embedding — keep on CPU, move to device in training loop
        embedding = self.embed_dict[protein_id]

        # Structure
        structure_raw, pdb_seq = self.struct_dict[protein_id]
        if isinstance(structure_raw, torch.Tensor):
            structure = structure_raw.clone().detach().float()
        else:
            structure = torch.tensor(structure_raw, dtype=torch.float32)

        # Align embedding to PDB-resolved region
        aligned_embedding = align_embedding_to_structure(embedding, seq, pdb_seq)

        # Use structure length as the canonical length for all per-residue tensors
        struct_len = structure.shape[0]
        emb_len = aligned_embedding.shape[0]

        # Ensure embedding matches structure length
        if emb_len != struct_len:
            aligned_embedding = _resize_features(aligned_embedding, struct_len)

        seq_len = struct_len

        # EC label — integer class index
        ec_label_tensor = torch.tensor(ec_label, dtype=torch.long)

        # Padding mask
        mask = torch.ones(seq_len, dtype=torch.float32)

        # Cofactor features
        cofactor_features = self.cofactor_dict.get(protein_id)
        if cofactor_features is None:
            cofactor_features = torch.zeros(seq_len, COFACTOR_DIM, dtype=torch.float32)
        else:
            if not isinstance(cofactor_features, torch.Tensor):
                cofactor_features = torch.tensor(cofactor_features, dtype=torch.float32)
            else:
                cofactor_features = cofactor_features.float()
            if cofactor_features.shape[0] != seq_len:
                cofactor_features = _resize_features(cofactor_features, seq_len)

        return aligned_embedding, ec_label_tensor, mask, structure, cofactor_features


def enzymeforge_collate_fn(batch):
    """Pad variable-length per-residue tensors for batching.

    All per-residue tensors are padded to the same max length to ensure
    consistent dimensions across embeddings, structures, masks, and cofactors.

    EC labels are global (per-protein) scalars and simply stacked.

    Returns:
        padded_embeddings: ``[B, max_L, D]``
        ec_labels: ``[B]`` integer class indices
        padded_masks: ``[B, max_L]``
        padded_structures: ``[B, max_L, 5, 3]``
        padded_cofactors: ``[B, max_L, COFACTOR_DIM]``
    """
    embeddings, ec_labels, masks, structures, cofactors = zip(*batch)

    # Find the single max length across ALL per-residue tensors in the batch
    max_len = max(
        max(e.shape[0] for e in embeddings),
        max(s.shape[0] for s in structures),
        max(m.shape[0] for m in masks),
        max(c.shape[0] for c in cofactors),
    )

    def _pad_to(tensors, target_len):
        """Pad a list of tensors to target_len along dim 0."""
        padded = []
        for t in tensors:
            if t.shape[0] < target_len:
                pad_shape = (target_len - t.shape[0], *t.shape[1:])
                t = torch.cat([t, torch.zeros(pad_shape, dtype=t.dtype)], dim=0)
            padded.append(t)
        return torch.stack(padded, dim=0)

    padded_embeddings = _pad_to(embeddings, max_len)
    padded_masks = _pad_to(masks, max_len)
    padded_structures = _pad_to(structures, max_len)
    padded_cofactors = _pad_to(cofactors, max_len)
    stacked_ec_labels = torch.stack(ec_labels, dim=0)

    return padded_embeddings, stacked_ec_labels, padded_masks, padded_structures, padded_cofactors


def create_dataloaders(config_path, batch_size=None):
    """Build train, validation, and test DataLoaders from config file.

    Loads pickle files specified in config, creates EnzymeForgeDataset
    instances, splits train/val with a seeded generator, and returns
    a dict of DataLoaders.

    Args:
        config_path: Path to enzymeforge_config.yaml.
        batch_size: Override batch size from config. Uses config value if None.

    Returns:
        Dict with keys ``'train'``, ``'val'``, ``'test'`` mapping to DataLoader.
    """
    config = _load_config(config_path)
    project_root = Path(config_path).parent.parent

    ec_config = config['data']['ec']
    train_config = config['train']
    bs = batch_size if batch_size is not None else train_config['batch_size']
    train_ratio = ec_config.get('train_ratio', 0.8)
    seed = train_config.get('seed', 42)

    # Load data pickles
    train_val_data = _load_pickle(project_root / ec_config['train_val_path'])
    train_val_struct = _load_pickle(project_root / ec_config['train_val_struct_path'])

    test_data = _load_pickle(project_root / ec_config['test_path'])
    test_struct = _load_pickle(project_root / ec_config['test_struct_path'])

    # Load embeddings — lazy from .pt dir or in-memory from pickle
    embed_pt_dir = ec_config.get('embed_pt_dir')
    if embed_pt_dir is not None:
        full_pt_dir = str(project_root / embed_pt_dir)
        if os.path.isdir(full_pt_dir):
            logger.info("Using lazy embedding loading from %s", full_pt_dir)
            train_val_embed = LazyEmbeddingDict(full_pt_dir)
            test_embed = train_val_embed  # same dir, filtered by data keys
        else:
            logger.warning("embed_pt_dir %s not found, falling back to pickle", full_pt_dir)
            train_val_embed = _load_pickle(project_root / ec_config['train_val_embed_path'])
            test_embed = _load_pickle(project_root / ec_config['test_embed_path'])
    else:
        train_val_embed = _load_pickle(project_root / ec_config['train_val_embed_path'])
        test_embed = _load_pickle(project_root / ec_config['test_embed_path'])

    # Cofactor features (optional)
    cofactor_dict = _load_cofactor_features(config, project_root)

    # Datasets
    train_val_dataset = EnzymeForgeDataset(
        data_dict=train_val_data,
        embed_dict=train_val_embed,
        struct_dict=train_val_struct,
        cofactor_dict=cofactor_dict,
    )

    test_dataset = EnzymeForgeDataset(
        data_dict=test_data,
        embed_dict=test_embed,
        struct_dict=test_struct,
        cofactor_dict=cofactor_dict,
    )

    # Train/val split with seeded generator for reproducibility
    train_size = int(train_ratio * len(train_val_dataset))
    val_size = len(train_val_dataset) - train_size

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_dataset, val_dataset = random_split(
        train_val_dataset, [train_size, val_size], generator=generator,
    )

    loaders = {
        'train': DataLoader(
            train_dataset, batch_size=bs, shuffle=True,
            collate_fn=enzymeforge_collate_fn,
        ),
        'val': DataLoader(
            val_dataset, batch_size=bs, shuffle=False,
            collate_fn=enzymeforge_collate_fn,
        ),
        'test': DataLoader(
            test_dataset, batch_size=bs, shuffle=False,
            collate_fn=enzymeforge_collate_fn,
        ),
    }

    logger.info(
        "DataLoaders created — train: %d, val: %d, test: %d (batch_size=%d)",
        len(train_dataset), len(val_dataset), len(test_dataset), bs,
    )

    return loaders


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _load_config(path):
    """Load YAML config file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def _load_pickle(path):
    """Load a pickle file with informative error on failure."""
    filepath = Path(path)
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")
    logger.info("Loading %s", filepath)
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def _load_cofactor_features(config, project_root):
    """Load precomputed cofactor features if path is specified in config."""
    cofactor_config = config.get('data', {}).get('cofactor', {})
    features_path = cofactor_config.get('features_path')

    if features_path is None:
        logger.info("No cofactor features path in config — using zeros")
        return None

    full_path = project_root / features_path
    if not full_path.exists():
        logger.warning("Cofactor features file not found: %s — using zeros", full_path)
        return None

    return _load_pickle(full_path)


def _intersect_keys(*dicts):
    """Return sorted list of keys present in ALL provided dicts."""
    if not dicts:
        return []
    common = set(dicts[0].keys())
    for d in dicts[1:]:
        common &= set(d.keys())
    return sorted(common)


def _resize_features(features, target_len):
    """Resize feature tensor to target length by truncating or zero-padding.

    Args:
        features: Tensor [L_orig, D].
        target_len: Desired first dimension.

    Returns:
        New tensor [target_len, D]. Never mutates the input.
    """
    current_len = features.shape[0]
    if current_len == target_len:
        return features.clone()
    if current_len > target_len:
        return features[:target_len].clone()
    padding = torch.zeros(
        target_len - current_len, features.shape[1],
        dtype=features.dtype,
    )
    return torch.cat([features, padding], dim=0)
