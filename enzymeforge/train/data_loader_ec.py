"""EnzymeForge data loader for EC number prediction with cofactor features.

Unlike data_loader.py, this module does NOT load data at module level.
Use ``create_dataloaders(config_path)`` to build train/val/test loaders on demand.

Supports two data formats:
1. **Legacy pre-split pickles** (train.pkl, train_embeddings.pkl, etc.)
2. **Processed directory** from enzymeforge_data_processing.ipynb
   (clean_records.pkl, all_embeddings.pkl, all_structures.pkl, all_cofactors.pkl, ec_mapping.pkl)
"""

import logging
import pickle
import threading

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

    def __init__(self, pt_dir, cache_size=10000):
        self._dir = pt_dir
        self._keys = frozenset(
            f[:-3] for f in os.listdir(pt_dir) if f.endswith(".pt")
        )
        self._cache = {}
        self._cache_order = []
        self._cache_size = cache_size
        self._lock = threading.Lock()
        logger.info("LazyEmbeddingDict: %d .pt files in %s (cache_size=%d)",
                     len(self._keys), pt_dir, cache_size)

    def __contains__(self, key):
        return key in self._keys

    def __len__(self):
        return len(self._keys)

    def __getitem__(self, key):
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        if key not in self._keys:
            raise KeyError(key)
        tensor = torch.load(
            os.path.join(self._dir, f"{key}.pt"),
            map_location="cpu",
            weights_only=True,
        )
        with self._lock:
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


def create_dataloaders(config_path, batch_size=None, split="standard"):
    """Build train, validation, and test DataLoaders from config file.

    Automatically detects whether to use the processed directory format
    (from enzymeforge_data_processing.ipynb) or legacy pre-split pickles.

    Args:
        config_path: Path to enzymeforge_config.yaml.
        batch_size: Override batch size from config. Uses config value if None.
        split: Data split to use — "standard" (CLEAN train/new392+price149)
            or "mechsplit" (mechanism-clustered train/test from mechsplit.pkl).

    Returns:
        Dict with keys ``'train'``, ``'val'``, ``'test'`` mapping to DataLoader,
        plus ``'num_ec_classes'`` and ``'input_dim'``.
    """
    config = _load_config(config_path)
    # project_root = parent of enzymeforge/ = EnzymeML/ directory
    # config_path is enzymeforge/configs/enzymeforge_config.yaml (relative or absolute)
    project_root = Path(config_path).resolve().parent.parent.parent
    logger.info("Project root resolved to: %s", project_root)

    train_config = config['train']
    bs = batch_size if batch_size is not None else train_config['batch_size']
    seed = train_config.get('seed', 42)

    # Check if processed directory is configured
    processed_dir = config.get('data', {}).get('processed_dir')
    if processed_dir is not None:
        full_processed_dir = project_root / processed_dir
        logger.info("Looking for processed dir: %s", full_processed_dir)
        if full_processed_dir.exists():
            return _create_from_processed(
                config, project_root, full_processed_dir, bs, seed, split,
            )
        logger.warning(
            "processed_dir %s not found, falling back to legacy pickles",
            full_processed_dir,
        )

    return _create_from_legacy(config, project_root, bs, seed)


# ---------------------------------------------------------------------------
# Processed directory loader (from enzymeforge_data_processing.ipynb)
# ---------------------------------------------------------------------------

def _create_from_processed(config, project_root, processed_dir, batch_size,
                           seed, split="standard"):
    """Build DataLoaders from the processed directory output by the notebook.

    Expected files in processed_dir:
        - clean_records.pkl: list of {entry, ec, sequence, split}
        - ec_mapping.pkl: {ec_to_idx, idx_to_ec, num_classes}
        - all_embeddings.pkl: {uid: Tensor [L, D]}
        - all_structures.pkl: {uid: (coords_tensor [L,5,3], pdb_seq)}
        - all_cofactors.pkl: {uid: Tensor [L, 21]}
        - mechsplit.pkl (required when split="mechsplit")

    Args:
        split: "standard" for CLEAN train/new392+price149, or "mechsplit"
            for mechanism-clustered train/test.
    """
    logger.info("Loading data from processed directory: %s (split=%s)", processed_dir, split)

    clean_records = _load_pickle(processed_dir / 'clean_records.pkl')
    ec_mapping = _load_pickle(processed_dir / 'ec_mapping.pkl')
    all_structures = _load_pickle(processed_dir / 'all_structures.pkl')
    all_cofactors = _load_pickle(processed_dir / 'all_cofactors.pkl')

    # Embeddings — try lazy .pt dir first, then pickle
    embed_pt_dir = config.get('data', {}).get('ec', {}).get('embed_pt_dir')
    if embed_pt_dir is not None:
        full_pt_dir = project_root / embed_pt_dir
        if full_pt_dir.is_dir():
            logger.info("Using lazy embedding loading from %s", full_pt_dir)
            all_embeddings = LazyEmbeddingDict(str(full_pt_dir))
        else:
            logger.info("embed_pt_dir not found, loading all_embeddings.pkl")
            all_embeddings = _load_pickle(processed_dir / 'all_embeddings.pkl')
    else:
        all_embeddings = _load_pickle(processed_dir / 'all_embeddings.pkl')

    ec_to_idx = ec_mapping['ec_to_idx']
    num_classes = ec_mapping['num_classes']

    # Determine embedding dim from a sample
    sample_key = next(iter(all_embeddings.keys()))
    input_dim = all_embeddings[sample_key].shape[-1]

    # Build entry -> (sequence, ec_idx) lookup from clean_records
    entry_lookup = {}
    for rec in clean_records:
        entry = rec['entry']
        if entry in entry_lookup:
            continue
        ec_list = [ec.strip() for ec in rec['ec'].split(';') if ec.strip()]
        if not ec_list or ec_list[0] not in ec_to_idx:
            continue
        if entry not in all_structures or entry not in all_embeddings:
            continue
        entry_lookup[entry] = (rec['sequence'], ec_to_idx[ec_list[0]])

    if split in ("mechsplit", "mechsplit_expanded"):
        train_data, test_data = _build_mechsplit_dicts(
            processed_dir, entry_lookup,
            expanded=(split == "mechsplit_expanded"),
        )
    else:
        train_data, test_data = _build_standard_dicts(
            clean_records, entry_lookup,
        )

    train_ratio = config.get('data', {}).get('ec', {}).get('train_ratio', 0.8)

    # Build datasets
    train_val_dataset = EnzymeForgeDataset(
        data_dict=train_data,
        embed_dict=all_embeddings,
        struct_dict=all_structures,
        cofactor_dict=all_cofactors,
    )

    test_dataset = EnzymeForgeDataset(
        data_dict=test_data,
        embed_dict=all_embeddings,
        struct_dict=all_structures,
        cofactor_dict=all_cofactors,
    )

    # Train/val split
    train_size = int(train_ratio * len(train_val_dataset))
    val_size = len(train_val_dataset) - train_size

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_dataset, val_dataset = random_split(
        train_val_dataset, [train_size, val_size], generator=generator,
    )

    num_workers = config.get('train', {}).get('num_workers', 0)
    persistent = num_workers > 0

    loaders = {
        'train': DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            collate_fn=enzymeforge_collate_fn, pin_memory=True,
            num_workers=num_workers, persistent_workers=persistent,
        ),
        'val': DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            collate_fn=enzymeforge_collate_fn, pin_memory=True,
            num_workers=num_workers, persistent_workers=persistent,
        ),
        'test': DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            collate_fn=enzymeforge_collate_fn, pin_memory=True,
            num_workers=num_workers, persistent_workers=persistent,
        ),
        'num_ec_classes': num_classes,
        'input_dim': input_dim,
    }

    logger.info(
        "DataLoaders created (processed) — train: %d, val: %d, test: %d "
        "(batch_size=%d, num_ec_classes=%d, input_dim=%d)",
        len(train_dataset), len(val_dataset), len(test_dataset),
        batch_size, num_classes, input_dim,
    )

    return loaders


def _build_standard_dicts(clean_records, entry_lookup):
    """Build train/test data dicts for the standard CLEAN split.

    Train = records with split=='train', Test = new392 + price149.

    Returns:
        (train_data, test_data) dicts of {entry: (sequence, ec_idx)}.
    """
    train_data = {}
    test_data = {}

    for rec in clean_records:
        entry = rec['entry']
        if entry not in entry_lookup:
            continue
        rec_split = rec['split']

        if rec_split == 'train':
            if entry not in train_data:
                train_data[entry] = entry_lookup[entry]
        elif rec_split in ('new392', 'price149'):
            if entry not in test_data:
                test_data[entry] = entry_lookup[entry]

    logger.info("Standard split — train: %d, test: %d", len(train_data), len(test_data))
    return train_data, test_data


def _build_mechsplit_dicts(processed_dir, entry_lookup, expanded=False):
    """Build train/test data dicts for the MechSplit benchmark.

    Reads mechsplit.pkl (or mechsplit_expanded_*.pkl) which contains
    train_entries and test_entries (lists of protein IDs clustered by
    catalytic mechanism similarity).

    Args:
        processed_dir: Path to processed data directory.
        entry_lookup: Dict of {entry_id: (sequence, ec_idx)}.
        expanded: If True, look for expanded mechsplit files first.
            Tries mechsplit_expanded_all_safe.pkl, then
            mechsplit_expanded_ec_match.pkl, then mechsplit.pkl.

    Returns:
        (train_data, test_data) dicts of {entry: (sequence, ec_idx)}.
    """
    # Try expanded files first when requested
    mechsplit_path = processed_dir / 'mechsplit.pkl'
    if expanded:
        for variant in ['mechsplit_expanded_all_safe.pkl',
                        'mechsplit_expanded_ec_match.pkl']:
            candidate = processed_dir / variant
            if candidate.exists():
                mechsplit_path = candidate
                logger.info("Using expanded MechSplit: %s", candidate.name)
                break

    mechsplit = _load_pickle(mechsplit_path)

    train_entries = mechsplit['train_entries']
    test_entries = mechsplit['test_entries']

    train_data = {e: entry_lookup[e] for e in train_entries if e in entry_lookup}
    test_data = {e: entry_lookup[e] for e in test_entries if e in entry_lookup}

    stats = mechsplit.get('stats', {})
    if 'expansion_mode' in stats:
        logger.info(
            "MechSplit (expanded %s) — train: %d/%d matched, test: %d/%d matched "
            "(original: %d, added: %d)",
            stats['expansion_mode'],
            len(train_data), len(train_entries), len(test_data), len(test_entries),
            stats.get('original_train', '?'), stats.get('added_entries', '?'),
        )
    else:
        logger.info(
            "MechSplit — train: %d/%d matched, test: %d/%d matched",
            len(train_data), len(train_entries), len(test_data), len(test_entries),
        )
    return train_data, test_data


# ---------------------------------------------------------------------------
# Legacy pre-split pickle loader
# ---------------------------------------------------------------------------

def _create_from_legacy(config, project_root, batch_size, seed):
    """Build DataLoaders from legacy pre-split pickle files."""
    ec_config = config['data']['ec']
    train_ratio = ec_config.get('train_ratio', 0.8)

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

    num_workers = config.get('train', {}).get('num_workers', 0)
    persistent = num_workers > 0

    loaders = {
        'train': DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            collate_fn=enzymeforge_collate_fn, pin_memory=True,
            num_workers=num_workers, persistent_workers=persistent,
        ),
        'val': DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            collate_fn=enzymeforge_collate_fn, pin_memory=True,
            num_workers=num_workers, persistent_workers=persistent,
        ),
        'test': DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            collate_fn=enzymeforge_collate_fn, pin_memory=True,
            num_workers=num_workers, persistent_workers=persistent,
        ),
    }

    logger.info(
        "DataLoaders created (legacy) — train: %d, val: %d, test: %d (batch_size=%d)",
        len(train_dataset), len(val_dataset), len(test_dataset), batch_size,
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
