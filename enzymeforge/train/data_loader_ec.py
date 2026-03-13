"""EnzymeForge data loader for EC number prediction with cofactor features.

Unlike data_loader.py, this module does NOT load data at module level.
Use ``create_dataloaders(config_path)`` to build train/val/test loaders on demand.
"""

import logging
import pickle

import torch
import yaml
from pathlib import Path
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, random_split

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from enzymeforge.utils.features_extractors import align_embedding_to_structure

logger = logging.getLogger(__name__)

COFACTOR_DIM = 21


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
        structure = torch.tensor(structure_raw, dtype=torch.float32)

        # Align embedding to PDB-resolved region
        aligned_embedding = align_embedding_to_structure(embedding, seq, pdb_seq)

        seq_len = structure.shape[0]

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

    EC labels are global (per-protein) scalars and simply stacked.

    Returns:
        padded_embeddings: ``[B, max_L, D]``
        ec_labels: ``[B]`` integer class indices
        padded_masks: ``[B, max_L]``
        padded_structures: ``[B, max_L, 5, 3]``
        padded_cofactors: ``[B, max_L, COFACTOR_DIM]``
    """
    embeddings, ec_labels, masks, structures, cofactors = zip(*batch)

    padded_embeddings = pad_sequence(embeddings, batch_first=True)
    padded_masks = pad_sequence(masks, batch_first=True)
    padded_structures = pad_sequence(structures, batch_first=True)
    padded_cofactors = pad_sequence(cofactors, batch_first=True)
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
    train_val_embed = _load_pickle(project_root / ec_config['train_val_embed_path'])
    train_val_struct = _load_pickle(project_root / ec_config['train_val_struct_path'])

    test_data = _load_pickle(project_root / ec_config['test_path'])
    test_embed = _load_pickle(project_root / ec_config['test_embed_path'])
    test_struct = _load_pickle(project_root / ec_config['test_struct_path'])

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
