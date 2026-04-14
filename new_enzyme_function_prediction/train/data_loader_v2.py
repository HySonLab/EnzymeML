"""V2 data loader: wraps EnzymeForge's data loader, adds active site features.

Does NOT modify enzymeforge/. Instead, wraps the existing Dataset and collate
to inject the 6th element (active site features [L, 5]).

Usage:
    from new_enzyme_function_prediction.train.data_loader_v2 import create_dataloaders_v2
    loaders = create_dataloaders_v2(config_path, split="standard",
                                    active_site_path="new_enzyme_function_prediction/data/active_site_features.pkl")
"""

import logging
import pickle
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, random_split

from enzymeforge.train.data_loader_ec import (
    EnzymeForgeDataset,
    _load_config,
    _load_pickle,
    _resize_features,
    _create_from_processed,
    LazyEmbeddingDict,
    _intersect_keys,
    _build_standard_dicts,
    _build_mechsplit_dicts,
    COFACTOR_DIM,
)
from enzymeforge.utils.features_extractors import align_embedding_to_structure

logger = logging.getLogger(__name__)

ACTIVE_SITE_DIM = 5


class ActiveSiteDataset(Dataset):
    """Wraps EnzymeForgeDataset, appending active site features as 6th element.

    Delegates all sample loading to the underlying EnzymeForgeDataset,
    then looks up and appends active site features [L, 5] per protein.

    Args:
        base_dataset: An EnzymeForgeDataset instance.
        active_site_dict: {protein_id: ndarray/tensor [L, 5]}, or None.
    """

    def __init__(self, base_dataset, active_site_dict=None):
        self.base = base_dataset
        self.active_site_dict = active_site_dict or {}

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        # Get the 5-tuple from the original dataset
        embedding, ec_label, mask, structure, cofactor = self.base[idx]
        seq_len = structure.shape[0]

        # Get protein ID for active site lookup
        protein_id = self.base.items[idx][0]

        # Active site features
        active_site = self.active_site_dict.get(protein_id)
        if active_site is None:
            active_site = torch.zeros(seq_len, ACTIVE_SITE_DIM, dtype=torch.float32)
        else:
            if not isinstance(active_site, torch.Tensor):
                active_site = torch.tensor(active_site, dtype=torch.float32)
            else:
                active_site = active_site.float()
            if active_site.shape[0] != seq_len:
                active_site = _resize_features(active_site, seq_len)
            # Channel layout from active_site.py:
            #   0 is_catalytic [0,1], 1 is_binding [0,1],
            #   2 dist_to_nearest_active (raw Å with 999 sentinel — NOT normalized),
            #   3 proximity = exp(-ch2/6) [0,1], 4 confidence [0,1].
            # Zero out ch2: its raw scale (mean ~163, sentinel 999) swamps the
            # Linear(5,256) projection and destroys training. Ch3 already
            # encodes the same distance info in normalized form.
            active_site = active_site.clone()
            active_site[:, 2] = 0.0

        return embedding, ec_label, mask, structure, cofactor, active_site


def collate_fn_v2(batch):
    """Pad 6-tuple batches (adds active site padding to the original collate)."""
    embeddings, ec_labels, masks, structures, cofactors, active_sites = zip(*batch)

    max_len = max(
        max(e.shape[0] for e in embeddings),
        max(s.shape[0] for s in structures),
        max(m.shape[0] for m in masks),
        max(c.shape[0] for c in cofactors),
    )

    def _pad_to(tensors, target_len):
        padded = []
        for t in tensors:
            if t.shape[0] < target_len:
                pad_shape = (target_len - t.shape[0], *t.shape[1:])
                t = torch.cat([t, torch.zeros(pad_shape, dtype=t.dtype)], dim=0)
            padded.append(t)
        return torch.stack(padded, dim=0)

    return (
        _pad_to(embeddings, max_len),
        torch.stack(ec_labels, dim=0),
        _pad_to(masks, max_len),
        _pad_to(structures, max_len),
        _pad_to(cofactors, max_len),
        _pad_to(active_sites, max_len),
    )


def create_dataloaders_v2(config_path, batch_size=None, split="standard",
                          active_site_path=None):
    """Build v2 DataLoaders with active site features.

    Wraps the original enzymeforge data loading, then wraps the datasets
    with ActiveSiteDataset to inject the 6th element.

    Args:
        config_path: Path to enzymeforge_config.yaml.
        batch_size: Override batch size from config.
        split: "standard" or "mechsplit".
        active_site_path: Path to active_site_features.pkl (relative to project root).

    Returns:
        Dict with 'train', 'val', 'test' DataLoaders, plus 'num_ec_classes'
        and 'input_dim'.
    """
    config = _load_config(config_path)
    project_root = Path(config_path).resolve().parent.parent.parent
    train_config = config['train']
    bs = batch_size if batch_size is not None else train_config['batch_size']
    seed = train_config.get('seed', 42)

    # Load active site features
    all_active_sites = None
    if active_site_path:
        full_path = project_root / active_site_path
        if full_path.exists():
            logger.info("Loading active site features from %s", full_path)
            with open(full_path, 'rb') as f:
                all_active_sites = pickle.load(f)
            logger.info("Loaded active site features for %d proteins", len(all_active_sites))
        else:
            logger.warning("Active site features not found: %s", full_path)

    # Load base data using the original enzymeforge loader internals
    processed_dir = config.get('data', {}).get('processed_dir')
    full_processed_dir = project_root / processed_dir

    clean_records = _load_pickle(full_processed_dir / 'clean_records.pkl')
    ec_mapping = _load_pickle(full_processed_dir / 'ec_mapping.pkl')
    all_structures = _load_pickle(full_processed_dir / 'all_structures.pkl')
    all_cofactors = _load_pickle(full_processed_dir / 'all_cofactors.pkl')

    # Embeddings
    embed_pt_dir = config.get('data', {}).get('ec', {}).get('embed_pt_dir')
    if embed_pt_dir:
        full_pt_dir = project_root / embed_pt_dir
        if full_pt_dir.is_dir():
            all_embeddings = LazyEmbeddingDict(str(full_pt_dir))
        else:
            all_embeddings = _load_pickle(full_processed_dir / 'all_embeddings.pkl')
    else:
        all_embeddings = _load_pickle(full_processed_dir / 'all_embeddings.pkl')

    ec_to_idx = ec_mapping['ec_to_idx']
    num_classes = ec_mapping['num_classes']

    sample_key = next(iter(all_embeddings.keys()))
    input_dim = all_embeddings[sample_key].shape[-1]

    # Build entry lookup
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
            full_processed_dir, entry_lookup,
            expanded=(split == "mechsplit_expanded"),
        )
    else:
        train_data, test_data = _build_standard_dicts(clean_records, entry_lookup)

    train_ratio = config.get('data', {}).get('ec', {}).get('train_ratio', 0.8)

    # Build base datasets (original 5-tuple)
    base_train_val = EnzymeForgeDataset(
        data_dict=train_data, embed_dict=all_embeddings,
        struct_dict=all_structures, cofactor_dict=all_cofactors,
    )
    base_test = EnzymeForgeDataset(
        data_dict=test_data, embed_dict=all_embeddings,
        struct_dict=all_structures, cofactor_dict=all_cofactors,
    )

    # Wrap with active site features (6-tuple)
    train_val_dataset = ActiveSiteDataset(base_train_val, all_active_sites)
    test_dataset = ActiveSiteDataset(base_test, all_active_sites)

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
            train_dataset, batch_size=bs, shuffle=True,
            collate_fn=collate_fn_v2, pin_memory=True,
            num_workers=num_workers, persistent_workers=persistent,
        ),
        'val': DataLoader(
            val_dataset, batch_size=bs, shuffle=False,
            collate_fn=collate_fn_v2, pin_memory=True,
            num_workers=num_workers, persistent_workers=persistent,
        ),
        'test': DataLoader(
            test_dataset, batch_size=bs, shuffle=False,
            collate_fn=collate_fn_v2, pin_memory=True,
            num_workers=num_workers, persistent_workers=persistent,
        ),
        'num_ec_classes': num_classes,
        'input_dim': input_dim,
    }

    logger.info(
        "V2 DataLoaders created — train: %d, val: %d, test: %d "
        "(active_sites: %s, split: %s)",
        len(train_dataset), len(val_dataset), len(test_dataset),
        "loaded" if all_active_sites else "zeros", split,
    )
    return loaders
