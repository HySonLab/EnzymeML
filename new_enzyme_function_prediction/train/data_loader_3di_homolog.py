"""Data loaders for 3Di and homolog feature experiments (exp 5-8).

Wraps the base EnzymeForgeDataset, appending 3Di tokens and/or homolog
EC histograms to the standard 5-tuple.

Returns 7-tuple: (embedding, ec_label, mask, structure, cofactor, 3di_tokens, homolog_hist)
"""

import logging
import os
import pickle

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from enzymeforge.train.data_loader_ec import (
    EnzymeForgeDataset, create_dataloaders, _resize_features,
)

logger = logging.getLogger(__name__)

THREE_DI_VOCAB = "ACDEFGHIKLMNPQRSTVWY"
THREE_DI_CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(THREE_DI_VOCAB)}  # 0 = padding
THREE_DI_VOCAB_SIZE = len(THREE_DI_VOCAB) + 1  # 21 (0=pad, 1-20=tokens)
HOMOLOG_DIM = 5106  # num EC classes


class ThreeDiHomologDataset(torch.utils.data.Dataset):
    """Wraps EnzymeForgeDataset, appending 3Di and homolog features.

    Args:
        base_dataset: An EnzymeForgeDataset instance.
        threedi_dict: {protein_id: "3di_string"} or None.
        homolog_dict: {protein_id: np.array[5106]} or None.
    """

    def __init__(self, base_dataset, threedi_dict=None, homolog_dict=None):
        self.base = base_dataset
        self.threedi_dict = threedi_dict or {}
        self.homolog_dict = homolog_dict or {}

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        embedding, ec_label, mask, structure, cofactor = self.base[idx]
        seq_len = structure.shape[0]
        protein_id = self.base.items[idx][0]

        # 3Di tokens → integer tensor [L]
        threedi_str = self.threedi_dict.get(protein_id, "")
        if threedi_str:
            tokens = [THREE_DI_CHAR_TO_IDX.get(c, 0) for c in threedi_str]
            threedi = torch.tensor(tokens, dtype=torch.long)
            if threedi.shape[0] != seq_len:
                # Resize: truncate or pad with 0
                if threedi.shape[0] > seq_len:
                    threedi = threedi[:seq_len]
                else:
                    threedi = torch.cat([threedi,
                        torch.zeros(seq_len - threedi.shape[0], dtype=torch.long)])
        else:
            threedi = torch.zeros(seq_len, dtype=torch.long)

        # Homolog EC histogram → [5106] float tensor
        homolog = self.homolog_dict.get(protein_id)
        if homolog is not None:
            if not isinstance(homolog, torch.Tensor):
                homolog = torch.tensor(homolog, dtype=torch.float32)
            else:
                homolog = homolog.float()
            # Normalize to sum=1 (probability distribution)
            total = homolog.sum()
            if total > 0:
                homolog = homolog / total
        else:
            homolog = torch.zeros(HOMOLOG_DIM, dtype=torch.float32)

        return embedding, ec_label, mask, structure, cofactor, threedi, homolog


def collate_fn_3di_homolog(batch):
    """Pad 7-tuple batches."""
    embeddings, ec_labels, masks, structures, cofactors, threedis, homologs = zip(*batch)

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

    def _pad_1d(tensors, target_len):
        """Pad 1D integer tensors (3Di tokens)."""
        padded = []
        for t in tensors:
            if t.shape[0] < target_len:
                t = torch.cat([t, torch.zeros(target_len - t.shape[0], dtype=t.dtype)])
            elif t.shape[0] > target_len:
                t = t[:target_len]
            padded.append(t)
        return torch.stack(padded, dim=0)

    return (
        _pad_to(embeddings, max_len),
        torch.stack(ec_labels, dim=0),
        _pad_to(masks, max_len),
        _pad_to(structures, max_len),
        _pad_to(cofactors, max_len),
        _pad_1d(threedis, max_len),      # [B, L] long
        torch.stack(homologs, dim=0),     # [B, 5106] float (global, no padding needed)
    )


def create_dataloaders_3di_homolog(config_path, split="standard",
                                   threedi_path=None, homolog_path=None):
    """Create data loaders with 3Di and/or homolog features.

    Uses create_dataloaders() to build the base loaders, then wraps
    datasets with ThreeDiHomologDataset.
    """
    # Load optional feature dicts
    threedi_dict = None
    if threedi_path and os.path.exists(threedi_path):
        logger.info("Loading 3Di tokens from %s", threedi_path)
        with open(threedi_path, "rb") as f:
            threedi_dict = pickle.load(f)
        logger.info("Loaded 3Di for %d proteins", len(threedi_dict))

    homolog_dict = None
    if homolog_path and os.path.exists(homolog_path):
        logger.info("Loading homolog histograms from %s", homolog_path)
        with open(homolog_path, "rb") as f:
            homolog_dict = pickle.load(f)
        logger.info("Loaded homolog features for %d proteins", len(homolog_dict))

    # Build base loaders (v1 pipeline)
    base_loaders = create_dataloaders(config_path, split=split)
    num_ec_classes = base_loaders.pop("num_ec_classes")
    input_dim = base_loaders.pop("input_dim")

    bs = 4  # match config
    num_workers = 0

    result = {
        "num_ec_classes": num_ec_classes,
        "input_dim": input_dim,
    }

    for key in ["train", "val", "test"]:
        if key not in base_loaders:
            continue
        base_loader = base_loaders[key]
        base_dataset = base_loader.dataset

        wrapped = ThreeDiHomologDataset(base_dataset, threedi_dict, homolog_dict)

        result[key] = DataLoader(
            wrapped,
            batch_size=bs,
            shuffle=(key == "train"),
            collate_fn=collate_fn_3di_homolog,
            pin_memory=True,
            num_workers=num_workers,
        )

    logger.info("3Di/Homolog DataLoaders created — train: %d, val: %d, test: %d",
                len(result["train"].dataset) if "train" in result else 0,
                len(result["val"].dataset) if "val" in result else 0,
                len(result["test"].dataset) if "test" in result else 0)

    return result
