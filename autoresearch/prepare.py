"""
Fixed data preparation and evaluation for EnzymeForge autoresearch.
DO NOT MODIFY this file. It contains the fixed evaluation harness and data loading.

Usage:
    python prepare.py                          # verify data exists
    python prepare.py --time-budget 900        # set 15-min experiments
"""

import os
import sys
import pickle
import argparse
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, random_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET = int(os.environ.get("ENZYMEFORGE_TIME_BUDGET", 900))  # 15 min default
SEED = 42
COFACTOR_DIM = 21
CA_ATOM_INDEX = 1  # Backbone: N=0, CA=1, C=2, O=3, R-group=4


def get_device():
    """Auto-detect best available device: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

# ---------------------------------------------------------------------------
# Paths — resolve relative to EnzymeML project root
# ---------------------------------------------------------------------------

ENZYMEML_ROOT = Path(__file__).parent.parent
CONFIG_PATH = ENZYMEML_ROOT / "enzymeforge" / "configs" / "enzymeforge_config.yaml"


def load_config():
    """Load the EnzymeForge YAML config."""
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Config not found: {CONFIG_PATH}")
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Feature utilities (fixed)
# ---------------------------------------------------------------------------

def get_adjacency_matrix(structure, threshold=8.0):
    """Build binary adjacency from CA-CA distances. [B, L, 5, 3] -> [B, L, L]."""
    ca_coords = structure[:, :, CA_ATOM_INDEX, :]
    nan_mask = torch.isnan(ca_coords).any(dim=-1)
    safe_coords = torch.where(
        nan_mask.unsqueeze(-1),
        torch.full_like(ca_coords, 1e6),
        ca_coords,
    )
    distances = torch.cdist(safe_coords, safe_coords)
    adjacency = (distances < threshold).float()
    row_valid = (~nan_mask).float()
    valid_mask = row_valid.unsqueeze(-1) * row_valid.unsqueeze(-2)
    return adjacency * valid_mask


def align_embedding_to_structure(embedding, seq, pdb_seq):
    """Align embedding tensor to match PDB structure length."""
    target_len = len(pdb_seq)
    source_len = embedding.shape[0]

    if source_len == target_len:
        return embedding.clone()

    offset = seq.find(pdb_seq)
    if offset >= 0 and offset + target_len <= source_len:
        return embedding[offset:offset + target_len].clone()

    reverse_offset = pdb_seq.find(seq)
    if reverse_offset >= 0:
        pad_before = max(reverse_offset, 0)
        pad_after = max(target_len - source_len - pad_before, 0)
        if embedding.dim() == 1:
            return F.pad(embedding, (pad_before, pad_after))
        return F.pad(embedding, (0, 0, pad_before, pad_after))

    if source_len > target_len:
        return embedding[:target_len].clone()

    if embedding.dim() == 1:
        return F.pad(embedding, (0, target_len - source_len))
    return F.pad(embedding, (0, 0, 0, target_len - source_len))


# ---------------------------------------------------------------------------
# Dataset and DataLoader (fixed)
# ---------------------------------------------------------------------------

def _intersect_keys(*dicts):
    if not dicts:
        return []
    common = set(dicts[0].keys())
    for d in dicts[1:]:
        common &= set(d.keys())
    return sorted(common)


def _resize_features(features, target_len):
    current_len = features.shape[0]
    if current_len == target_len:
        return features.clone()
    if current_len > target_len:
        return features[:target_len].clone()
    padding = torch.zeros(
        target_len - current_len, features.shape[1], dtype=features.dtype,
    )
    return torch.cat([features, padding], dim=0)


class EnzymeForgeDataset(Dataset):
    """Dataset for EC prediction with cofactor features."""

    def __init__(self, data_dict, embed_dict, struct_dict, cofactor_dict=None):
        valid_ids = _intersect_keys(data_dict, embed_dict, struct_dict)
        self.items = [(pid, data_dict[pid]) for pid in valid_ids]
        self.embed_dict = embed_dict
        self.struct_dict = struct_dict
        self.cofactor_dict = cofactor_dict if cofactor_dict is not None else {}
        logger.info("Dataset: %d samples", len(self.items))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        protein_id, (seq, ec_label) = self.items[idx]
        embedding = self.embed_dict[protein_id]
        if not isinstance(embedding, torch.Tensor):
            embedding = torch.tensor(embedding, dtype=torch.float32)
        structure_raw, pdb_seq = self.struct_dict[protein_id]
        structure = torch.tensor(structure_raw, dtype=torch.float32)
        aligned_embedding = align_embedding_to_structure(embedding, seq, pdb_seq)
        seq_len = structure.shape[0]
        ec_label_tensor = torch.tensor(ec_label, dtype=torch.long)
        mask = torch.ones(seq_len, dtype=torch.float32)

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


def collate_fn(batch):
    """Pad variable-length tensors for batching."""
    embeddings, ec_labels, masks, structures, cofactors = zip(*batch)
    return (
        pad_sequence(embeddings, batch_first=True),
        torch.stack(ec_labels, dim=0),
        pad_sequence(masks, batch_first=True),
        pad_sequence(structures, batch_first=True),
        pad_sequence(cofactors, batch_first=True),
    )


def _load_pickle(path):
    filepath = Path(path)
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")
    logger.info("Loading %s", filepath)
    with open(filepath, "rb") as f:
        return pickle.load(f)


def create_dataloaders(batch_size=4):
    """Build train, val, test DataLoaders from config.

    Returns dict with keys 'train', 'val', 'test', plus 'num_ec_classes' and 'input_dim'.
    """
    config = load_config()
    project_root = ENZYMEML_ROOT

    ec_config = config["data"]["ec"]
    train_ratio = ec_config.get("train_ratio", 0.8)

    train_val_data = _load_pickle(project_root / ec_config["train_val_path"])
    train_val_embed = _load_pickle(project_root / ec_config["train_val_embed_path"])
    train_val_struct = _load_pickle(project_root / ec_config["train_val_struct_path"])

    test_data = _load_pickle(project_root / ec_config["test_path"])
    test_embed = _load_pickle(project_root / ec_config["test_embed_path"])
    test_struct = _load_pickle(project_root / ec_config["test_struct_path"])

    # Cofactor features (optional)
    cofactor_config = config.get("data", {}).get("cofactor", {})
    features_path = cofactor_config.get("features_path")
    cofactor_dict = None
    if features_path:
        full_path = project_root / features_path
        if full_path.exists():
            cofactor_dict = _load_pickle(full_path)
        else:
            logger.warning("Cofactor features not found: %s", full_path)

    train_val_dataset = EnzymeForgeDataset(
        train_val_data, train_val_embed, train_val_struct, cofactor_dict,
    )
    test_dataset = EnzymeForgeDataset(
        test_data, test_embed, test_struct, cofactor_dict,
    )

    train_size = int(train_ratio * len(train_val_dataset))
    val_size = len(train_val_dataset) - train_size
    generator = torch.Generator().manual_seed(SEED)
    train_dataset, val_dataset = random_split(
        train_val_dataset, [train_size, val_size], generator=generator,
    )

    num_ec_classes = config["model"]["num_ec_classes"]
    input_dim = config["sequence_encoder"]["input_dim"]

    loaders = {
        "train": DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            collate_fn=collate_fn, num_workers=0,
            pin_memory=torch.cuda.is_available(),
        ),
        "val": DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=0,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=0,
            pin_memory=torch.cuda.is_available(),
        ),
        "num_ec_classes": num_ec_classes,
        "input_dim": input_dim,
    }

    logger.info(
        "DataLoaders: train=%d, val=%d, test=%d (batch=%d, classes=%d, input_dim=%d)",
        len(train_dataset), len(val_dataset), len(test_dataset),
        batch_size, num_ec_classes, input_dim,
    )
    return loaders


# ---------------------------------------------------------------------------
# Evaluation (DO NOT CHANGE — this is the fixed metric)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_macro_f1(model, loader, device, num_ec_classes):
    """Compute macro-F1 on a DataLoader. This is the ground truth metric.

    Returns dict with macro_f1, f1_max, accuracy, top_k, val_loss.
    """
    model.eval()
    all_logits = []
    all_targets = []
    total_loss = 0.0

    for embeddings, ec_labels, mask, structure, cofactor in loader:
        embeddings = embeddings.to(device)
        ec_labels = ec_labels.to(device)
        mask = mask.to(device).float()
        structure = structure.to(device).float()
        cofactor = cofactor.to(device).float()

        structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
        adj = get_adjacency_matrix(structure)

        logits = model(embeddings, structure, adj, cofactor, mask.bool())
        loss = F.cross_entropy(logits, ec_labels)
        total_loss += loss.item()

        all_logits.append(logits.cpu())
        all_targets.append(ec_labels.cpu())

    all_logits = torch.cat(all_logits)
    all_targets = torch.cat(all_targets)
    preds = all_logits.argmax(dim=-1)
    accuracy = (preds == all_targets).float().mean().item()

    f1_scores = []
    for c in range(num_ec_classes):
        tp = ((preds == c) & (all_targets == c)).float().sum()
        fp = ((preds == c) & (all_targets != c)).float().sum()
        fn = ((preds != c) & (all_targets == c)).float().sum()
        precision = tp / (tp + fp).clamp(min=1e-8)
        recall = tp / (tp + fn).clamp(min=1e-8)
        f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-8)
        f1_scores.append(f1.item())

    macro_f1 = sum(f1_scores) / max(len(f1_scores), 1)

    top_k = {}
    for k in [1, 3, 5]:
        if k <= num_ec_classes:
            top_k_preds = all_logits.topk(k, dim=-1).indices
            hits = (top_k_preds == all_targets.unsqueeze(-1)).any(dim=-1).float().mean().item()
            top_k[f"top_{k}"] = round(hits, 4)

    avg_loss = total_loss / max(len(loader), 1)

    return {
        "macro_f1": round(macro_f1, 6),
        "f1_max": round(max(f1_scores) if f1_scores else 0.0, 6),
        "accuracy": round(accuracy, 6),
        "val_loss": round(avg_loss, 6),
        **top_k,
    }


# ---------------------------------------------------------------------------
# Main — verify data exists
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify EnzymeForge data for autoresearch")
    parser.add_argument("--time-budget", type=int, default=900,
                        help="Time budget per experiment in seconds (default: 900 = 15 min)")
    args = parser.parse_args()

    print(f"EnzymeML root: {ENZYMEML_ROOT}")
    print(f"Config path: {CONFIG_PATH}")
    print(f"Time budget: {args.time_budget}s ({args.time_budget / 60:.0f} min)")
    print()

    try:
        loaders = create_dataloaders(batch_size=4)
        print(f"\nData verified successfully!")
        print(f"  Train samples: {len(loaders['train'].dataset)}")
        print(f"  Val samples:   {len(loaders['val'].dataset)}")
        print(f"  Test samples:  {len(loaders['test'].dataset)}")
        print(f"  EC classes:    {loaders['num_ec_classes']}")
        print(f"  Input dim:     {loaders['input_dim']}")

        # Verify a batch loads correctly
        batch = next(iter(loaders["train"]))
        emb, ec, mask, struct, cof = batch
        print(f"\nSample batch shapes:")
        print(f"  embeddings:  {emb.shape}")
        print(f"  ec_labels:   {ec.shape}")
        print(f"  mask:        {mask.shape}")
        print(f"  structure:   {struct.shape}")
        print(f"  cofactor:    {cof.shape}")
        print("\nReady to train! Run: python train.py")

    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("\nPlease run the data preparation pipeline first:")
        print("  cd EnzymeML && python -m enzymeforge.data.prepare_ec_data")
        sys.exit(1)
