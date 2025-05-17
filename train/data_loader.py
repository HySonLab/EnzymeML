import torch
import torch.nn as nn
from torch.utils.data import Dataset
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.features_extractors import FeatureExtractor, align_embedding_to_structure
from torch.utils.data import DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence
import pandas as pd
import numpy as np
import yaml
import pickle


# Load config
def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

config = load_config('configs/configs.yaml')

class EnzymeActiveSiteDataset(Dataset):
    def __init__(self, data_dict, embed_dict, struct_dict, embed_dim=config['embedding_dim']):
        """
        Args:
            data_dict: Dictionary {id: [sequence, label_array]}
            embedding_func: function to get embedding tensor from sequence (returns tensor [1, L, D])
        """
        self.data = list(data_dict.items())
        self.embed_dict = embed_dict
        self.embed_dim = embed_dim
        self.struct_dict = struct_dict

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        id_, (seq, label_arr) = self.data[idx]
        embedding = self.embed_dict[id_].to(config['device'])
        structure, pdb_seq = self.struct_dict[id_]
        structure = torch.tensor(structure, dtype=torch.float32).to(config['device'])
        embedding = align_embedding_to_structure(embedding, seq, pdb_seq)
        label = torch.tensor(label_arr, dtype=torch.float32).to(config['device'])  # shape [L]
        label = align_embedding_to_structure(label, seq, pdb_seq)
        mask = torch.ones_like(label).to(config['device'])  # 1 for valid tokens

        return embedding, label, mask, structure


def enzyme_collate_fn(batch):
    """
    Collate function to pad variable-length sequences for batching.
    Args:
        batch: list of (embedding, label, mask) tuples
    Returns:
        padded_embedding: (B, max_len, D)
        padded_labels: (B, max_len)
        padded_mask: (B, max_len)
    """
    embeddings, labels, masks, structures = zip(*batch)

    # Pad to max sequence length in batch
    padded_embedding = pad_sequence(embeddings, batch_first=True)  # shape: [B, max_len, D]
    padded_labels = pad_sequence(labels, batch_first=True)         # shape: [B, max_len]
    padded_mask = pad_sequence(masks, batch_first=True)            # shape: [B, max_len]
    padded_structures = pad_sequence(structures, batch_first=True)  # shape: [B, max_len]

    return padded_embedding, padded_labels, padded_mask, padded_structures

# Load pkl file to data dict
active_site_train_val_dict = pd.read_pickle(config['data']['active_sites']['train_val_path'])
active_site_test_dict = pd.read_pickle(config['data']['active_sites']['test_path'])

# Load pkl file to embed dict
active_site_train_val_embed_dict = pd.read_pickle(config['data']['active_sites']['train_val_embed_path'])
active_site_test_embed_dict = pd.read_pickle(config['data']['active_sites']['test_embed_path'])

# Load npz file to struct dict
with open(config['data']['active_sites']['train_val_struct_path'], "rb") as f:
    active_site_train_val_struct_dict = pickle.load(f)
with open(config['data']['active_sites']['test_struct_path'], "rb") as f:
    active_site_test_struct_dict = pickle.load(f)

# Train val dataset
train_val_dataset = EnzymeActiveSiteDataset(data_dict=active_site_train_val_dict, embed_dict=active_site_train_val_embed_dict, struct_dict=active_site_train_val_struct_dict)
train_size = int(config['data']['active_sites']['train_ratio'] * len(train_val_dataset))
val_size = len(train_val_dataset) - train_size
train_dataset, val_dataset = random_split(train_val_dataset, [train_size, val_size])

# Test dataset
test_dataset = EnzymeActiveSiteDataset(data_dict=active_site_test_dict, embed_dict=active_site_test_embed_dict, struct_dict=active_site_test_struct_dict)

# Train, val and test data loaders
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=enzyme_collate_fn)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=enzyme_collate_fn)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, collate_fn=enzyme_collate_fn)