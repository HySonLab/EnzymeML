import torch
import torch.nn.functional as F
from data_loader import test_loader
from tqdm import tqdm
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models import ActiveSitePredictor
from utils.features_extractors import get_adjacency_matrix
import yaml

# Load config
def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

config = load_config('configs/configs.yaml')

batch_size = config['train']['active_sites']['batch_size']
device = config['device']
save_path = config['train']['active_sites']['save_path']

# Load model
embedding_dim = config['model']['active_sites']['embedding_dim']
num_heads = config['model']['active_sites']['num_heads']
query_dim = config['model']['active_sites']['query_dim']

model = ActiveSitePredictor(input_dim=1152, embed_dim=embedding_dim, num_heads=num_heads)

# Attempt to load the model state with strict=False and print any mismatches
try:
    checkpoint = torch.load(save_path, map_location=device)
    model.load_state_dict(checkpoint, strict=False)
    print("Model loaded successfully.")
except RuntimeError as e:
    print(f"Error loading model: {e}")
    # Inspect mismatched keys (optional debugging)
    for name, param in checkpoint.items():
        print(f"Layer: {name} | Shape: {param.shape}")

# Load the model to device and set it to evaluation mode
model = model.to(device)
model.eval()

all_preds = []
all_labels = []
all_masks = []

with torch.no_grad():
    for embeddings, labels, mask, structure in tqdm(test_loader, desc="Testing"):
        embeddings = embeddings.to(device)
        labels = labels.to(device).float()
        mask = mask.to(device).float()
        structure = structure.to(device).float()

        structure = structure.view(structure.size(0), structure.size(1), 5, 3)
        adjacency_matrix = get_adjacency_matrix(structure)

        logits = model(embeddings, structure, adjacency_matrix, mask.bool())
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

        # Debugging the shapes of tensors
        print(f"Shape of embeddings: {embeddings.shape}")
        print(f"Shape of preds: {preds.shape}")
        print(f"Shape of labels: {labels.shape}")
        print(f"Shape of mask: {mask.shape}")

        # Ensure tensors have the same size before concatenating
        batch_size = embeddings.size(0)

        all_preds.append(preds.view(batch_size, -1))  # Flatten predictions to match batch dimension
        all_labels.append(labels.view(batch_size, -1))  # Flatten labels
        all_masks.append(mask.view(batch_size, -1))  # Flatten masks

# Check shapes before concatenating
print(f"All preds shapes before concatenation: {[x.shape for x in all_preds]}")
print(f"All labels shapes before concatenation: {[x.shape for x in all_labels]}")
print(f"All masks shapes before concatenation: {[x.shape for x in all_masks]}")

# Padding if necessary to ensure all tensors have the same shape
max_length = max([x.shape[1] for x in all_preds])  # Get the max sequence length

# Pad sequences to the same length
all_preds = [F.pad(x, (0, max_length - x.shape[1])) for x in all_preds]
all_labels = [F.pad(x, (0, max_length - x.shape[1])) for x in all_labels]
all_masks = [F.pad(x, (0, max_length - x.shape[1])) for x in all_masks]

# Concatenate all results along the batch dimension
all_preds = torch.cat(all_preds, dim=0)
all_labels = torch.cat(all_labels, dim=0)
all_masks = torch.cat(all_masks, dim=0)

# Masked evaluation
def masked_metrics(preds, labels, mask):
    tp = ((preds == 1) & (labels == 1) & (mask == 1)).sum().item()
    fp = ((preds == 1) & (labels == 0) & (mask == 1)).sum().item()
    fn = ((preds == 0) & (labels == 1) & (mask == 1)).sum().item()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return precision, recall, f1

precision, recall, f1 = masked_metrics(all_preds, all_labels, all_masks)
print(f"Test Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}")
