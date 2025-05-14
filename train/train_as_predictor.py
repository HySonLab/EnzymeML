# import torch
# import torch.nn.functional as F
# from data_loader import train_loader, val_loader
# from tqdm import tqdm
# import sys, os
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# from models import ActiveSitePredictor
# from utils.features_extractors import get_adjacency_matrix
# import yaml
# import torch.nn as nn


# # Load config
# def load_config(path):
#     with open(path, 'r') as f:
#         return yaml.safe_load(f)

# config = load_config('configs/configs.yaml')

# batch_size = config['train']['active_sites']['batch_size']
# epochs = config['train']['active_sites']['epochs']
# lr = config['train']['active_sites']['lr']
# device = config['device']
# save_path = config['train']['active_sites']['save_path']
# patience = config['train']['active_sites']['patience']


# def focal_loss(logits, targets, mask, alpha=0.25, gamma=2.0):
#     """
#     logits: raw output from model (before sigmoid), shape (B, L)
#     targets: ground truth labels (0 or 1), shape (B, L)
#     mask: 1 for valid tokens, 0 for padding, shape (B, L)
#     """
#     bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
#     probs = torch.sigmoid(logits)
#     pt = torch.where(targets == 1, probs, 1 - probs)
#     fl = alpha * (1 - pt) ** gamma * bce
#     masked_fl = fl * mask  # Apply mask to ignore padding

#     denom = mask.sum()
#     if denom == 0:
#         return torch.tensor(0.0, device=logits.device, requires_grad=True)
#     return masked_fl.sum() / denom


# def train_as(model, train_loader, val_loader, epochs=epochs, lr=lr, device=device, patience=patience, save_path=save_path):
#     model = model.to(device)
#     optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

#     best_loss = float('inf')
#     patience_counter = 0

#     os.makedirs(os.path.dirname(save_path), exist_ok=True)

#     for epoch in range(epochs):
#         model.train()
#         total_loss = 0
#         pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} - Train")
#         for embeddings, labels, mask, structure in pbar:
#             embeddings = embeddings.to(device)            # (B, L, 1536)
#             labels = labels.to(device).float()            # (B, L)
#             mask = mask.to(device).float()                # (B, L)
#             structure = structure.to(device).float()      # (B, L, 15)

#             # Reshape to (B, L, 5, 3)
#             structure = structure.view(structure.size(0), structure.size(1), 5, 3)

#             # Get adjacency matrix
#             adjacency_matrix = get_adjacency_matrix(structure)  # (B, L, L)
#             if torch.isnan(adjacency_matrix).any():
#                 raise ValueError("Adjacency matrix contains NaNs")

#             logits = model(embeddings, structure, adjacency_matrix, mask.bool())

#             if torch.isnan(logits).any():
#                 raise ValueError("Logits contain NaNs")

#             loss = focal_loss(logits, labels, mask)

#             optimizer.zero_grad()
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
#             optimizer.step()

#             total_loss += loss.item()
#             pbar.set_postfix(loss=loss.item())

#         avg_train_loss = total_loss / len(train_loader)
#         print(f"Epoch {epoch+1} training loss: {avg_train_loss:.4f}")

#         # Validation
#         model.eval()
#         val_loss = 0
#         with torch.no_grad():
#             for embeddings, labels, mask, structure in val_loader:
#                 embeddings = embeddings.to(device)
#                 labels = labels.to(device).float()
#                 mask = mask.to(device).float()
#                 structure = structure.to(device).float()
#                 structure = structure.view(structure.size(0), structure.size(1), 5, 3)
#                 adjacency_matrix = get_adjacency_matrix(structure)

#                 logits = model(embeddings, structure, adjacency_matrix, mask.bool())
#                 loss = F.binary_cross_entropy_with_logits(logits, labels, weight=mask)
#                 val_loss += loss.item()

#         avg_val_loss = val_loss / len(val_loader)
#         print(f"Epoch {epoch+1} validation loss: {avg_val_loss:.4f}")

#         # Early stopping
#         if avg_val_loss < best_loss:
#             best_loss = avg_val_loss
#             patience_counter = 0
#             torch.save(model.state_dict(), save_path)
#             print(f"Best model saved (val_loss={avg_val_loss:.4f})")
#         else:
#             patience_counter += 1
#             if patience_counter >= patience:
#                 print(f"Early stopping at epoch {epoch+1}")
#                 break


# # Train the model
# embedding_dim = config['model']['active_sites']['embedding_dim']
# num_heads = config['model']['active_sites']['num_heads']
# query_dim = config['model']['active_sites']['query_dim']

# model = ActiveSitePredictor()
# train_as(model, train_loader, val_loader, epochs=epochs, lr=lr, device=device)


# import torch
# import torch.nn.functional as F
# from data_loader import train_loader, val_loader
# from tqdm import tqdm
# import sys, os
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# from models import ActiveSitePredictor
# from utils.features_extractors import get_adjacency_matrix
# import yaml
# import torch.nn as nn


# # Load config
# def load_config(path):
#     with open(path, 'r') as f:
#         return yaml.safe_load(f)

# config = load_config('configs/configs.yaml')

# batch_size = config['train']['active_sites']['batch_size']
# epochs = config['train']['active_sites']['epochs']
# lr = config['train']['active_sites']['lr']
# device = config['device']
# save_path = config['train']['active_sites']['save_path']
# patience = config['train']['active_sites']['patience']


# def focal_loss(logits, targets, mask, alpha=0.25, gamma=2.0):
#     bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
#     probs = torch.sigmoid(logits)
#     pt = torch.where(targets == 1, probs, 1 - probs)
#     fl = alpha * (1 - pt) ** gamma * bce
#     masked_fl = fl * mask
#     denom = mask.sum()
#     if denom == 0:
#         return torch.tensor(0.0, device=logits.device, requires_grad=True)
#     return masked_fl.sum() / denom


# def train_as(model, train_loader, val_loader, epochs=epochs, lr=lr, device=device, patience=patience, save_path=save_path):
#     model = model.to(device)
#     optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
#     scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)

#     best_loss = float('inf')
#     patience_counter = 0

#     os.makedirs(os.path.dirname(save_path), exist_ok=True)

#     for epoch in range(epochs):
#         model.train()
#         total_loss = 0
#         pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} - Train")
#         for embeddings, labels, mask, structure in pbar:
#             embeddings = embeddings.to(device)
#             labels = labels.to(device).float()
#             mask = mask.to(device).float()
#             structure = structure.to(device).float()

#             structure = structure.view(structure.size(0), structure.size(1), 5, 3)
#             adjacency_matrix = get_adjacency_matrix(structure)

#             logits = model(embeddings, structure, adjacency_matrix, mask.bool())

#             loss = focal_loss(logits, labels, mask)

#             optimizer.zero_grad()
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()

#             total_loss += loss.item()
#             pbar.set_postfix(loss=loss.item())

#         avg_train_loss = total_loss / len(train_loader)
#         print(f"Epoch {epoch+1} training loss: {avg_train_loss:.4f}")

#         model.eval()
#         val_loss = 0
#         with torch.no_grad():
#             for embeddings, labels, mask, structure in val_loader:
#                 embeddings = embeddings.to(device)
#                 labels = labels.to(device).float()
#                 mask = mask.to(device).float()
#                 structure = structure.to(device).float()
#                 structure = structure.view(structure.size(0), structure.size(1), 5, 3)
#                 adjacency_matrix = get_adjacency_matrix(structure)

#                 logits = model(embeddings, structure, adjacency_matrix, mask.bool())
#                 loss = focal_loss(logits, labels, mask)
#                 val_loss += loss.item()

#         avg_val_loss = val_loss / len(val_loader)
#         scheduler.step(avg_val_loss)
#         print(f"Epoch {epoch+1} validation loss: {avg_val_loss:.4f}")

#         if avg_val_loss < best_loss:
#             best_loss = avg_val_loss
#             patience_counter = 0
#             torch.save(model.state_dict(), save_path)
#             print(f"Best model saved (val_loss={avg_val_loss:.4f})")
#         else:
#             patience_counter += 1
#             if patience_counter >= patience:
#                 print(f"Early stopping at epoch {epoch+1}")
#                 break


# embedding_dim = config['model']['active_sites']['embedding_dim']
# num_heads = config['model']['active_sites']['num_heads']
# query_dim = config['model']['active_sites']['query_dim']

# model = ActiveSitePredictor(input_dim=1152, embed_dim=embedding_dim, num_heads=num_heads)
# train_as(model, train_loader, val_loader, epochs=epochs, lr=lr, device=device)

import torch
import torch.nn.functional as F
from data_loader import train_loader, val_loader
from tqdm import tqdm
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models import ActiveSitePredictor
from utils.features_extractors import get_adjacency_matrix
import yaml
import torch.nn as nn

# Load config
def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

config = load_config('configs/configs.yaml')

batch_size = config['train']['active_sites']['batch_size']
epochs = config['train']['active_sites']['epochs']
lr = config['train']['active_sites']['lr']
device = config['device']
save_path = config['train']['active_sites']['save_path']
patience = config['train']['active_sites']['patience']

# Focal Loss with class balancing
def focal_loss(logits, targets, mask, alpha=0.25, gamma=2.0, balance_factor=1.0):
    """
    logits: raw output from model (before sigmoid), shape (B, L)
    targets: ground truth labels (0 or 1), shape (B, L)
    mask: 1 for valid tokens, 0 for padding, shape (B, L)
    balance_factor: a factor to scale the loss for class imbalance
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    probs = torch.sigmoid(logits)
    pt = torch.where(targets == 1, probs, 1 - probs)
    fl = alpha * (1 - pt) ** gamma * bce
    masked_fl = fl * mask  # Apply mask to ignore padding

    denom = mask.sum()
    if denom == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    
    # Adjust loss with a balance factor
    return masked_fl.sum() / denom * balance_factor

def train_as(model, train_loader, val_loader, epochs=epochs, lr=lr, device=device, patience=patience, save_path=save_path):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    
    # Learning Rate Scheduler (optional)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_loss = float('inf')
    patience_counter = 0

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} - Train")
        
        # Compute class imbalance weight (ratio of 0s to 1s)
        total_pos = sum([torch.sum(labels == 1) for _, labels, _, _ in train_loader])
        total_neg = sum([torch.sum(labels == 0) for _, labels, _, _ in train_loader])
        balance_factor = total_neg / (total_pos + 1e-8)  # High value for imbalance
        
        for embeddings, labels, mask, structure in pbar:
            embeddings = embeddings.to(device)            # (B, L, 1536)
            labels = labels.to(device).float()            # (B, L)
            mask = mask.to(device).float()                # (B, L)
            structure = structure.to(device).float()      # (B, L, 15)

            # Reshape to (B, L, 5, 3)
            structure = structure.view(structure.size(0), structure.size(1), 5, 3)

            # Get adjacency matrix
            adjacency_matrix = get_adjacency_matrix(structure)  # (B, L, L)
            if torch.isnan(adjacency_matrix).any():
                raise ValueError("Adjacency matrix contains NaNs")

            logits = model(embeddings, structure, adjacency_matrix, mask.bool())

            if torch.isnan(logits).any():
                raise ValueError("Logits contain NaNs")

            loss = focal_loss(logits, labels, mask, balance_factor=balance_factor)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        avg_train_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} training loss: {avg_train_loss:.4f}")

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for embeddings, labels, mask, structure in val_loader:
                embeddings = embeddings.to(device)
                labels = labels.to(device).float()
                mask = mask.to(device).float()
                structure = structure.to(device).float()
                structure = structure.view(structure.size(0), structure.size(1), 5, 3)
                adjacency_matrix = get_adjacency_matrix(structure)

                logits = model(embeddings, structure, adjacency_matrix, mask.bool())
                loss = focal_loss(logits, labels, mask, balance_factor=balance_factor)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch+1} validation loss: {avg_val_loss:.4f}")

        # Early stopping
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
            print(f"Best model saved (val_loss={avg_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        # Update learning rate
        scheduler.step()

# Train the model
embedding_dim = config['model']['active_sites']['embedding_dim']
num_heads = config['model']['active_sites']['num_heads']
query_dim = config['model']['active_sites']['query_dim']

model = ActiveSitePredictor()
train_as(model, train_loader, val_loader, epochs=epochs, lr=lr, device=device)
