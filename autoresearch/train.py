"""
EnzymeForge autoresearch training script. Single-GPU, single-file.
The agent modifies this file to experiment with architecture, hyperparameters, etc.
Usage: python train.py
"""

import gc
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch.amp import GradScaler, autocast
except ImportError:
    from torch.cuda.amp import GradScaler, autocast

from prepare import (
    TIME_BUDGET, SEED, COFACTOR_DIM,
    create_dataloaders, get_adjacency_matrix, evaluate_macro_f1, get_device,
)

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly, no CLI flags needed)
# ---------------------------------------------------------------------------

# Model architecture
EMBED_DIM = 256         # internal embedding dimension
NUM_HEADS = 4           # attention heads in CrossAttentionBlock
BRIDGE_DROPOUT = 0.2    # dropout in BridgeNet fusion MLP
CLASSIFIER_DROPOUT = 0.3  # dropout in EC classifier head (higher for 5106 classes)

# Optimization
LR = 3e-4               # AdamW learning rate
WEIGHT_DECAY = 1e-4     # AdamW weight decay
BATCH_SIZE = 4          # batch size — more gradient updates per budget
GRAD_CLIP = 1.0         # gradient clipping max norm

# Loss function
FOCAL_ALPHA = 0.25      # focal loss alpha (class balance)
FOCAL_GAMMA = 2.0       # focal loss gamma (focus on hard examples)

# LR schedule
WARMUP_STEPS = 200      # steps of linear warmup
MIN_LR = 1e-5           # minimum learning rate (cosine annealing floor)

# ---------------------------------------------------------------------------
# Model Components
# ---------------------------------------------------------------------------

GEARNET_STEPS = 1       # number of message passing rounds (start simple)


class GearNet(nn.Module):
    """Structure message passing via GRU on adjacency graph."""

    def __init__(self, input_dim, hidden_dim, num_steps=GEARNET_STEPS):
        super().__init__()
        self.num_steps = num_steps
        self.message_layers = nn.ModuleList(
            [nn.Linear(input_dim, hidden_dim) for _ in range(num_steps)]
        )
        self.update_layers = nn.ModuleList(
            [nn.GRUCell(hidden_dim, input_dim) for _ in range(num_steps)]
        )

    def forward(self, node_feats, adj):
        B, L, D = node_feats.size()
        h = node_feats
        for i in range(self.num_steps):
            msgs = torch.bmm(adj, self.message_layers[i](h))
            h_flat = h.reshape(B * L, D)
            msgs_flat = msgs.reshape(B * L, -1)
            h = self.update_layers[i](msgs_flat, h_flat).view(B, L, D)
        return h


class CrossAttentionBlock(nn.Module):
    """Transformer encoder layer used as cross-attention mechanism."""

    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attn = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, batch_first=True,
        )

    def forward(self, x, mask=None):
        key_padding_mask = ~mask if mask is not None else None
        return self.attn(x, src_key_padding_mask=key_padding_mask)


class BridgeNet3Way(nn.Module):
    """3-way fusion: concat sequence, structure, cofactor -> MLP."""

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(input_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(BRIDGE_DROPOUT),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, seq_feat, struct_feat, cofactor_feat):
        concatenated = torch.cat([seq_feat, struct_feat, cofactor_feat], dim=-1)
        return self.fusion(concatenated)


class EnzymeForgePredictor(nn.Module):
    """EC number predictor with cofactor-aware 3-way fusion."""

    def __init__(self, input_dim, embed_dim, num_heads, cofactor_dim, num_ec_classes):
        super().__init__()
        self.embedding_proj = nn.Linear(input_dim, embed_dim)
        self.structure_proj = nn.Linear(15, embed_dim)  # 5 atoms * 3 coords = 15
        self.cofactor_proj = nn.Linear(cofactor_dim, embed_dim)
        self.gearnet = GearNet(embed_dim, embed_dim)
        self.bridgenet = BridgeNet3Way(embed_dim, embed_dim)
        self.cross_attention = CrossAttentionBlock(embed_dim, num_heads)
        self.ec_classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(CLASSIFIER_DROPOUT),
            nn.Linear(embed_dim, num_ec_classes),
        )

    def forward(self, embeddings, structure_feats, adj_matrix, cofactor_feats, mask=None):
        B = embeddings.size(0)
        # Align lengths: pad_sequence may produce different L for each tensor
        L = min(embeddings.size(1), structure_feats.size(1),
                cofactor_feats.size(1), adj_matrix.size(1))
        embeddings = embeddings[:, :L, :]
        structure_feats = structure_feats[:, :L]
        cofactor_feats = cofactor_feats[:, :L, :]
        adj_matrix = adj_matrix[:, :L, :L]
        if mask is not None:
            mask = mask[:, :L]

        struct_flat = structure_feats.reshape(B, L, -1)
        # Replace NaN in structure coords (from missing atoms) with 0
        struct_flat = torch.nan_to_num(struct_flat, nan=0.0)
        embeddings = torch.nan_to_num(embeddings, nan=0.0)
        cofactor_feats = torch.nan_to_num(cofactor_feats, nan=0.0)

        x_seq = self.embedding_proj(embeddings)
        x_struct = self.structure_proj(struct_flat)
        x_cofactor = self.cofactor_proj(cofactor_feats)

        gear_feats = self.gearnet(x_struct, adj_matrix)
        fused = self.bridgenet(x_seq, gear_feats, x_cofactor)
        attn_out = self.cross_attention(fused, mask)

        # Masked mean pooling
        if mask is not None:
            mask_float = mask.unsqueeze(-1).float()
            masked_out = attn_out * mask_float
            pooled = masked_out.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        else:
            pooled = attn_out.mean(dim=1)

        logits = self.ec_classifier(pooled)
        # Clamp logits to prevent NaN in cross_entropy during eval
        logits = torch.clamp(logits, min=-50.0, max=50.0)
        return logits


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------

def ec_focal_loss(logits, targets, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA):
    """Focal loss for multi-class EC prediction."""
    ce = F.cross_entropy(logits, targets, reduction="none")
    probs = torch.softmax(logits, dim=-1)
    pt = probs[torch.arange(probs.shape[0], device=probs.device), targets]
    fl = alpha * (1 - pt) ** gamma * ce
    return fl.mean()


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------

def get_lr(current_step):
    """Return LR multiplier given current step count."""
    if current_step < WARMUP_STEPS:
        return current_step / max(WARMUP_STEPS, 1)
    min_ratio = MIN_LR / LR
    decay_progress = (current_step - WARMUP_STEPS) / max(estimated_total_steps - WARMUP_STEPS, 1)
    decay_progress = min(decay_progress, 1.0)
    return min_ratio + 0.5 * (1 - min_ratio) * (1 + math.cos(math.pi * decay_progress))


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

t_start = time.time()
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
if torch.cuda.is_available():
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")  # TF32 on Ampere+

device = get_device()
print(f"Device: {device}")
print(f"Time budget: {TIME_BUDGET}s ({TIME_BUDGET / 60:.0f} min)")

# Data
from torch.utils.data import DataLoader
from prepare import collate_fn

loaders = create_dataloaders(batch_size=BATCH_SIZE)

# Replace the uncached embed_dict with a cached version (matches enzymeforge v1).
# prepare.py's LazyEmbeddingDict has no cache → ~58K torch.load() disk reads/epoch.
# Adding a 10K-entry LRU cache avoids re-reading the same .pt files each epoch.
class CachedEmbeddingDict:
    """Drop-in replacement with LRU cache for prepare.py's LazyEmbeddingDict."""
    def __init__(self, base_dict, cache_size=10000):
        self._base = base_dict
        self.embed_dir = base_dict.embed_dir
        self._cache = {}
        self._cache_order = []
        self._cache_size = cache_size
    def __contains__(self, key):
        return key in self._base
    def __getitem__(self, key):
        if key in self._cache:
            return self._cache[key]
        tensor = self._base[key]
        if len(self._cache) >= self._cache_size:
            oldest = self._cache_order.pop(0)
            self._cache.pop(oldest, None)
        self._cache[key] = tensor
        self._cache_order.append(key)
        return tensor
    def keys(self):
        return self._base.keys()
    def __len__(self):
        return len(self._base)

_cached_embed = CachedEmbeddingDict(loaders["train"].dataset.embed_dict)
loaders["train"].dataset.embed_dict = _cached_embed
loaders["val"].dataset.embed_dict = _cached_embed
loaders["test"].dataset.embed_dict = _cached_embed

# num_workers=0: single process keeps the LRU cache warm (matches enzymeforge config)
train_loader = DataLoader(
    loaders["train"].dataset, batch_size=BATCH_SIZE, shuffle=True,
    collate_fn=collate_fn, num_workers=0, pin_memory=True,
)
val_loader = loaders["val"]
test_loader = loaders["test"]
num_ec_classes = loaders["num_ec_classes"]
input_dim = loaders["input_dim"]

print(f"EC classes: {num_ec_classes}, input_dim: {input_dim}")

# Model
model = EnzymeForgePredictor(
    input_dim=input_dim,
    embed_dim=EMBED_DIM,
    num_heads=NUM_HEADS,
    cofactor_dim=COFACTOR_DIM,
    num_ec_classes=num_ec_classes,
).to(device)

num_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {num_params:,} ({num_params / 1e6:.1f}M)")

# Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
)
use_amp = False  # Disabled: AMP caused NaN with 5106-class focal loss (exp 4)
scaler = GradScaler("cuda", enabled=use_amp)

# ---------------------------------------------------------------------------
# Training loop (time-budgeted)
# ---------------------------------------------------------------------------

t_start_training = time.time()
epoch = 0
step = 0
best_val_f1 = 0.0
best_epoch = -1

# Estimate total steps for LR schedule
estimated_steps_per_epoch = 58606 // BATCH_SIZE
estimated_total_steps = estimated_steps_per_epoch * 10  # assume ~10 epochs possible

print(f"Starting training loop...", flush=True)
print(flush=True)

while True:
    epoch += 1
    model.train()
    epoch_loss = 0.0
    epoch_steps = 0

    for embeddings, ec_labels, mask, structure, cofactor in train_loader:
        t0 = time.time()

        embeddings = embeddings.to(device, non_blocking=True)
        ec_labels = ec_labels.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True).float()
        structure = structure.to(device, non_blocking=True).float()
        cofactor = cofactor.to(device, non_blocking=True).float()

        structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
        adj = get_adjacency_matrix(structure)
        adj = torch.nan_to_num(adj, nan=0.0)

        with autocast(device_type="cuda", enabled=use_amp):
            logits = model(embeddings, structure, adj, cofactor, mask.bool())
            loss = ec_focal_loss(logits, ec_labels)

        loss_val = loss.item()
        if math.isnan(loss_val) or loss_val > 100:
            # Skip bad batch instead of crashing
            optimizer.zero_grad()
            step += 1
            continue

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()

        epoch_loss += loss_val
        epoch_steps += 1
        step += 1

        # Per-step LR schedule
        lr_mult = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = LR * lr_mult

        if step % 500 == 0:
            elapsed = time.time() - t_start_training
            print(f"  step {step} | loss={loss_val:.4f} | elapsed={elapsed:.0f}s", flush=True)

        # Use wall time for budget (includes data loading)
        if time.time() - t_start_training >= TIME_BUDGET:
            break

    wall_elapsed = time.time() - t_start_training
    avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
    remaining = max(0, TIME_BUDGET - wall_elapsed)

    # Validate every epoch
    val_metrics = evaluate_macro_f1(model, val_loader, device, num_ec_classes)
    model.train()

    current_f1 = val_metrics["macro_f1"]
    improved = ""
    if current_f1 > best_val_f1:
        best_val_f1 = current_f1
        best_epoch = epoch
        improved = " *BEST*"

    current_lr = optimizer.param_groups[0]["lr"]
    print(
        f"epoch {epoch:03d} | "
        f"train_loss={avg_epoch_loss:.4f} | "
        f"val_loss={val_metrics['val_loss']:.4f} | "
        f"macro_f1={current_f1:.4f} | "
        f"acc={val_metrics['accuracy']:.4f} | "
        f"lr={current_lr:.2e} | "
        f"remaining={remaining:.0f}s{improved}",
        flush=True,
    )

    if epoch == 1:
        gc.collect()

    if time.time() - t_start_training >= TIME_BUDGET:
        break

print()

# ---------------------------------------------------------------------------
# Final evaluation on test set
# ---------------------------------------------------------------------------

model.eval()
test_metrics = evaluate_macro_f1(model, test_loader, device, num_ec_classes)

t_end = time.time()
if torch.cuda.is_available():
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
elif device.type == "mps":
    peak_vram_mb = torch.mps.driver_allocated_memory() / 1024 / 1024
else:
    peak_vram_mb = 0

print("---")
print(f"val_macro_f1:      {best_val_f1:.6f}")
print(f"test_macro_f1:     {test_metrics['macro_f1']:.6f}")
print(f"test_accuracy:     {test_metrics['accuracy']:.6f}")
print(f"test_f1_max:       {test_metrics['f1_max']:.6f}")
for k, v in test_metrics.items():
    if k.startswith("top_"):
        print(f"test_{k}:        {v:.6f}")
print(f"training_seconds:  {time.time() - t_start_training:.1f}")
print(f"total_seconds:     {t_end - t_start:.1f}")
print(f"peak_vram_mb:      {peak_vram_mb:.1f}")
print(f"num_epochs:        {epoch}")
print(f"num_steps:         {step}")
print(f"num_params_M:      {num_params / 1e6:.1f}")
print(f"best_epoch:        {best_epoch}")
print(f"embed_dim:         {EMBED_DIM}")
print(f"num_heads:         {NUM_HEADS}")
print(f"batch_size:        {BATCH_SIZE}")
print(f"lr:                {LR}")
