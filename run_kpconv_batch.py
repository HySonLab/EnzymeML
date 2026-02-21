# #!/usr/bin/env python3
# """
# KPConv Surface Encoder - Batch Processing for All Proteins
# ===========================================================

# This script processes all proteins in a folder where each protein has 3 files:
#     1. {name}_surface.npz - Surface point cloud features
#     2. {name}_surface.pt - Surface point cloud features (PyTorch)
#     3. {name}_residue_surface.npz - Pre-aggregated residue-level features

# Usage:
#     python run_kpconv_batch.py --surface_dir ./surface_features --output_dir ./encoded_features
    
#     # Or in Python:
#     from run_kpconv_batch import process_all_proteins
#     process_all_proteins('./surface_features', './encoded_features')
# """

# import os
# import sys
# import glob
# import argparse
# from pathlib import Path
# from typing import Optional, List, Dict, Tuple
# import numpy as np
# from tqdm import tqdm

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch_scatter import scatter, scatter_mean, scatter_max
# from torch_geometric.nn import radius

# try:
#     from torch_cluster import fps
#     FPS_AVAILABLE = True
# except ImportError:
#     FPS_AVAILABLE = False
#     print("Warning: torch_cluster not available, using random sampling.")

# import math


# # =============================================================================
# # KPCONV COMPONENTS
# # =============================================================================
# def generate_kernel_points(num_kernel_points: int = 15, radius: float = 1.0) -> torch.Tensor:
#     """Generate kernel points using Fibonacci sphere."""
#     points = []
#     phi = math.pi * (3.0 - math.sqrt(5.0))
#     for i in range(num_kernel_points):
#         y = 1 - (i / float(num_kernel_points - 1)) * 2
#         r = math.sqrt(1 - y * y)
#         theta = phi * i
#         points.append([math.cos(theta) * r * radius, y * radius, math.sin(theta) * r * radius])
#     if num_kernel_points > 1:
#         points[0] = [0, 0, 0]
#     return torch.tensor(points, dtype=torch.float32)


# class KPConvLayer(nn.Module):
#     def __init__(self, in_channels: int, out_channels: int, num_kernel_points: int = 15,
#                  radius: float = 2.5, sigma: float = 1.0):
#         super().__init__()
#         self.radius = radius
#         self.sigma = sigma
#         self.register_buffer('kernel_points', generate_kernel_points(num_kernel_points, radius * 0.8))
#         self.weights = nn.Parameter(torch.zeros(num_kernel_points, in_channels, out_channels))
#         nn.init.kaiming_uniform_(self.weights, a=math.sqrt(5))
#         self.bias = nn.Parameter(torch.zeros(out_channels))

#     def forward(self, x, pos, batch, edge_index=None):
#         N = pos.shape[0]
#         if edge_index is None:
#             edge_index = radius(pos, pos, self.radius, batch, batch, max_num_neighbors=64)
#         row, col = edge_index
#         rel_pos = pos[col] - pos[row]
#         diff = rel_pos.unsqueeze(1) - self.kernel_points.unsqueeze(0)
#         sq_dist = (diff ** 2).sum(dim=-1)
#         kw = torch.exp(-sq_dist / (2 * self.sigma ** 2))
#         kw = kw / (kw.sum(dim=1, keepdim=True) + 1e-6)
#         wf = kw.unsqueeze(-1) * x[col].unsqueeze(1)
#         out = torch.einsum('eki,kio->eko', wf, self.weights).sum(dim=1)
#         return scatter(out, row, dim=0, dim_size=N, reduce='sum') + self.bias


# class KPConvResBlock(nn.Module):
#     def __init__(self, in_ch, out_ch, num_kp=15, radius=2.5, sigma=1.0):
#         super().__init__()
#         self.conv1 = KPConvLayer(in_ch, out_ch, num_kp, radius, sigma)
#         self.conv2 = KPConvLayer(out_ch, out_ch, num_kp, radius, sigma)
#         self.bn1, self.bn2 = nn.BatchNorm1d(out_ch), nn.BatchNorm1d(out_ch)
#         self.skip = nn.Linear(in_ch, out_ch) if in_ch != out_ch else nn.Identity()

#     def forward(self, x, pos, batch, edge_index=None):
#         identity = self.skip(x)
#         out = F.relu(self.bn1(self.conv1(x, pos, batch, edge_index)))
#         out = self.bn2(self.conv2(out, pos, batch, edge_index))
#         return F.relu(out + identity)


# class KPConvDownsample(nn.Module):
#     def __init__(self, in_ch, out_ch, num_kp=15, radius=2.5, sigma=1.0, ratio=0.5):
#         super().__init__()
#         self.ratio, self.radius = ratio, radius
#         self.conv = KPConvLayer(in_ch, out_ch, num_kp, radius * 2, sigma)
#         self.bn = nn.BatchNorm1d(out_ch)

#     def forward(self, x, pos, batch):
#         if FPS_AVAILABLE:
#             idx = fps(pos, batch, ratio=self.ratio)
#         else:
#             idx = torch.randperm(pos.shape[0], device=pos.device)[:max(1, int(pos.shape[0] * self.ratio))].sort()[0]
#         pos_d, batch_d = pos[idx], batch[idx]
#         edge_index = radius(pos, pos_d, self.radius * 2, batch, batch_d, max_num_neighbors=64)
#         row, col = edge_index
#         x_d = scatter_max(x[col], row, dim=0, dim_size=pos_d.shape[0])[0]
#         return F.relu(self.bn(self.conv(x_d, pos_d, batch_d))), pos_d, batch_d, idx


# class KPConvSurfaceEncoder(nn.Module):
#     def __init__(self, in_channels=16, hidden_channels=64, out_channels=128,
#                  num_layers=4, num_kernel_points=15, base_radius=2.5, dropout=0.1):
#         super().__init__()
#         self.input_proj = nn.Sequential(nn.Linear(in_channels, hidden_channels),
#                                         nn.BatchNorm1d(hidden_channels), nn.ReLU())
#         self.encoders, self.downsamplers = nn.ModuleList(), nn.ModuleList()
#         ch, r = hidden_channels, base_radius
#         for i in range(num_layers):
#             out_ch = hidden_channels * (2 ** min(i, 2))
#             self.encoders.append(KPConvResBlock(ch, out_ch, num_kernel_points, r, r * 0.5))
#             if i < num_layers - 1:
#                 self.downsamplers.append(KPConvDownsample(out_ch, out_ch, num_kernel_points, r, r * 0.5, 0.5))
#             ch, r = out_ch, r * 2
#         self.output_proj = nn.Sequential(nn.Linear(ch, out_channels), nn.BatchNorm1d(out_channels),
#                                          nn.ReLU(), nn.Dropout(dropout))

#     def forward(self, x, pos, batch):
#         x = self.input_proj(x)
#         for i, enc in enumerate(self.encoders):
#             x = enc(x, pos, batch)
#             if i < len(self.downsamplers):
#                 x, pos, batch, _ = self.downsamplers[i](x, pos, batch)
#         return self.output_proj(x), pos, batch


# class SurfaceToResidueMapper(nn.Module):
#     def __init__(self, surface_ch, residue_ch, agg='attention', radius=8.0):
#         super().__init__()
#         self.radius, self.agg = radius, agg
#         if agg == 'attention':
#             self.attn = nn.Sequential(nn.Linear(surface_ch + 3, 64), nn.ReLU(), nn.Linear(64, 1))
#         self.out_proj = nn.Linear(surface_ch, residue_ch)

#     def forward(self, surf_feat, surf_pos, res_pos, surf_batch, res_batch):
#         N = res_pos.shape[0]
#         edge_index = radius(surf_pos, res_pos, self.radius, surf_batch, res_batch, max_num_neighbors=64)
#         row, col = edge_index
#         if len(row) == 0:
#             return torch.zeros(N, self.out_proj.out_features, device=surf_feat.device)
#         nf, rp = surf_feat[col], surf_pos[col] - res_pos[row]
#         if self.agg == 'attention':
#             ai = torch.cat([nf, rp], dim=-1)
#             aw = torch.exp(self.attn(ai))
#             aw = aw / (scatter(aw, row, dim=0, dim_size=N, reduce='sum')[row] + 1e-6)
#             rf = scatter(nf * aw, row, dim=0, dim_size=N, reduce='sum')
#         elif self.agg == 'max':
#             rf = scatter_max(nf, row, dim=0, dim_size=N)[0]
#         else:
#             rf = scatter_mean(nf, row, dim=0, dim_size=N)
#         return self.out_proj(rf)


# class ProteinSurfaceEncoder(nn.Module):
#     def __init__(self, in_channels=16, hidden_channels=64, out_channels=128,
#                  num_layers=4, num_kernel_points=15, base_radius=2.5, mapping_radius=8.0, dropout=0.1):
#         super().__init__()
#         self.encoder = KPConvSurfaceEncoder(in_channels, hidden_channels, out_channels,
#                                             num_layers, num_kernel_points, base_radius, dropout)
#         self.mapper = SurfaceToResidueMapper(out_channels, out_channels, 'attention', mapping_radius)
#         self.out_channels = out_channels

#     def forward(self, surf_feat, surf_pos, res_pos, surf_batch, res_batch):
#         enc, pos, batch = self.encoder(surf_feat, surf_pos, surf_batch)
#         return self.mapper(enc, pos, res_pos, batch, res_batch)


# # =============================================================================
# # DATA LOADING FOR YOUR 3-FILE FORMAT
# # =============================================================================
# class ProteinSurfaceDataset:
#     """
#     Dataset for loading proteins with 3 files each:
#         - {name}_surface.npz
#         - {name}_surface.pt
#         - {name}_residue_surface.npz
#     """
    
#     def __init__(self, surface_dir: str, max_points: Optional[int] = None):
#         self.surface_dir = surface_dir
#         self.max_points = max_points
        
#         # Find all surface files
#         all_files = sorted(glob.glob(os.path.join(surface_dir, "*.npz")))
        
#         # Only keep files ending with _surface.npz but NOT _residue_surface.npz
#         surface_files = []
#         for f in all_files:
#             basename = os.path.basename(f)
#             if basename.endswith('_surface.npz') and not basename.endswith('_residue_surface.npz'):
#                 surface_files.append(f)
        
#         # Extract protein names (remove _surface.npz suffix)
#         self.names = []
#         for f in surface_files:
#             basename = os.path.basename(f)
#             # Remove '_surface.npz' from the end
#             name = basename[:-len('_surface.npz')]
#             self.names.append(name)
        
#         print(f"Found {len(self.names)} proteins in {surface_dir}")
#         if len(self.names) > 0:
#             print(f"  First 5 proteins: {self.names[:5]}")
    
#     def __len__(self):
#         return len(self.names)
    
#     def __getitem__(self, idx):
#         return self.load(self.names[idx])
    
#     def load(self, name: str) -> Dict[str, torch.Tensor]:
#         """Load all 3 files for a protein."""
        
#         # File paths
#         npz_path = os.path.join(self.surface_dir, f"{name}_surface.npz")
#         pt_path = os.path.join(self.surface_dir, f"{name}_surface.pt")
#         residue_path = os.path.join(self.surface_dir, f"{name}_residue_surface.npz")
        
#         result = {'name': name}
        
#         # Load surface.npz (primary source)
#         if os.path.exists(npz_path):
#             data = np.load(npz_path)
#             keys = list(data.keys())
            
#             # Handle different formats
#             if 'surface_xyz' in data:
#                 # My format
#                 surface_xyz = torch.from_numpy(data['surface_xyz']).float()
#                 surface_normals = torch.from_numpy(data['surface_normals']).float()
#                 surface_features = torch.from_numpy(data['surface_features']).float()
#             elif 'xyz' in data:
#                 # Repo format: xyz, normal, curvature, atom, type
#                 surface_xyz = torch.from_numpy(data['xyz']).float()
#                 surface_normals = torch.from_numpy(data['normal']).float()
#                 curvature = torch.from_numpy(data['curvature']).float()
#                 # Curvature is geometric features, add chemical placeholder
#                 if curvature.shape[1] == 10:
#                     chem = torch.zeros(curvature.shape[0], 6)
#                     surface_features = torch.cat([curvature, chem], dim=-1)
#                 else:
#                     surface_features = curvature
#             else:
#                 # Print debug info
#                 print(f"  DEBUG: {npz_path} has keys: {keys}")
#                 raise ValueError(f"Unknown format in {npz_path}. Expected keys: 'surface_xyz' or 'xyz', got: {keys}")
            
#             # Subsample if needed
#             if self.max_points and surface_xyz.shape[0] > self.max_points:
#                 idx = torch.randperm(surface_xyz.shape[0])[:self.max_points]
#                 surface_xyz = surface_xyz[idx]
#                 surface_normals = surface_normals[idx]
#                 surface_features = surface_features[idx]
            
#             result['surface_xyz'] = surface_xyz
#             result['surface_normals'] = surface_normals
#             result['surface_features'] = surface_features
        
#         # Load surface.pt (alternative/backup)
#         elif os.path.exists(pt_path):
#             data = torch.load(pt_path, weights_only=False)
#             surface_xyz = data['surface_xyz'].float()
#             surface_normals = data['surface_normals'].float()
#             surface_features = data['surface_features'].float()
            
#             if self.max_points and surface_xyz.shape[0] > self.max_points:
#                 idx = torch.randperm(surface_xyz.shape[0])[:self.max_points]
#                 surface_xyz = surface_xyz[idx]
#                 surface_normals = surface_normals[idx]
#                 surface_features = surface_features[idx]
            
#             result['surface_xyz'] = surface_xyz
#             result['surface_normals'] = surface_normals
#             result['surface_features'] = surface_features
        
#         else:
#             raise FileNotFoundError(f"No surface file found for {name}. Looked for:\n  {npz_path}\n  {pt_path}")
        
#         # Load residue_surface.npz
#         if os.path.exists(residue_path):
#             try:
#                 res_data = np.load(residue_path)
#                 result['residue_ids'] = torch.from_numpy(res_data['residue_ids'])
#                 result['residue_features'] = torch.from_numpy(res_data['residue_features']).float()
#                 print("Done residue_path")
#             except Exception as e:
#                 print(f"Failed residue_path: {e}")
        
#         return result


# # =============================================================================
# # BATCH PROCESSING FUNCTION
# # =============================================================================
# def process_all_proteins(
#     surface_dir: str,
#     output_dir: str,
#     device: str = 'cuda',
#     in_channels: int = 16,
#     out_channels: int = 128,
#     num_layers: int = 3,
#     max_points: int = 10000,
#     save_format: str = 'both'  # 'npz', 'pt', or 'both'
# ) -> List[str]:
#     """
#     Process all proteins in a folder and encode surface features.
    
#     Args:
#         surface_dir: Directory with _surface.npz, _surface.pt, _residue_surface.npz files
#         output_dir: Output directory
#         device: 'cuda' or 'cpu'
#         in_channels: Input feature dimension (16 for dMaSIF)
#         out_channels: Output feature dimension
#         num_layers: Number of KPConv layers
#         max_points: Maximum surface points per protein
#         save_format: 'npz', 'pt', or 'both'
    
#     Returns:
#         List of successfully processed protein names
#     """
#     os.makedirs(output_dir, exist_ok=True)
#     device = torch.device(device if torch.cuda.is_available() else 'cpu')
#     print(f"Device: {device}")
    
#     # Load dataset
#     dataset = ProteinSurfaceDataset(surface_dir, max_points=max_points)
    
#     if len(dataset) == 0:
#         print("No proteins found!")
#         return []
    
#     # Create encoder
#     encoder = ProteinSurfaceEncoder(
#         in_channels=in_channels,
#         hidden_channels=64,
#         out_channels=out_channels,
#         num_layers=num_layers,
#         num_kernel_points=15,
#         base_radius=2.5,
#         mapping_radius=8.0,
#         dropout=0.1
#     ).to(device)
#     encoder.eval()
    
#     print(f"Encoder parameters: {sum(p.numel() for p in encoder.parameters()):,}")
#     print(f"Processing {len(dataset)} proteins...")
    
#     processed, failed = [], []
    
#     for idx in tqdm(range(len(dataset)), desc="Encoding surfaces"):
#         name = dataset.names[idx]
        
#         try:
#             # Load data
#             data = dataset.load(name)
            
#             surface_xyz = data['surface_xyz'].to(device)
#             surface_features = data['surface_features'].to(device)
            
#             # Ensure correct input dimension
#             if surface_features.shape[1] < in_channels:
#                 pad = torch.zeros(surface_features.shape[0], in_channels - surface_features.shape[1], device=device)
#                 surface_features = torch.cat([surface_features, pad], dim=-1)
#             elif surface_features.shape[1] > in_channels:
#                 surface_features = surface_features[:, :in_channels]
            
#             surface_batch = torch.zeros(surface_xyz.shape[0], dtype=torch.long, device=device)
            
#             # Get residue positions from residue_surface if available
#             if 'residue_features' in data:
#                 # Use number of residues from pre-computed features
#                 n_residues = data['residue_features'].shape[0]
#                 # Sample residue positions from surface points
#                 res_idx = torch.linspace(0, surface_xyz.shape[0] - 1, n_residues).long()
#                 residue_pos = surface_xyz[res_idx].clone()
#             else:
#                 # Estimate residues from surface points
#                 n_residues = max(10, surface_xyz.shape[0] // 50)
#                 res_idx = torch.linspace(0, surface_xyz.shape[0] - 1, n_residues).long()
#                 residue_pos = surface_xyz[res_idx].clone()
            
#             residue_batch = torch.zeros(n_residues, dtype=torch.long, device=device)
            
#             # Encode with KPConv
#             with torch.no_grad():
#                 # Full pipeline: surface -> KPConv -> residue mapping
#                 residue_encoded = encoder(
#                     surface_features, surface_xyz, residue_pos,
#                     surface_batch, residue_batch
#                 )
                
#                 # Also get intermediate encoded surface
#                 encoded_surface, encoded_pos, encoded_batch = encoder.encoder(
#                     surface_features, surface_xyz, surface_batch
#                 )
            
#             # Save results
#             output_base = os.path.join(output_dir, name)
            
#             save_data = {
#                 'residue_encoded': residue_encoded.cpu().numpy(),
#                 'residue_pos': residue_pos.cpu().numpy(),
#                 'encoded_surface': encoded_surface.cpu().numpy(),
#                 'encoded_pos': encoded_pos.cpu().numpy(),
#                 'n_surface_points': surface_xyz.shape[0],
#                 'n_residues': n_residues,
#             }
            
#             # Include original residue features if available
#             if 'residue_features' in data:
#                 save_data['residue_features_original'] = data['residue_features'].numpy()
#             if 'residue_ids' in data:
#                 save_data['residue_ids'] = data['residue_ids'].numpy()
            
#             if save_format in ['npz', 'both']:
#                 np.savez_compressed(f"{output_base}_kpconv_encoded.npz", **save_data)
            
#             if save_format in ['pt', 'both']:
#                 torch.save({
#                     'residue_encoded': residue_encoded.cpu(),
#                     'residue_pos': residue_pos.cpu(),
#                     'encoded_surface': encoded_surface.cpu(),
#                     'encoded_pos': encoded_pos.cpu(),
#                     'residue_features_original': data.get('residue_features'),
#                     'residue_ids': data.get('residue_ids'),
#                 }, f"{output_base}_kpconv_encoded.pt")
            
#             processed.append(name)
            
#         except Exception as e:
#             failed.append((name, str(e)))
#             print(f"\nFailed {name}: {e}")
    
#     # Summary
#     print(f"\n{'='*60}")
#     print(f"Processing complete!")
#     print(f"  Successful: {len(processed)}")
#     print(f"  Failed: {len(failed)}")
#     print(f"  Output directory: {output_dir}")
    
#     if failed:
#         print(f"\nFailed proteins:")
#         for name, error in failed[:10]:
#             print(f"  {name}: {error}")
#         if len(failed) > 10:
#             print(f"  ... and {len(failed) - 10} more")
    
#     return processed


# # =============================================================================
# # MAIN
# # =============================================================================
# def main():
#     parser = argparse.ArgumentParser(description="KPConv Surface Encoder Batch Processing")
#     parser.add_argument('--surface_dir', type=str, required=True,
#                         help='Directory with _surface.npz, _surface.pt, _residue_surface.npz files')
#     parser.add_argument('--output_dir', type=str, required=True,
#                         help='Output directory for encoded features')
#     parser.add_argument('--device', type=str, default='cuda')
#     parser.add_argument('--in_channels', type=int, default=16)
#     parser.add_argument('--out_channels', type=int, default=128)
#     parser.add_argument('--num_layers', type=int, default=3)
#     parser.add_argument('--max_points', type=int, default=10000)
#     parser.add_argument('--format', type=str, default='both', choices=['npz', 'pt', 'both'])
    
#     args = parser.parse_args()
    
#     process_all_proteins(
#         surface_dir=args.surface_dir,
#         output_dir=args.output_dir,
#         device=args.device,
#         in_channels=args.in_channels,
#         out_channels=args.out_channels,
#         num_layers=args.num_layers,
#         max_points=args.max_points,
#         save_format=args.format
#     )


# if __name__ == "__main__":
#     if len(sys.argv) > 1:
#         main()
#     else:
#         # ========== INTERACTIVE MODE ==========
#         print("="*60)
#         print("KPConv Surface Encoder - Batch Processing")
#         print("="*60)
        
#         # ===== CONFIGURE THESE =====
#         SURFACE_DIR = "./surface_features"    # Input directory with your 3 files per protein
#         OUTPUT_DIR = "./kpconv_encoded"       # Output directory
#         DEVICE = "cuda"                       # 'cuda' or 'cpu'
#         IN_CHANNELS = 16                      # 10 curvature + 6 chemical
#         OUT_CHANNELS = 128                    # Output feature dimension
#         NUM_LAYERS = 3                        # KPConv layers
#         MAX_POINTS = 10000                    # Max surface points per protein
#         SAVE_FORMAT = "both"                  # 'npz', 'pt', or 'both'
#         # ===========================
        
#         print(f"\nConfiguration:")
#         print(f"  Input: {SURFACE_DIR}")
#         print(f"  Output: {OUTPUT_DIR}")
#         print(f"  Device: {DEVICE}")
#         print(f"  In/Out channels: {IN_CHANNELS} -> {OUT_CHANNELS}")
#         print(f"  Max points: {MAX_POINTS}")
        
#         processed = process_all_proteins(
#             surface_dir=SURFACE_DIR,
#             output_dir=OUTPUT_DIR,
#             device=DEVICE,
#             in_channels=IN_CHANNELS,
#             out_channels=OUT_CHANNELS,
#             num_layers=NUM_LAYERS,
#             max_points=MAX_POINTS,
#             save_format=SAVE_FORMAT
#         )
        
#         print("\n" + "="*60)
#         print("Output files per protein:")
#         print("="*60)
#         print("""
# For each protein, creates:
#   {name}_kpconv_encoded.npz
#   {name}_kpconv_encoded.pt

# Contents:
#   - residue_encoded: [N, 128]  <- KPConv encoded, mapped to residues
#   - residue_pos: [N, 3]        <- Residue positions
#   - encoded_surface: [M', 128] <- KPConv encoded surface (after pooling)
#   - encoded_pos: [M', 3]       <- Surface positions after pooling
#   - residue_features_original  <- Your original residue features (if available)
#   - residue_ids                <- Residue IDs (if available)

# Usage in your model:
#     # Load encoded features
#     data = np.load('protein_kpconv_encoded.npz')
#     residue_surf_feat = torch.from_numpy(data['residue_encoded'])  # [N, 128]
    
#     # Combine with your other features
#     combined = torch.cat([prottrans, dssp, residue_surf_feat], dim=-1)
#         """)

#!/usr/bin/env python3
"""
KPConv Surface Encoder - Batch Processing for All Proteins
===========================================================

Updated to use ACTUAL C-alpha coordinates from structure files.

Usage:
    python run_kpconv_batch.py \
        --surface_dir ./surface_features \
        --structure_dir ./structure_3d \
        --output_dir ./kpconv_encoded
"""

import os
import sys
import glob
import argparse
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter, scatter_mean, scatter_max
from torch_geometric.nn import radius

try:
    from torch_cluster import fps
    FPS_AVAILABLE = True
except ImportError:
    FPS_AVAILABLE = False
    print("Warning: torch_cluster not available, using random sampling.")

import math


# =============================================================================
# KPCONV COMPONENTS
# =============================================================================
def generate_kernel_points(num_kernel_points: int = 15, radius: float = 1.0) -> torch.Tensor:
    points = []
    phi = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(num_kernel_points):
        y = 1 - (i / float(num_kernel_points - 1)) * 2
        r = math.sqrt(1 - y * y)
        theta = phi * i
        points.append([math.cos(theta) * r * radius, y * radius, math.sin(theta) * r * radius])
    if num_kernel_points > 1:
        points[0] = [0, 0, 0]
    return torch.tensor(points, dtype=torch.float32)


class KPConvLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_kernel_points: int = 15,
                 radius: float = 2.5, sigma: float = 1.0):
        super().__init__()
        self.radius = radius
        self.sigma = sigma
        self.register_buffer('kernel_points', generate_kernel_points(num_kernel_points, radius * 0.8))
        self.weights = nn.Parameter(torch.zeros(num_kernel_points, in_channels, out_channels))
        nn.init.kaiming_uniform_(self.weights, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x, pos, batch, edge_index=None):
        N = pos.shape[0]
        if edge_index is None:
            edge_index = radius(pos, pos, self.radius, batch, batch, max_num_neighbors=64)
        row, col = edge_index
        rel_pos = pos[col] - pos[row]
        diff = rel_pos.unsqueeze(1) - self.kernel_points.unsqueeze(0)
        sq_dist = (diff ** 2).sum(dim=-1)
        kw = torch.exp(-sq_dist / (2 * self.sigma ** 2))
        kw = kw / (kw.sum(dim=1, keepdim=True) + 1e-6)
        wf = kw.unsqueeze(-1) * x[col].unsqueeze(1)
        out = torch.einsum('eki,kio->eko', wf, self.weights).sum(dim=1)
        return scatter(out, row, dim=0, dim_size=N, reduce='sum') + self.bias


class KPConvResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, num_kp=15, radius=2.5, sigma=1.0):
        super().__init__()
        self.conv1 = KPConvLayer(in_ch, out_ch, num_kp, radius, sigma)
        self.conv2 = KPConvLayer(out_ch, out_ch, num_kp, radius, sigma)
        self.bn1, self.bn2 = nn.BatchNorm1d(out_ch), nn.BatchNorm1d(out_ch)
        self.skip = nn.Linear(in_ch, out_ch) if in_ch != out_ch else nn.Identity()

    def forward(self, x, pos, batch, edge_index=None):
        identity = self.skip(x)
        out = F.relu(self.bn1(self.conv1(x, pos, batch, edge_index)))
        out = self.bn2(self.conv2(out, pos, batch, edge_index))
        return F.relu(out + identity)


class KPConvDownsample(nn.Module):
    def __init__(self, in_ch, out_ch, num_kp=15, radius=2.5, sigma=1.0, ratio=0.5):
        super().__init__()
        self.ratio, self.radius = ratio, radius
        self.conv = KPConvLayer(in_ch, out_ch, num_kp, radius * 2, sigma)
        self.bn = nn.BatchNorm1d(out_ch)

    def forward(self, x, pos, batch):
        if FPS_AVAILABLE:
            idx = fps(pos, batch, ratio=self.ratio)
        else:
            idx = torch.randperm(pos.shape[0], device=pos.device)[:max(1, int(pos.shape[0] * self.ratio))].sort()[0]
        pos_d, batch_d = pos[idx], batch[idx]
        edge_index = radius(pos, pos_d, self.radius * 2, batch, batch_d, max_num_neighbors=64)
        row, col = edge_index
        x_d = scatter_max(x[col], row, dim=0, dim_size=pos_d.shape[0])[0]
        return F.relu(self.bn(self.conv(x_d, pos_d, batch_d))), pos_d, batch_d, idx


class KPConvSurfaceEncoder(nn.Module):
    def __init__(self, in_channels=16, hidden_channels=64, out_channels=128,
                 num_layers=4, num_kernel_points=15, base_radius=2.5, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(in_channels, hidden_channels),
                                        nn.BatchNorm1d(hidden_channels), nn.ReLU())
        self.encoders, self.downsamplers = nn.ModuleList(), nn.ModuleList()
        ch, r = hidden_channels, base_radius
        for i in range(num_layers):
            out_ch = hidden_channels * (2 ** min(i, 2))
            self.encoders.append(KPConvResBlock(ch, out_ch, num_kernel_points, r, r * 0.5))
            if i < num_layers - 1:
                self.downsamplers.append(KPConvDownsample(out_ch, out_ch, num_kernel_points, r, r * 0.5, 0.5))
            ch, r = out_ch, r * 2
        self.output_proj = nn.Sequential(nn.Linear(ch, out_channels), nn.BatchNorm1d(out_channels),
                                         nn.ReLU(), nn.Dropout(dropout))

    def forward(self, x, pos, batch):
        x = self.input_proj(x)
        for i, enc in enumerate(self.encoders):
            x = enc(x, pos, batch)
            if i < len(self.downsamplers):
                x, pos, batch, _ = self.downsamplers[i](x, pos, batch)
        return self.output_proj(x), pos, batch


class SurfaceToResidueMapper(nn.Module):
    def __init__(self, surface_ch, residue_ch, agg='attention', radius=8.0):
        super().__init__()
        self.radius, self.agg = radius, agg
        if agg == 'attention':
            self.attn = nn.Sequential(nn.Linear(surface_ch + 3, 64), nn.ReLU(), nn.Linear(64, 1))
        self.out_proj = nn.Linear(surface_ch, residue_ch)

    def forward(self, surf_feat, surf_pos, res_pos, surf_batch, res_batch):
        N = res_pos.shape[0]
        edge_index = radius(surf_pos, res_pos, self.radius, surf_batch, res_batch, max_num_neighbors=64)
        row, col = edge_index
        if len(row) == 0:
            return torch.zeros(N, self.out_proj.out_features, device=surf_feat.device)
        nf, rp = surf_feat[col], surf_pos[col] - res_pos[row]
        if self.agg == 'attention':
            ai = torch.cat([nf, rp], dim=-1)
            aw = torch.exp(self.attn(ai))
            aw = aw / (scatter(aw, row, dim=0, dim_size=N, reduce='sum')[row] + 1e-6)
            rf = scatter(nf * aw, row, dim=0, dim_size=N, reduce='sum')
        elif self.agg == 'max':
            rf = scatter_max(nf, row, dim=0, dim_size=N)[0]
        else:
            rf = scatter_mean(nf, row, dim=0, dim_size=N)
        return self.out_proj(rf)


class ProteinSurfaceEncoder(nn.Module):
    def __init__(self, in_channels=16, hidden_channels=64, out_channels=128,
                 num_layers=4, num_kernel_points=15, base_radius=2.5, mapping_radius=8.0, dropout=0.1):
        super().__init__()
        self.encoder = KPConvSurfaceEncoder(in_channels, hidden_channels, out_channels,
                                            num_layers, num_kernel_points, base_radius, dropout)
        self.mapper = SurfaceToResidueMapper(out_channels, out_channels, 'attention', mapping_radius)
        self.out_channels = out_channels

    def forward(self, surf_feat, surf_pos, res_pos, surf_batch, res_batch):
        enc, pos, batch = self.encoder(surf_feat, surf_pos, surf_batch)
        return self.mapper(enc, pos, res_pos, batch, res_batch)


# =============================================================================
# DATA LOADING - Now loads C-alpha coordinates from structure files
# =============================================================================
class ProteinSurfaceDataset:
    """
    Dataset for loading proteins with surface features AND structure files.
    
    Files needed:
        - {surface_dir}/{name}_surface.npz - Surface point cloud
        - {structure_dir}/{name}.tensor - Structure with C-alpha coords (REQUIRED!)
    """
    
    def __init__(self, surface_dir: str, structure_dir: Optional[str] = None, max_points: Optional[int] = None):
        self.surface_dir = surface_dir
        self.structure_dir = structure_dir
        self.max_points = max_points
        
        # Find all surface files
        all_files = sorted(glob.glob(os.path.join(surface_dir, "*.npz")))
        
        # Only keep files ending with _surface.npz but NOT _residue_surface.npz
        surface_files = []
        for f in all_files:
            basename = os.path.basename(f)
            if basename.endswith('_surface.npz') and not basename.endswith('_residue_surface.npz'):
                surface_files.append(f)
        
        # Extract protein names
        self.names = []
        for f in surface_files:
            basename = os.path.basename(f)
            name = basename[:-len('_surface.npz')]
            self.names.append(name)
        
        print(f"Found {len(self.names)} proteins in {surface_dir}")
        if len(self.names) > 0:
            print(f"  First 5 proteins: {self.names[:5]}")
        if structure_dir:
            print(f"  Structure dir: {structure_dir}")
    
    def __len__(self):
        return len(self.names)
    
    def __getitem__(self, idx):
        return self.load(self.names[idx])
    
    def load(self, name: str) -> Dict[str, torch.Tensor]:
        """Load surface features and C-alpha coordinates."""
        
        result = {'name': name}
        
        # === Load Surface Features ===
        npz_path = os.path.join(self.surface_dir, f"{name}_surface.npz")
        pt_path = os.path.join(self.surface_dir, f"{name}_surface.pt")
        
        if os.path.exists(npz_path):
            data = np.load(npz_path)
            keys = list(data.keys())
            
            if 'surface_xyz' in data:
                surface_xyz = torch.from_numpy(data['surface_xyz']).float()
                surface_features = torch.from_numpy(data['surface_features']).float()
            elif 'xyz' in data:
                surface_xyz = torch.from_numpy(data['xyz']).float()
                curvature = torch.from_numpy(data['curvature']).float()
                if curvature.shape[1] == 10:
                    chem = torch.zeros(curvature.shape[0], 6)
                    surface_features = torch.cat([curvature, chem], dim=-1)
                else:
                    surface_features = curvature
            else:
                print(f"  DEBUG: {npz_path} has keys: {keys}")
                raise ValueError(f"Unknown format in {npz_path}")
                
        elif os.path.exists(pt_path):
            data = torch.load(pt_path, weights_only=False)
            surface_xyz = data['surface_xyz'].float()
            surface_features = data['surface_features'].float()
        else:
            raise FileNotFoundError(f"No surface file for {name}")
        
        # Subsample surface if needed
        if self.max_points and surface_xyz.shape[0] > self.max_points:
            idx = torch.randperm(surface_xyz.shape[0])[:self.max_points]
            surface_xyz = surface_xyz[idx]
            surface_features = surface_features[idx]
        
        result['surface_xyz'] = surface_xyz
        result['surface_features'] = surface_features
        
        # === Load C-alpha Coordinates from Structure (KEY FIX!) ===
        if self.structure_dir:
            struct_path = os.path.join(self.structure_dir, f"{name}.tensor")
            
            if os.path.exists(struct_path):
                X = torch.load(struct_path, weights_only=False)
                if isinstance(X, np.ndarray):
                    X = torch.from_numpy(X)
                X = X.float()
                
                # X shape: [N_residues, num_atoms, 3]
                # C-alpha is index 1
                if X.ndim == 3 and X.shape[1] >= 2:
                    ca_coords = X[:, 1, :]  # [N_residues, 3]
                elif X.ndim == 2:
                    ca_coords = X  # Already [N, 3]
                else:
                    raise ValueError(f"Unexpected structure shape {X.shape} for {name}")
                
                result['residue_pos'] = ca_coords
                result['n_residues'] = ca_coords.shape[0]
            else:
                print(f"  WARNING: No structure file for {name} at {struct_path}")
                n_residues = max(10, surface_xyz.shape[0] // 50)
                res_idx = torch.linspace(0, surface_xyz.shape[0] - 1, n_residues).long()
                result['residue_pos'] = surface_xyz[res_idx].clone()
                result['n_residues'] = n_residues
        else:
            # No structure dir - sample from surface (not recommended)
            print(f"  WARNING: No structure_dir provided, sampling residue positions from surface")
            n_residues = max(10, surface_xyz.shape[0] // 50)
            res_idx = torch.linspace(0, surface_xyz.shape[0] - 1, n_residues).long()
            result['residue_pos'] = surface_xyz[res_idx].clone()
            result['n_residues'] = n_residues
        
        return result


# =============================================================================
# BATCH PROCESSING FUNCTION
# =============================================================================
def process_all_proteins(
    surface_dir: str,
    output_dir: str,
    structure_dir: Optional[str] = None,
    device: str = 'cuda',
    in_channels: int = 16,
    out_channels: int = 128,
    num_layers: int = 3,
    max_points: int = 10000,
    save_format: str = 'both'
) -> List[str]:
    """
    Process all proteins and encode surface features to residue level.
    
    Args:
        surface_dir: Directory with _surface.npz files
        output_dir: Output directory for encoded features
        structure_dir: Directory with .tensor structure files (for C-alpha coords) - IMPORTANT!
        device: 'cuda' or 'cpu'
        in_channels: Input feature dimension (16 for dMaSIF)
        out_channels: Output feature dimension (128)
        num_layers: Number of KPConv layers
        max_points: Maximum surface points per protein
        save_format: 'npz', 'pt', or 'both'
    
    Returns:
        List of successfully processed protein names
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    if structure_dir is None:
        print("WARNING: No structure_dir provided! Residue positions will be estimated from surface.")
        print("         This may cause dimension mismatch with your dataset.")
        print("         Please provide --structure_dir for accurate results.")
    
    # Load dataset
    dataset = ProteinSurfaceDataset(
        surface_dir, 
        structure_dir=structure_dir,
        max_points=max_points
    )
    
    if len(dataset) == 0:
        print("No proteins found!")
        return []
    
    # Create encoder
    encoder = ProteinSurfaceEncoder(
        in_channels=in_channels,
        hidden_channels=64,
        out_channels=out_channels,
        num_layers=num_layers,
        num_kernel_points=15,
        base_radius=2.5,
        mapping_radius=8.0,
        dropout=0.1
    ).to(device)
    encoder.eval()
    
    print(f"Encoder parameters: {sum(p.numel() for p in encoder.parameters()):,}")
    print(f"Processing {len(dataset)} proteins...")
    
    processed, failed = [], []
    
    for idx in tqdm(range(len(dataset)), desc="Encoding surfaces"):
        name = dataset.names[idx]
        
        try:
            # Load data
            data = dataset.load(name)
            
            surface_xyz = data['surface_xyz'].to(device)
            surface_features = data['surface_features'].to(device)
            residue_pos = data['residue_pos'].to(device)  # Actual C-alpha coordinates!
            n_residues = data['n_residues']
            
            # Ensure correct input dimension
            if surface_features.shape[1] < in_channels:
                pad = torch.zeros(surface_features.shape[0], in_channels - surface_features.shape[1], device=device)
                surface_features = torch.cat([surface_features, pad], dim=-1)
            elif surface_features.shape[1] > in_channels:
                surface_features = surface_features[:, :in_channels]
            
            surface_batch = torch.zeros(surface_xyz.shape[0], dtype=torch.long, device=device)
            residue_batch = torch.zeros(n_residues, dtype=torch.long, device=device)
            
            # Encode with KPConv
            with torch.no_grad():
                # Map surface features to residues using ACTUAL C-alpha positions
                residue_encoded = encoder(
                    surface_features, surface_xyz, residue_pos,
                    surface_batch, residue_batch
                )
                
                # Also get encoded surface
                encoded_surface, encoded_pos, _ = encoder.encoder(
                    surface_features, surface_xyz, surface_batch
                )
            
            # Save results
            output_base = os.path.join(output_dir, name)
            
            save_data = {
                'residue_encoded': residue_encoded.cpu().numpy(),  # [N_residues, 128]
                'residue_pos': residue_pos.cpu().numpy(),          # [N_residues, 3]
                'encoded_surface': encoded_surface.cpu().numpy(),  # [M', 128]
                'encoded_pos': encoded_pos.cpu().numpy(),          # [M', 3]
                'n_surface_points': surface_xyz.shape[0],
                'n_residues': n_residues,
            }
            
            if save_format in ['npz', 'both']:
                np.savez_compressed(f"{output_base}_kpconv_encoded.npz", **save_data)
            
            if save_format in ['pt', 'both']:
                torch.save({
                    'residue_encoded': residue_encoded.cpu(),
                    'residue_pos': residue_pos.cpu(),
                    'encoded_surface': encoded_surface.cpu(),
                    'encoded_pos': encoded_pos.cpu(),
                    'n_residues': n_residues,
                }, f"{output_base}_kpconv_encoded.pt")
            
            processed.append(name)
            
        except Exception as e:
            failed.append((name, str(e)))
            print(f"\nFailed {name}: {e}")
    
    # Summary
    print(f"\n{'='*60}")
    print(f"Processing complete!")
    print(f"  Successful: {len(processed)}")
    print(f"  Failed: {len(failed)}")
    print(f"  Output directory: {output_dir}")
    
    if failed:
        print(f"\nFailed proteins:")
        for name, error in failed[:10]:
            print(f"  {name}: {error}")
    
    return processed


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="KPConv Surface Encoder Batch Processing")
    parser.add_argument('--surface_dir', type=str, required=True,
                        help='Directory with _surface.npz files')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for encoded features')
    parser.add_argument('--structure_dir', type=str, default=None,
                        help='Directory with .tensor structure files (IMPORTANT for correct residue count!)')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--in_channels', type=int, default=16)
    parser.add_argument('--out_channels', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--max_points', type=int, default=10000)
    parser.add_argument('--format', type=str, default='both', choices=['npz', 'pt', 'both'])
    
    args = parser.parse_args()
    
    process_all_proteins(
        surface_dir=args.surface_dir,
        output_dir=args.output_dir,
        structure_dir=args.structure_dir,
        device=args.device,
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        num_layers=args.num_layers,
        max_points=args.max_points,
        save_format=args.format
    )


# if __name__ == "__main__":
#     if len(sys.argv) > 1:
#         main()
#     else:
#         print("="*60)
#         print("KPConv Surface Encoder - Batch Processing")
#         print("="*60)
#         print("""
# IMPORTANT: You must provide --structure_dir to get correct residue counts!

# Usage:
#     python run_kpconv_batch.py \\
#         --surface_dir data/datasets/graph_ec/surface_features \\
#         --structure_dir data/datasets/graph_ec/structure_3d \\
#         --output_dir data/datasets/graph_ec/surface_kpconv

# This will:
# 1. Load surface features from surface_dir/{name}_surface.npz
# 2. Load C-alpha coords from structure_dir/{name}.tensor
# 3. Encode surface → residue features using KPConv
# 4. Save to output_dir/{name}_kpconv_encoded.npz

# Output format:
#     residue_encoded: [N_residues, 128]  ← Use this in your model!
#     residue_pos: [N_residues, 3]
#     n_residues: int
#         """)