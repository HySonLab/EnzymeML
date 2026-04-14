"""Build active-site features from P2Rank predicted pockets.

Drop-in replacement for `active_site_features.pkl` that uses P2Rank pocket
prediction instead of curated M-CSA / UniProt annotations. Output schema
matches `features/active_site.py` (the format consumed by
`train/data_loader_v2.py`), so downstream training needs no code changes —
just point `train_v2.py --active-site-path` at the new pickle.

Per-protein output tensor [L, 5]:
  0: is_catalytic   — 1.0 if residue lies in a retained P2Rank pocket
  1: is_binding     — same as channel 0 (P2Rank does not distinguish)
  2: dist_to_nearest_active — raw Å CA-CA distance; 999.0 if no pocket
  3: proximity = exp(-dist / 6.0) in [0, 1]
  4: source_confidence = P2Rank per-residue probability of the nearest site

NOTE on fairness: this script uses ONLY the 3D structure (CA/backbone coords
from `all_structures.pkl`). No M-CSA / UniProt labels are touched, so test-time
inputs are not leaked from curated annotations.

Prerequisites
-------------
  1. Install P2Rank (requires Java 17+):
       wget https://github.com/rdk/p2rank/releases/latest/download/p2rank.tar.gz
       tar -xzf p2rank.tar.gz && export PATH=$PWD/p2rank_2.x:$PATH
  2. Verify: `prank --help`

Usage
-----
  # Full run (writes to default output path):
  python -m new_enzyme_function_prediction.features.build_predicted_masks

  # Custom parameters + keep intermediates:
  python -m new_enzyme_function_prediction.features.build_predicted_masks \
      --top-k-pockets 2 --prob-threshold 0.3 \
      --work-dir /tmp/p2rank_run \
      --output new_enzyme_function_prediction/data/predicted_active_sites.pkl

  # Debug on first 20 proteins:
  python -m new_enzyme_function_prediction.features.build_predicted_masks --limit 20

  # Then train Exp 4 with predicted masks:
  python -m new_enzyme_function_prediction.train.train_v2 \
      --config enzymeforge/configs/enzymeforge_config.yaml \
      --variant active_site_mechsplit --split mechsplit --device cuda:1 \
      --active-site-path new_enzyme_function_prediction/data/predicted_active_sites.pkl
"""

import argparse
import csv
import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch


BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_STRUCT_PKL = BASE_DIR / "data/enzymeforge/processed/all_structures.pkl"
DEFAULT_OUTPUT = BASE_DIR / "new_enzyme_function_prediction/data/predicted_active_sites.pkl"

FEAT_DIM = 5
CA_IDX = 1  # atom order in all_structures.pkl: [N, CA, C, O, CB]
ATOM_NAMES = ["N", "CA", "C", "O", "CB"]
NO_ACTIVE_DIST = 999.0

AA_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "E": "GLU", "Q": "GLN", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


# ---------------------------------------------------------------------------
# Step 1 — PDB writing
# ---------------------------------------------------------------------------

def _format_atom(serial: int, atom_name: str, res_name: str,
                 chain: str, res_id: int, x: float, y: float, z: float) -> str:
    """Emit a standards-compliant PDB ATOM record (cols 1-78)."""
    # Atom name: left-justified starting at col 14 for names shorter than 4 chars.
    if len(atom_name) == 4:
        name_field = atom_name
    else:
        name_field = f" {atom_name:<3s}"
    element = atom_name[0]  # N/C/O — sufficient for the 5 backbone atoms here
    return (
        f"ATOM  {serial:>5d} {name_field} {res_name:>3s} {chain:1s}{res_id:>4d}    "
        f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00          {element:>2s}"
    )


def write_pdb(pdb_path: Path, coords: torch.Tensor, seq: str) -> bool:
    """Write a minimal ATOM-only PDB from a [L, 5, 3] coord tensor.

    Returns False if the structure has no writable atoms (all NaN).
    """
    L = coords.shape[0]
    if len(seq) != L:
        # Truncate to the shorter of the two — structures and sequences
        # occasionally drift by a residue.
        L = min(L, len(seq))
    lines = []
    serial = 1
    for ri in range(L):
        aa = seq[ri].upper()
        res_name = AA_THREE.get(aa, "UNK")
        n_atoms = 4 if aa == "G" else 5  # glycine has no CB
        for ai in range(n_atoms):
            x, y, z = coords[ri, ai].tolist()
            if any(math.isnan(v) or math.isinf(v) for v in (x, y, z)):
                continue
            lines.append(
                _format_atom(serial, ATOM_NAMES[ai], res_name, "A", ri + 1, x, y, z)
            )
            serial += 1
    if serial == 1:
        return False
    lines.append("END")
    pdb_path.write_text("\n".join(lines) + "\n")
    return True


# ---------------------------------------------------------------------------
# Step 2 — run P2Rank
# ---------------------------------------------------------------------------

def run_p2rank(pdb_dir: Path, out_dir: Path, prank_bin: str, threads: int) -> None:
    """Run P2Rank in batch mode via a dataset (.ds) file listing PDBs."""
    ds_path = pdb_dir / "_batch.ds"
    pdbs = sorted(pdb_dir.glob("*.pdb"))
    with open(ds_path, "w") as f:
        f.write("HEADER: protein\n\n")
        for p in pdbs:
            f.write(f"{p}\n")

    cmd = [
        prank_bin, "predict",
        str(ds_path),
        "-o", str(out_dir),
        "-threads", str(threads),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
# Step 3 — parse per-residue output
# ---------------------------------------------------------------------------

def find_residues_csv(out_dir: Path, uid: str) -> Path | None:
    """Locate the P2Rank residues.csv for a given protein ID.

    P2Rank versions have varied the output layout a few times; we probe the
    likely locations.
    """
    candidates = [
        out_dir / f"{uid}.pdb_residues.csv",
        out_dir / "predictions" / f"{uid}.pdb_residues.csv",
        out_dir / "visualizations" / f"{uid}.pdb_residues.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    # Last resort: glob
    matches = list(out_dir.rglob(f"{uid}.pdb_residues.csv"))
    return matches[0] if matches else None


def parse_residues_csv(csv_path: Path, seq_len: int,
                       top_k: int, prob_threshold: float
                       ) -> tuple[list[int], list[float]]:
    """Extract (0-indexed residue positions, per-residue pocket probabilities).

    P2Rank residues.csv headers (whitespace-trimmed):
      chain, residue_label, residue_name, score, zscore, probability, pocket
    `pocket` is 0 for non-pocket residues, or the 1-based rank of the pocket
    the residue belongs to.
    """
    idxs: list[int] = []
    probs: list[float] = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return idxs, probs
        reader.fieldnames = [h.strip() for h in reader.fieldnames]
        for row in reader:
            row = {k.strip(): (v or "").strip() for k, v in row.items()}
            try:
                pocket = int(row["pocket"])
            except (KeyError, ValueError):
                continue
            if pocket <= 0 or pocket > top_k:
                continue
            try:
                prob = float(row.get("probability", "0") or 0.0)
            except ValueError:
                prob = 0.0
            if prob < prob_threshold:
                continue
            # residue_label may be just an integer ("137") or "chain_resid" ("A_42")
            label = row.get("residue_label", "")
            try:
                if "_" in label:
                    resid_1based = int(label.split("_")[1])
                else:
                    resid_1based = int(label)
            except (ValueError, IndexError):
                continue
            idx = resid_1based - 1
            if 0 <= idx < seq_len:
                idxs.append(idx)
                probs.append(prob)
    return idxs, probs


# ---------------------------------------------------------------------------
# Step 4 — build [L, 5] feature tensor matching active_site.py schema
# ---------------------------------------------------------------------------

def build_features(seq_len: int, ca_coords: torch.Tensor,
                   active_idx: list[int], active_prob: list[float]) -> torch.Tensor:
    feats = torch.zeros(seq_len, FEAT_DIM, dtype=torch.float32)
    if not active_idx:
        feats[:, 2] = NO_ACTIVE_DIST  # sentinel for "no active site"
        # proximity (ch3) stays 0, confidence (ch4) stays 0
        return feats

    idx_tensor = torch.tensor(active_idx, dtype=torch.long)
    feats[idx_tensor, 0] = 1.0
    feats[idx_tensor, 1] = 1.0

    site_coords = ca_coords[idx_tensor]                    # [S, 3]
    dists = torch.cdist(ca_coords, site_coords)            # [L, S]
    min_d, argmin = dists.min(dim=1)                       # [L], [L]
    feats[:, 2] = min_d
    feats[:, 3] = torch.exp(-min_d / 6.0)

    prob_tensor = torch.tensor(active_prob, dtype=torch.float32)
    feats[:, 4] = prob_tensor[argmin]
    return feats


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", type=Path, default=DEFAULT_STRUCT_PKL,
                    help="Path to all_structures.pkl")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                    help="Where to write the predicted masks pkl")
    ap.add_argument("--prank-bin", type=str, default="prank",
                    help="P2Rank executable (must be on PATH)")
    ap.add_argument("--top-k-pockets", type=int, default=2,
                    help="Keep residues from top-K ranked pockets per protein")
    ap.add_argument("--prob-threshold", type=float, default=0.3,
                    help="Min per-residue P2Rank probability to keep")
    ap.add_argument("--threads", type=int, default=8,
                    help="P2Rank thread count")
    ap.add_argument("--work-dir", type=Path, default=None,
                    help="Keep PDBs + P2Rank output here (default: a tmp dir)")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only process the first N proteins (debugging)")
    ap.add_argument("--skip-p2rank", action="store_true",
                    help="Reuse existing P2Rank output in --work-dir; skip Step 2")
    args = ap.parse_args()

    if not args.skip_p2rank and shutil.which(args.prank_bin) is None:
        sys.exit(f"ERROR: `{args.prank_bin}` not found on PATH. "
                 f"Install P2Rank from https://github.com/rdk/p2rank/releases")

    print(f"Loading structures from {args.structures}")
    with open(args.structures, "rb") as f:
        structures = pickle.load(f)
    uids = sorted(structures.keys())
    if args.limit:
        uids = uids[: args.limit]
    print(f"  {len(uids)} proteins to process")

    work_dir = args.work_dir or Path(tempfile.mkdtemp(prefix="p2rank_masks_"))
    pdb_dir = work_dir / "pdbs"
    out_dir = work_dir / "p2rank_out"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Work dir: {work_dir}")

    # --- Step 1: dump PDBs ---
    print("\n[1/3] Writing PDBs...")
    t0 = time.time()
    written = 0
    skipped = 0
    failed = 0
    for i, uid in enumerate(uids):
        pdb_path = pdb_dir / f"{uid}.pdb"
        if pdb_path.exists() and pdb_path.stat().st_size > 0:
            skipped += 1
        else:
            coords, seq = structures[uid]
            if not isinstance(coords, torch.Tensor):
                coords = torch.as_tensor(coords)
            if write_pdb(pdb_path, coords, seq):
                written += 1
            else:
                failed += 1
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{len(uids)} ({time.time() - t0:.0f}s)")
    print(f"  wrote={written}, reused={skipped}, failed={failed} "
          f"({time.time() - t0:.0f}s)")

    # --- Step 2: run P2Rank in batch ---
    if args.skip_p2rank:
        print("\n[2/3] Skipping P2Rank (--skip-p2rank)")
    else:
        print("\n[2/3] Running P2Rank (typically 30 min – 2 h for ~50k proteins)...")
        t1 = time.time()
        run_p2rank(pdb_dir, out_dir, args.prank_bin, args.threads)
        print(f"  done in {time.time() - t1:.0f}s")

    # --- Step 3: parse and build feature tensors ---
    print("\n[3/3] Parsing P2Rank output and building feature tensors...")
    masks: dict[str, torch.Tensor] = {}
    stats = {"has_pocket": 0, "no_pocket": 0, "missing_csv": 0}
    t2 = time.time()
    for i, uid in enumerate(uids):
        coords, seq = structures[uid]
        if not isinstance(coords, torch.Tensor):
            coords = torch.as_tensor(coords)
        seq_len = coords.shape[0]
        ca = coords[:, CA_IDX, :].float()

        csv_path = find_residues_csv(out_dir, uid)
        if csv_path is None:
            stats["missing_csv"] += 1
            masks[uid] = build_features(seq_len, ca, [], [])
            continue

        idxs, probs = parse_residues_csv(
            csv_path, seq_len,
            top_k=args.top_k_pockets,
            prob_threshold=args.prob_threshold,
        )
        if idxs:
            stats["has_pocket"] += 1
        else:
            stats["no_pocket"] += 1
        masks[uid] = build_features(seq_len, ca, idxs, probs)

        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{len(uids)} ({time.time() - t2:.0f}s)")

    # --- Save ---
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(masks, f)

    total = len(uids)
    print(f"\nSaved {len(masks)} masks -> {args.output}")
    print(f"  has_pocket  : {stats['has_pocket']:6d} ({100 * stats['has_pocket'] / total:.1f}%)")
    print(f"  no_pocket   : {stats['no_pocket']:6d} ({100 * stats['no_pocket'] / total:.1f}%)")
    print(f"  missing_csv : {stats['missing_csv']:6d} ({100 * stats['missing_csv'] / total:.1f}%)")


if __name__ == "__main__":
    main()
