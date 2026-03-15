#!/usr/bin/env python3
"""Standalone embedding generation script — memory-efficient version.

Saves each embedding as an individual .pt file to avoid holding all tensors
in memory. Only loads the model + one sequence at a time.

Usage (on remote server):
    cd ~/Documents/ai-researcher/EnzymeML
    python scripts/run_embeddings.py

    # To consolidate individual .pt files into all_embeddings.pkl:
    python scripts/run_embeddings.py --consolidate

Resumes automatically by checking which .pt files already exist.
"""

import argparse
import gc
import logging
import os
import pickle
import resource
import sys

import torch

# Add project root to path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("run_embeddings")

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

OUTPUT_DIR = os.path.join(BASE_DIR, "data", "enzymeforge", "processed")
EMB_DIR = os.path.join(OUTPUT_DIR, "embeddings_pt")
FINAL_OUTPUT = os.path.join(OUTPUT_DIR, "all_embeddings.pkl")
OLD_CHECKPOINT = os.path.join(BASE_DIR, "data", "enzymeforge", "embeddings", "checkpoint_esmc-local.pkl")
STANDARD_AAS = frozenset("ACDEFGHIKLMNPQRSTVWY")
MAX_SEQ_LEN = 2048


def get_ram_gb():
    """Get current RSS in GB."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_maxrss / (1024 ** 2)  # Linux: KB -> GB


def load_sequences():
    """Load sequences from clean_records, return {pid: seq}."""
    records_path = os.path.join(OUTPUT_DIR, "clean_records.pkl")
    with open(records_path, "rb") as f:
        records = pickle.load(f)

    sequences = {}
    for rec in records:
        entry = rec["entry"]
        if entry not in sequences:
            sequences[entry] = rec["sequence"]
    logger.info("Loaded %d unique sequences", len(sequences))
    return sequences


def migrate_old_checkpoint():
    """Convert old monolithic checkpoint to per-file .pt format."""
    if not os.path.exists(OLD_CHECKPOINT):
        return 0

    logger.info("Migrating old checkpoint %s to per-file format...", OLD_CHECKPOINT)
    migrated = 0

    # Load in chunks to avoid OOM — use pickle streaming
    with open(OLD_CHECKPOINT, "rb") as f:
        data = pickle.load(f)

    for pid, tensor in data.items():
        pt_path = os.path.join(EMB_DIR, f"{pid}.pt")
        if not os.path.exists(pt_path):
            # Squeeze batch dim if present
            if tensor.dim() == 3 and tensor.shape[0] == 1:
                tensor = tensor.squeeze(0)
            # Convert to float32 if needed
            if tensor.dtype != torch.float32:
                tensor = tensor.float()
            torch.save(tensor, pt_path)
            migrated += 1

    del data
    gc.collect()
    logger.info("Migrated %d embeddings from old checkpoint", migrated)
    return migrated


def consolidate():
    """Verify all .pt files and report stats.

    The full embedding set (~120 GB) is too large to load into a single dict.
    Instead, the data loader uses LazyEmbeddingDict to load .pt files on demand.
    """
    logger.info("Verifying .pt files in %s...", EMB_DIR)

    pt_files = sorted(f for f in os.listdir(EMB_DIR) if f.endswith(".pt"))
    logger.info("Found %d .pt files", len(pt_files))

    # Verify a sample of files
    errors = 0
    sample_shapes = []
    for i, fname in enumerate(pt_files):
        if i < 5 or i % 5000 == 0:
            try:
                tensor = torch.load(
                    os.path.join(EMB_DIR, fname),
                    map_location="cpu", weights_only=True,
                )
                sample_shapes.append((fname[:-3], tensor.shape, tensor.dtype))
                del tensor
            except Exception as e:
                logger.error("Bad file %s: %s", fname, e)
                errors += 1

    logger.info("Sample embeddings:")
    for pid, shape, dtype in sample_shapes:
        logger.info("  %s: shape=%s dtype=%s", pid, shape, dtype)

    if errors:
        logger.warning("%d corrupt files found", errors)
    else:
        logger.info("All sampled files OK")

    # Load sequences to check coverage
    all_sequences = load_sequences()
    pt_ids = frozenset(f[:-3] for f in pt_files)
    covered = sum(1 for pid in all_sequences if pid in pt_ids)
    logger.info(
        "Coverage: %d/%d sequences have embeddings (%.1f%%)",
        covered, len(all_sequences), 100 * covered / max(len(all_sequences), 1),
    )
    missing = [pid for pid in all_sequences if pid not in pt_ids]
    if missing:
        logger.info("Missing %d (first 10): %s", len(missing), missing[:10])

    logger.info(
        "\nTo use in training, set embed_pt_dir in config:\n"
        "  data.ec.embed_pt_dir: data/enzymeforge/processed/embeddings_pt"
    )


def generate():
    """Generate embeddings, saving each as individual .pt file."""
    os.makedirs(EMB_DIR, exist_ok=True)

    # Migrate old checkpoint if it exists
    migrate_old_checkpoint()

    # Load sequences
    all_sequences = load_sequences()

    # Check which are already done (just filenames, no tensor loading)
    existing = frozenset(
        f[:-3] for f in os.listdir(EMB_DIR) if f.endswith(".pt")
    )
    logger.info("Already have %d embeddings as .pt files", len(existing))

    # Filter remaining
    remaining = {}
    skipped_bad = 0
    for pid, seq in all_sequences.items():
        if pid in existing:
            continue
        if len(seq) > MAX_SEQ_LEN:
            continue
        if not seq or not all(c in STANDARD_AAS for c in seq.upper()):
            skipped_bad += 1
            continue
        remaining[pid] = seq

    logger.info(
        "Total=%d | done=%d | remaining=%d | skipped_bad=%d",
        len(all_sequences), len(existing), len(remaining), skipped_bad,
    )

    if not remaining:
        logger.info("All embeddings already computed!")
        return

    # Free memory
    del all_sequences, existing
    gc.collect()

    logger.info("RAM before model load: %.1f GB", get_ram_gb())

    # Load model
    from esm.models.esmc import ESMC
    from esm.sdk.api import ESMProtein, LogitsConfig

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(device)
        logger.info("GPU: %.1f GB free / %.1f GB total", free / 1e9, total / 1e9)

    model = ESMC.from_pretrained("esmc_600m").to(device).eval()
    logits_config = LogitsConfig(sequence=True, return_embeddings=True)

    logger.info("RAM after model load: %.1f GB", get_ram_gb())

    # Warmup
    with torch.no_grad():
        test = ESMProtein(sequence="ACDEFGHIKLMNPQRSTVWY")
        out = model.logits(model.encode(test), logits_config)
        logger.info("Warmup OK — shape: %s", out.embeddings.shape)
        del test, out
        torch.cuda.empty_cache()

    # Process
    protein_ids = sorted(remaining.keys())
    failed = 0
    success = 0

    logger.info("Starting inference on %d sequences...", len(protein_ids))

    for idx, pid in enumerate(protein_ids):
        seq = remaining[pid]

        if idx < 10 or idx % 500 == 0:
            logger.info(
                "[%d/%d] %s (len=%d) | RAM=%.1f GB",
                idx, len(protein_ids), pid, len(seq), get_ram_gb(),
            )
            sys.stdout.flush()

        pt_path = os.path.join(EMB_DIR, f"{pid}.pt")

        try:
            with torch.no_grad():
                protein = ESMProtein(sequence=seq)
                protein_tensor = model.encode(protein)
                output = model.logits(protein_tensor, logits_config)
                emb = output.embeddings

                if isinstance(emb, torch.Tensor):
                    emb = emb.detach().float().cpu()
                    if emb.dim() == 3 and emb.shape[0] == 1:
                        emb = emb.squeeze(0)
                else:
                    emb = torch.tensor(emb, dtype=torch.float32)

                # Save immediately to disk, don't accumulate in memory
                torch.save(emb, pt_path)
                success += 1

                del protein, protein_tensor, output, emb

        except torch.cuda.OutOfMemoryError:
            logger.warning("CUDA OOM: %s (len=%d)", pid, len(seq))
            failed += 1
            torch.cuda.empty_cache()

        except Exception:
            logger.warning("Failed: %s", pid, exc_info=True)
            failed += 1

        if idx % 100 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

    logger.info("Done! %d success, %d failed", success, failed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--consolidate", action="store_true",
        help="Merge individual .pt files into all_embeddings.pkl",
    )
    args = parser.parse_args()

    if args.consolidate:
        consolidate()
    else:
        generate()
        logger.info("Run with --consolidate to create all_embeddings.pkl")


if __name__ == "__main__":
    main()
