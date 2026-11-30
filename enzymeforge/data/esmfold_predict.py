"""ESMFold structure prediction fallback for proteins missing from AlphaFold DB.

Uses HuggingFace transformers' ESMFold implementation to predict 3D structures
from sequence alone. Called as a fallback when AlphaFold DB returns 404.

Supports CUDA, MPS (Apple Silicon), and CPU backends. Auto-detects the best
available device if ``device="auto"``.

Output: PDB files in the same cache directory, compatible with parse_pdb_structure().
"""

import logging
import gc
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

ESMFOLD_MODEL_ID = "facebook/esmfold_v1"
ESMFOLD_CHECKPOINT_INTERVAL = 50

# Per-device defaults (tuned for typical memory)
# CUDA: 24-40 GB VRAM dedicated
# MPS: 16 GB unified (shared with OS) — very conservative
# CPU: limited by RAM, no accelerator memory pressure
_DEVICE_DEFAULTS = {
    "cuda": {"max_seq_len": 1000, "chunk_size": 64},
    "mps":  {"max_seq_len": 400,  "chunk_size": 16},
    "cpu":  {"max_seq_len": 800,  "chunk_size": 32},
}


def _resolve_device(device):
    """Resolve 'auto' to the best available device."""
    import torch

    if device != "auto":
        return device

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def predict_structures_esmfold(
    sequences_dict,
    cache_dir,
    device="auto",
    chunk_size=None,
    max_seq_len=None,
):
    """Predict structures with ESMFold for proteins missing from AlphaFold DB.

    Args:
        sequences_dict: Dict mapping protein_id to amino acid sequence string.
        cache_dir: Directory to save predicted PDB files (same as AlphaFold cache).
        device: PyTorch device ("cuda", "mps", "cpu", or "auto" to detect).
        chunk_size: ESMFold trunk chunk size. Lower = less memory.
            None = auto (64 for CUDA, 32 for MPS/CPU).
        max_seq_len: Skip sequences longer than this. None = auto
            (1000 for CUDA, 512 for MPS, 800 for CPU).

    Returns:
        Dict mapping protein_id to PDB file path for successful predictions.
    """
    if not sequences_dict:
        logger.info("No sequences to predict with ESMFold")
        return {}

    device = _resolve_device(device)
    defaults = _DEVICE_DEFAULTS.get(device.split(":")[0], _DEVICE_DEFAULTS["cpu"])
    if chunk_size is None:
        chunk_size = defaults["chunk_size"]
    if max_seq_len is None:
        max_seq_len = defaults["max_seq_len"]

    logger.info("ESMFold device: %s, chunk_size: %d, max_seq_len: %d", device, chunk_size, max_seq_len)

    # Filter out already-predicted and too-long sequences
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    to_predict = {}
    skipped_existing = 0
    skipped_long = 0

    for pid, seq in sequences_dict.items():
        pdb_file = cache_path / f"{pid}.pdb"
        if pdb_file.exists() and pdb_file.stat().st_size > 0:
            skipped_existing += 1
            continue
        if len(seq) > max_seq_len:
            skipped_long += 1
            logger.info("Skipping %s: sequence length %d > %d", pid, len(seq), max_seq_len)
            continue
        to_predict[pid] = seq

    logger.info(
        "ESMFold: %d to predict, %d already cached, %d skipped (too long)",
        len(to_predict), skipped_existing, skipped_long,
    )

    if not to_predict:
        return _collect_existing(sequences_dict, cache_path)

    # Sort by sequence length (short first = less OOM risk, faster warmup)
    sorted_items = sorted(to_predict.items(), key=lambda x: len(x[1]))

    # Load model
    model, tokenizer = _load_esmfold(device, chunk_size)
    if model is None:
        return _collect_existing(sequences_dict, cache_path)

    results = {}
    total = len(sorted_items)

    try:
        from tqdm import tqdm
        iterator = tqdm(enumerate(sorted_items), total=total, desc="ESMFold", unit="seq")
    except ImportError:
        iterator = enumerate(sorted_items)

    for idx, (pid, seq) in iterator:
        pdb_file = cache_path / f"{pid}.pdb"

        pdb_string = _predict_single(model, tokenizer, seq, pid, device)

        if pdb_string is not None:
            try:
                with open(pdb_file, "w") as fh:
                    fh.write(pdb_string)
                results[pid] = str(pdb_file)
            except OSError as exc:
                logger.warning("Failed to save PDB for %s: %s", pid, exc)
        else:
            logger.warning("ESMFold prediction failed for %s", pid)

        if (idx + 1) % ESMFOLD_CHECKPOINT_INTERVAL == 0:
            logger.info(
                "ESMFold progress: %d/%d predicted (%d successful)",
                idx + 1, total, len(results),
            )

    # Unload model to free memory
    del model, tokenizer
    gc.collect()
    _clear_device_cache(device)

    # Merge with already-cached results
    all_results = _collect_existing(sequences_dict, cache_path)
    all_results.update(results)

    logger.info(
        "ESMFold complete: %d/%d new predictions, %d total with cache",
        len(results), total, len(all_results),
    )

    return all_results


def _load_esmfold(device, chunk_size):
    """Load ESMFold model and tokenizer from HuggingFace."""
    try:
        from transformers import AutoTokenizer, EsmForProteinFolding
    except ImportError:
        logger.error("transformers package required for ESMFold: pip install transformers")
        return None, None

    logger.info("Loading ESMFold model (%s) on %s...", ESMFOLD_MODEL_ID, device)

    try:
        tokenizer = AutoTokenizer.from_pretrained(ESMFOLD_MODEL_ID)
        model = EsmForProteinFolding.from_pretrained(
            ESMFOLD_MODEL_ID,
            low_cpu_mem_usage=True,
        )

        # ESM-2 language model stem must stay in fp32
        model.esm = model.esm.float()

        # For MPS: keep model in fp32 (MPS fp16 support is incomplete)
        # For CUDA: model stays in default precision
        model = model.to(device)
        model.trunk.set_chunk_size(chunk_size)
        model.eval()

        total_params = sum(p.numel() for p in model.parameters())
        logger.info("ESMFold loaded: %.1fM parameters on %s", total_params / 1e6, device)

        return model, tokenizer

    except Exception as exc:
        logger.error("Failed to load ESMFold: %s", exc)

        # If MPS fails, suggest CPU fallback
        if "mps" in str(device):
            logger.error(
                "MPS failed — ESMFold may use unsupported ops. "
                "Try device='cpu' instead."
            )

        return None, None


_STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def _predict_single(model, tokenizer, sequence, protein_id, device):
    """Run ESMFold on a single sequence, return PDB string or None."""
    import torch

    try:
        # Replace non-standard amino acids with X (unknown) for ESM tokenizer
        clean_seq = "".join(c if c in _STANDARD_AA else "X" for c in sequence.upper())
        if not clean_seq:
            logger.warning("Empty sequence after cleaning for %s", protein_id)
            return None

        inputs = tokenizer(
            [clean_seq],
            return_tensors="pt",
            add_special_tokens=False,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        # Move outputs to CPU for post-processing
        plddt = outputs.plddt[0].cpu().numpy()
        mean_plddt = float(np.mean(plddt))

        pdb_string = _output_to_pdb(outputs, sequence)

        logger.debug(
            "ESMFold %s: len=%d, mean_pLDDT=%.1f",
            protein_id, len(sequence), mean_plddt,
        )

        return pdb_string

    except RuntimeError as exc:
        error_msg = str(exc).lower()
        if "out of memory" in error_msg or "mps" in error_msg:
            logger.warning("OOM/device error for %s (len=%d): %s", protein_id, len(sequence), exc)
            _clear_device_cache(device)
        else:
            logger.warning("ESMFold runtime error for %s: %s", protein_id, exc)
        return None
    except Exception as exc:
        logger.warning("ESMFold error for %s: %s", protein_id, exc)
        return None


def _output_to_pdb(outputs, sequence):
    """Convert ESMFold output tensors to a PDB string."""
    import torch
    from transformers.models.esm.openfold_utils.protein import to_pdb, Protein
    from transformers.models.esm.openfold_utils.feats import atom14_to_atom37

    # atom14_to_atom37 expects the full outputs dict (needs residx_atom37_to_atom14)
    final_atom_positions = atom14_to_atom37(
        outputs["positions"][-1], outputs
    )
    final_atom_mask = outputs["atom37_atom_exists"]

    # plddt may be [B, L], [B, L, 1], or [B, L, bins] depending on transformers version
    plddt_raw = outputs["plddt"][0].cpu().numpy()
    # Collapse to 1-D [L] — average over extra dims if present
    if plddt_raw.ndim == 1:
        plddt_np = plddt_raw
    elif plddt_raw.ndim == 2 and plddt_raw.shape[-1] == 1:
        plddt_np = plddt_raw[:, 0]
    elif plddt_raw.ndim == 2:
        plddt_np = plddt_raw.mean(axis=-1)
    else:
        plddt_np = plddt_raw.reshape(plddt_raw.shape[0], -1).mean(axis=-1)

    protein = Protein(
        aatype=outputs["aatype"][0].cpu().numpy(),
        atom_positions=final_atom_positions[0].cpu().numpy(),
        atom_mask=final_atom_mask[0].cpu().numpy(),
        residue_index=(torch.arange(len(sequence)) + 1).numpy(),
        b_factors=plddt_np[:, None].repeat(37, axis=1),
        chain_index=np.zeros(len(sequence), dtype=np.int32),
    )

    return to_pdb(protein)


def _collect_existing(sequences_dict, cache_path):
    """Collect paths for all proteins that have cached PDB files."""
    results = {}
    for pid in sequences_dict:
        pdb_file = cache_path / f"{pid}.pdb"
        if pdb_file.exists() and pdb_file.stat().st_size > 0:
            results[pid] = str(pdb_file)
    return results


def _clear_device_cache(device):
    """Clear GPU/accelerator cache."""
    try:
        import torch
        device_type = device.split(":")[0] if isinstance(device, str) else "cpu"
        if device_type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif device_type == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass
