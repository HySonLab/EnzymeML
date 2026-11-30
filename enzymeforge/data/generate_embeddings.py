"""Generate per-residue protein sequence embeddings.

Supports three backends:
  - ESM-C local (preferred, 1152-dim) — runs on local GPU, no API limits
  - ESM-C API (1152-dim) via EvolutionaryScale Forge API (rate-limited)
  - ProtTrans T5-XL (fallback, 1024-dim) using local HuggingFace model

Output format matches data_loader_ec.py expectations:
    embed_dict = {protein_id: torch.Tensor([L, D])}

Usage:
    python data/generate_embeddings.py --input sequences.pkl --backend esmc-local \\
        --output embeddings.pkl --device cuda:0
    python data/generate_embeddings.py --input sequences.pkl --backend esm-c \\
        --output embeddings.pkl --device cuda:0
    python data/generate_embeddings.py --input sequences.pkl --backend prottrans \\
        --model-path prot_t5_xl_uniref50 --output embeddings.pkl
"""

import argparse
import logging
import os
import pickle
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CHECKPOINT_INTERVAL = 25
ESM_C_DIM = 1152
PROTTRANS_DIM = 1024
MAX_RETRIES = 3
INITIAL_BACKOFF_SECONDS = 2.0
ESMC_CONCURRENT_WORKERS = 16  # parallel API calls to Forge
ESMC_RATE_LIMIT_PER_SEC = 20  # max requests/second (encode + logits = 2 per protein)
ESMC_LOCAL_MAX_SEQ_LEN = 2048  # max sequence length for local ESM-C inference

# Local ESM-C model variants: name -> (approximate VRAM, embedding dim)
ESMC_LOCAL_MODELS = {
    "esmc_300m": ("~2 GB", 960),
    "esmc_600m": ("~4 GB", 1152),
    "esmc_6b": ("~24 GB", 1152),
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_embeddings(
    sequences,
    backend="esmc-local",
    config=None,
    device="cuda:0",
    cache_dir="data/embedding_cache",
    batch_size=8,
):
    """Generate per-residue embeddings for protein sequences.

    Args:
        sequences: ``{protein_id: sequence_str}``
        backend: ``"esmc-local"`` (local GPU, 1152-dim, no limits),
            ``"esm-c"`` (Forge API, 1152-dim, rate-limited), or
            ``"prottrans"`` (local, 1024-dim).
        config: Optional dict with backend-specific settings. Falls back to
            configs/configs.yaml when None.
        device: Torch device string (used by esmc-local and prottrans).
        cache_dir: Directory for intermediate checkpoint files.
        batch_size: Number of sequences per forward pass (ProtTrans only;
            ESM-C processes one at a time).

    Returns:
        ``{protein_id: torch.Tensor [L, D]}`` where D is 1152 (ESM-C) or
        1024 (ProtTrans).
    """
    if config is None:
        config = _load_default_config()

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    cached = _load_cache(cache_path, backend)
    remaining = {
        pid: seq for pid, seq in sequences.items() if pid not in cached
    }

    if not remaining:
        logger.info("All %d sequences already cached — nothing to do", len(sequences))
        return _select_requested(cached, sequences)

    logger.info(
        "Backend=%s | total=%d | cached=%d | remaining=%d",
        backend, len(sequences), len(cached), len(remaining),
    )

    if backend == "esmc-local":
        new_embeddings = _generate_esmc_local(
            remaining, config, device, cache_path, cached,
        )
    elif backend == "esm-c":
        new_embeddings = _generate_esmc(remaining, config, cache_path, cached)
    elif backend == "prottrans":
        new_embeddings = _generate_prottrans(
            remaining, config, device, batch_size, cache_path, cached,
        )
    else:
        raise ValueError(
            f"Unknown backend: {backend!r}. "
            "Use 'esmc-local', 'esm-c', or 'prottrans'."
        )

    merged = {**cached, **new_embeddings}
    return _select_requested(merged, sequences)


# ---------------------------------------------------------------------------
# ESM-C local backend (no API limits, runs on local GPU)
# ---------------------------------------------------------------------------


def _generate_esmc_local(sequences, config, device, cache_path, cached):
    """Generate embeddings using a local ESM-C model (no API needed).

    Supports esmc_300m (960-dim), esmc_600m (1152-dim), esmc_6b (1152-dim).
    Default: esmc_600m — best quality/VRAM tradeoff.

    Memory-safe: loads model in float16, wraps inference in torch.no_grad(),
    catches per-sequence OOM errors, and flushes GPU cache periodically.
    """
    try:
        from esm.models.esmc import ESMC
        from esm.sdk.api import ESMProtein, LogitsConfig
    except ImportError as exc:
        raise ImportError(
            "Local ESM-C backend requires the 'esm' package. "
            "Install with: pip install esm"
        ) from exc

    esm_config = config.get("esm", {})
    model_name = esm_config.get("local_model", "esmc_600m")

    if model_name not in ESMC_LOCAL_MODELS:
        raise ValueError(
            f"Unknown local ESM-C model: {model_name!r}. "
            f"Available: {list(ESMC_LOCAL_MODELS.keys())}"
        )

    vram, dim = ESMC_LOCAL_MODELS[model_name]
    torch_device = torch.device(device)

    # Log GPU memory before loading
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(torch_device)
        logger.info(
            "GPU memory before model load: %.1f GB free / %.1f GB total",
            free / 1e9, total / 1e9,
        )

    logger.info(
        "Loading local ESM-C model: %s (dim=%d, VRAM=%s) on %s (float32)",
        model_name, dim, vram, device,
    )

    model = ESMC.from_pretrained(model_name).to(torch_device).eval()

    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(torch_device)
        logger.info(
            "GPU memory after model load: %.1f GB free / %.1f GB total",
            free / 1e9, total / 1e9,
        )

    logits_config = LogitsConfig(sequence=True, return_embeddings=True)

    # Warmup: run a short test sequence to catch CUDA errors early
    logger.info("Running warmup inference...")
    try:
        with torch.no_grad():
            test_protein = ESMProtein(sequence="ACDEFGHIKLMNPQRSTVWY")
            test_tensor = model.encode(test_protein)
            test_output = model.logits(test_tensor, logits_config)
            torch.cuda.synchronize()
            warmup_shape = test_output.embeddings.shape
            logger.info("Warmup OK — output shape: %s", warmup_shape)
            del test_protein, test_tensor, test_output
            torch.cuda.empty_cache()
    except Exception as e:
        logger.error("Warmup inference FAILED: %s", e, exc_info=True)
        logger.error(
            "ESM-C cannot run on this device. "
            "Try: (1) different CUDA version, (2) esmc_300m, or (3) prottrans backend"
        )
        raise

    protein_ids = sorted(sequences.keys())
    results = {}
    failed_count = 0
    skipped_long = 0
    skipped_bad = []
    processed_since_checkpoint = 0

    # Validate sequences upfront — skip those with non-standard characters
    standard_aas = frozenset("ACDEFGHIKLMNPQRSTVWY")
    valid_ids = []
    for pid in protein_ids:
        seq = sequences[pid]
        if len(seq) > ESMC_LOCAL_MAX_SEQ_LEN:
            logger.warning("Skipping %s: length %d > %d max", pid, len(seq), ESMC_LOCAL_MAX_SEQ_LEN)
            skipped_long += 1
        elif not seq or not all(c in standard_aas for c in seq.upper()):
            bad_chars = sorted(set(seq.upper()) - standard_aas)
            logger.warning("Skipping %s: non-standard chars %s in sequence", pid, bad_chars)
            skipped_bad = [*skipped_bad, pid]
        else:
            valid_ids = [*valid_ids, pid]

    logger.info(
        "Sequences: %d valid, %d too long, %d bad chars",
        len(valid_ids), skipped_long, len(skipped_bad),
    )

    for idx, pid in enumerate(
        tqdm(valid_ids, desc=f"ESM-C local ({model_name})", unit="seq")
    ):
        seq = sequences[pid]

        # Log every sequence so we can identify the crasher
        if idx < 60 or idx % 500 == 0:
            logger.info("Processing [%d/%d] %s (len=%d)", idx, len(valid_ids), pid, len(seq))
            sys.stdout.flush()

        try:
            with torch.no_grad():
                protein = ESMProtein(sequence=seq)
                protein_tensor = model.encode(protein)
                output = model.logits(protein_tensor, logits_config)
                embedding = output.embeddings

                if isinstance(embedding, torch.Tensor):
                    # Squeeze batch dim if present: [1, L, D] -> [L, D]
                    emb = embedding.detach().float().cpu()
                    if emb.dim() == 3 and emb.shape[0] == 1:
                        emb = emb.squeeze(0)
                    results[pid] = emb
                else:
                    results[pid] = torch.tensor(embedding, dtype=torch.float32)

                # Delete intermediates to free GPU memory
                del protein, protein_tensor, output, embedding

        except torch.cuda.OutOfMemoryError:
            logger.warning("CUDA OOM for %s (len=%d) — skipping", pid, len(seq))
            failed_count += 1
            torch.cuda.empty_cache()

        except Exception:
            logger.warning("ESM-C local failed for %s", pid, exc_info=True)
            failed_count += 1

        # Flush GPU cache every 50 sequences
        if idx % 50 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

        processed_since_checkpoint += 1
        if processed_since_checkpoint >= CHECKPOINT_INTERVAL:
            _save_checkpoint(cache_path, "esmc-local", {**cached, **results})
            processed_since_checkpoint = 0

    _save_checkpoint(cache_path, "esmc-local", {**cached, **results})
    logger.info(
        "ESM-C local: generated %d embeddings (%d failed, %d skipped long)",
        len(results), failed_count, skipped_long,
    )
    return results


# ---------------------------------------------------------------------------
# ESM-C API backend (concurrent batch processing, rate-limited)
# ---------------------------------------------------------------------------


def _generate_esmc(sequences, config, cache_path, cached):
    """Generate embeddings via ESM-C 6B Forge API with concurrent workers."""
    try:
        from esm.sdk.api import ESMProtein, LogitsConfig
        from esm.sdk import client as esm_client
    except ImportError as exc:
        raise ImportError(
            "ESM-C backend requires the 'esm' package. "
            "Install with: pip install esm"
        ) from exc

    esm_config = config.get("esm", {})
    token = esm_config.get("token") or os.environ.get("ESM_API_TOKEN")
    if not token:
        raise ValueError(
            "ESM-C API token not found. Set it in configs/configs.yaml "
            "under esm.token or export ESM_API_TOKEN."
        )

    model_name = esm_config.get("model", "esmc-6b-2024-12")
    url = esm_config.get("url", "https://forge.evolutionaryscale.ai")
    num_workers = esm_config.get("concurrent_workers", ESMC_CONCURRENT_WORKERS)

    logger.info(
        "Connecting to ESM-C Forge API: model=%s url=%s workers=%d",
        model_name, url, num_workers,
    )
    model = esm_client(model=model_name, url=url, token=token)
    logits_config = LogitsConfig(sequence=True, return_embeddings=True)

    # Token-bucket rate limiter shared across all workers
    rate_limiter = _TokenBucketRateLimiter(
        tokens_per_sec=ESMC_RATE_LIMIT_PER_SEC,
    )

    protein_ids = sorted(sequences.keys())
    results = {}
    failed_count = 0
    processed_since_checkpoint = 0

    progress = tqdm(total=len(protein_ids), desc="ESM-C embeddings", unit="seq")

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {}
        for pid in protein_ids:
            future = executor.submit(
                _esmc_single, model, sequences[pid], pid,
                logits_config, rate_limiter,
            )
            futures[future] = pid

        for future in as_completed(futures):
            pid = futures[future]
            try:
                embedding = future.result()
                if embedding is not None:
                    results[pid] = embedding
                else:
                    failed_count += 1
            except Exception:
                logger.error("Unexpected error for %s", pid, exc_info=True)
                failed_count += 1

            processed_since_checkpoint += 1
            progress.update(1)

            if processed_since_checkpoint >= CHECKPOINT_INTERVAL:
                _save_checkpoint(cache_path, "esm-c", {**cached, **results})
                processed_since_checkpoint = 0

    progress.close()
    _save_checkpoint(cache_path, "esm-c", {**cached, **results})
    logger.info(
        "ESM-C: generated %d embeddings (%d failed) using %d workers",
        len(results), failed_count, num_workers,
    )
    return results


def _esmc_single(model, sequence, protein_id, logits_config, rate_limiter):
    """Encode a single sequence with rate limiting and retries."""
    from esm.sdk.api import ESMProtein

    backoff = INITIAL_BACKOFF_SECONDS
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            rate_limiter.acquire()  # wait for rate limit token
            protein = ESMProtein(sequence=sequence)
            protein_tensor = model.encode(protein)

            rate_limiter.acquire()  # second call also rate-limited
            output = model.logits(protein_tensor, logits_config)
            embedding = output.embeddings

            if isinstance(embedding, torch.Tensor):
                return embedding.detach().cpu()

            return torch.tensor(embedding, dtype=torch.float32)

        except Exception:
            logger.warning(
                "ESM-C failed for %s (attempt %d/%d)",
                protein_id, attempt, MAX_RETRIES,
                exc_info=True,
            )
            if attempt < MAX_RETRIES:
                time.sleep(backoff)
                backoff *= 2

    logger.error("ESM-C: giving up on %s after %d attempts", protein_id, MAX_RETRIES)
    return None


class _TokenBucketRateLimiter:
    """Thread-safe token bucket rate limiter.

    Ensures no more than ``tokens_per_sec`` calls to ``acquire()`` per
    second across all threads.
    """

    def __init__(self, tokens_per_sec):
        self._interval = 1.0 / tokens_per_sec
        self._lock = threading.Lock()
        self._next_allowed = time.monotonic()

    def acquire(self):
        """Block until a rate-limit token is available."""
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                wait = self._next_allowed - now
                self._next_allowed += self._interval
            else:
                wait = 0.0
                self._next_allowed = now + self._interval

        if wait > 0:
            time.sleep(wait)


# ---------------------------------------------------------------------------
# ProtTrans backend
# ---------------------------------------------------------------------------


def _generate_prottrans(sequences, config, device, batch_size, cache_path, cached):
    """Generate embeddings with local ProtTrans T5-XL model."""
    try:
        from transformers import T5EncoderModel, T5Tokenizer
    except ImportError as exc:
        raise ImportError(
            "ProtTrans backend requires the 'transformers' package. "
            "Install with: pip install transformers sentencepiece"
        ) from exc

    prottrans_config = config.get("prot_trans", {})
    model_path = prottrans_config.get("path", "prot_t5_xl_uniref50")

    logger.info("Loading ProtTrans model from %s", model_path)
    tokenizer = T5Tokenizer.from_pretrained(model_path, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(model_path)

    torch_device = torch.device(device if torch.cuda.is_available() else "cpu")
    model = model.to(torch_device).eval()
    logger.info("ProtTrans model loaded on %s", torch_device)

    protein_ids = sorted(sequences.keys())
    results = {}
    processed_since_checkpoint = 0

    for batch_start in tqdm(
        range(0, len(protein_ids), batch_size),
        desc="ProtTrans embeddings",
        total=(len(protein_ids) + batch_size - 1) // batch_size,
    ):
        batch_ids = protein_ids[batch_start : batch_start + batch_size]
        batch_seqs = [sequences[pid] for pid in batch_ids]

        batch_results = _prottrans_batch(
            tokenizer, model, batch_ids, batch_seqs, torch_device,
        )
        results.update(batch_results)
        processed_since_checkpoint += len(batch_ids)

        if processed_since_checkpoint >= CHECKPOINT_INTERVAL:
            _save_checkpoint(cache_path, "prottrans", {**cached, **results})
            processed_since_checkpoint = 0

    _save_checkpoint(cache_path, "prottrans", {**cached, **results})
    logger.info(
        "ProtTrans: generated %d embeddings (%d failed)",
        len(results), len(sequences) - len(results),
    )
    return results


def _prottrans_batch(tokenizer, model, protein_ids, sequences, device):
    """Process a single batch through ProtTrans.

    Returns dict of {protein_id: Tensor [L, 1024]} for successfully
    processed sequences. Failed sequences are logged and skipped.
    """
    # Space-separate amino acids and replace rare codes
    prepared = [
        re.sub(r"[UZOB]", "X", " ".join(list(seq)))
        for seq in sequences
    ]

    results = {}
    try:
        ids = tokenizer.batch_encode_plus(
            prepared, add_special_tokens=True, padding="longest",
            return_tensors="pt",
        )
        input_ids = ids["input_ids"].to(device)
        attention_mask = ids["attention_mask"].to(device)

        with torch.no_grad():
            output = model(input_ids=input_ids, attention_mask=attention_mask)

        embeddings = output.last_hidden_state.cpu()

        for i, pid in enumerate(protein_ids):
            seq_len = int(attention_mask[i].sum()) - 1  # exclude EOS token
            if seq_len <= 0:
                logger.warning("ProtTrans: empty embedding for %s — skipping", pid)
                continue
            results[pid] = embeddings[i, :seq_len, :].clone()

    except Exception:
        logger.error(
            "ProtTrans batch failed for proteins: %s",
            ", ".join(protein_ids),
            exc_info=True,
        )

    return results


# ---------------------------------------------------------------------------
# Caching helpers
# ---------------------------------------------------------------------------


def _cache_file_path(cache_dir, backend):
    """Return the checkpoint pickle path for a given backend."""
    return Path(cache_dir) / f"checkpoint_{backend}.pkl"


def _load_cache(cache_dir, backend):
    """Load previously saved checkpoint, returning empty dict if none exists."""
    path = _cache_file_path(cache_dir, backend)
    if not path.exists():
        return {}

    logger.info("Loading checkpoint from %s", path)
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
        logger.info("Restored %d cached embeddings", len(data))
        return data
    except Exception:
        logger.warning("Failed to load checkpoint %s — starting fresh", path, exc_info=True)
        return {}


def _save_checkpoint(cache_dir, backend, embed_dict):
    """Atomically write checkpoint to disk."""
    path = _cache_file_path(cache_dir, backend)
    tmp_path = path.with_suffix(".pkl.tmp")
    try:
        with open(tmp_path, "wb") as f:
            pickle.dump(embed_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_path.replace(path)
        logger.info("Checkpoint saved: %d embeddings → %s", len(embed_dict), path)
    except Exception:
        logger.error("Failed to save checkpoint to %s", path, exc_info=True)
        if tmp_path.exists():
            tmp_path.unlink()


# ---------------------------------------------------------------------------
# Config / utility helpers
# ---------------------------------------------------------------------------


def _load_default_config():
    """Load configs/configs.yaml relative to this file's project root."""
    config_path = Path(__file__).resolve().parent.parent / "configs" / "configs.yaml"
    if not config_path.exists():
        logger.warning("Default config not found at %s — using empty config", config_path)
        return {}

    try:
        import yaml
    except ImportError as exc:
        raise ImportError("Loading YAML config requires PyYAML: pip install pyyaml") from exc

    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _select_requested(full_dict, requested_sequences):
    """Return only the protein IDs that were requested."""
    return {pid: full_dict[pid] for pid in requested_sequences if pid in full_dict}


def _load_sequences(path):
    """Load sequences from a pickle file.

    Supports two formats:
      - ``{protein_id: sequence_str}``
      - ``{protein_id: [sequence_str, ...]}`` (takes first element)
    """
    filepath = Path(path)
    if not filepath.exists():
        raise FileNotFoundError(f"Input file not found: {filepath}")

    with open(filepath, "rb") as f:
        raw = pickle.load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict, got {type(raw).__name__}")

    sequences = {}
    for pid, value in raw.items():
        if isinstance(value, str):
            sequences[pid] = value
        elif isinstance(value, (list, tuple)) and len(value) > 0:
            sequences[pid] = str(value[0])
        else:
            logger.warning("Skipping %s: unexpected value type %s", pid, type(value).__name__)

    logger.info("Loaded %d sequences from %s", len(sequences), filepath)
    return sequences


def _save_output(embed_dict, output_path):
    """Save final embeddings dict to pickle."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    tmp = out.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(embed_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(out)

    logger.info("Saved %d embeddings to %s", len(embed_dict), out)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Generate per-residue protein sequence embeddings.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python data/generate_embeddings.py --input sequences.pkl --backend esm-c\n"
            "  python data/generate_embeddings.py --input sequences.pkl --backend prottrans "
            "--model-path prot_t5_xl_uniref50\n"
        ),
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to pickle file with {protein_id: sequence_str} or {protein_id: [sequence, ...]}",
    )
    parser.add_argument(
        "--backend", choices=["esmc-local", "esm-c", "prottrans"], default="esmc-local",
        help="Embedding backend (default: esmc-local)",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output pickle path. Defaults to data/ec/<backend>_embeddings.pkl",
    )
    parser.add_argument(
        "--device", default="cuda:0",
        help="Torch device for ProtTrans (default: cuda:0)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=8,
        help="Batch size for ProtTrans (default: 8; ignored for ESM-C)",
    )
    parser.add_argument(
        "--cache-dir", default="data/embedding_cache",
        help="Directory for intermediate checkpoints (default: data/embedding_cache)",
    )
    parser.add_argument(
        "--model-path", default=None,
        help="Override ProtTrans model path (default: from config)",
    )
    parser.add_argument(
        "--esm-token", default=None,
        help="ESM-C API token (overrides config and ESM_API_TOKEN env var)",
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Number of concurrent ESM-C API workers (default: 16; ignored for ProtTrans)",
    )
    parser.add_argument(
        "--config", default=None,
        help="Path to configs/configs.yaml (auto-detected if not set)",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Load config
    if args.config:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("YAML config requires PyYAML: pip install pyyaml") from exc
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
    else:
        config = _load_default_config()

    # CLI overrides
    if args.model_path:
        config.setdefault("prot_trans", {})["path"] = args.model_path

    if args.esm_token:
        config.setdefault("esm", {})["token"] = args.esm_token

    if args.workers is not None:
        config.setdefault("esm", {})["concurrent_workers"] = args.workers

    # Load sequences
    sequences = _load_sequences(args.input)
    if not sequences:
        logger.error("No valid sequences found in %s", args.input)
        sys.exit(1)

    # Generate embeddings
    embed_dict = generate_embeddings(
        sequences=sequences,
        backend=args.backend,
        config=config,
        device=args.device,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
    )

    # Save output
    output_path = args.output or f"data/ec/{args.backend.replace('-', '_')}_embeddings.pkl"
    _save_output(embed_dict, output_path)

    # Summary
    if embed_dict:
        sample_pid = next(iter(embed_dict))
        sample_shape = embed_dict[sample_pid].shape
        logger.info(
            "Done — %d embeddings, sample shape: %s (protein: %s)",
            len(embed_dict), sample_shape, sample_pid,
        )
    else:
        logger.warning("No embeddings generated — check logs for errors")
        sys.exit(1)


if __name__ == "__main__":
    main()
