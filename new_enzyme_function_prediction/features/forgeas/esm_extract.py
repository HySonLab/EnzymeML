"""ESM-2 per-residue embedding extraction (post-M8, item 3 of cleanup).

Extracts per-residue ESM-2 650M embeddings (layer 33 by default) for a
set of proteins and caches them as one ``{uniprot_id}.pt`` file per
protein under ``--output-dir``. The M5 pretraining script and the M8
ablation sweep both read from this cache via the ``--esm-cache-dir`` flag.

## Why this is a separate module

ESM-2 650M weights are ~2.5 GB and require a one-time download. The
pretraining / extraction / sweep scripts all assume the cache is already
populated; this module is the one place where the cache gets built.
Keeping it in its own file means:

- The existing training + sweep tests don't need a transformers /
  fair-esm dependency.
- The cache contract is explicit: every file is
  ``[L, 1280]`` float32 on CPU. Documented, tested, never changes.
- A future swap to a different backbone (ESM-3, SaProt, ProstT5) only
  touches this file.

## Injectable model runner for testing

The extractor accepts an optional ``model_runner`` callback. When given,
it is called as ``model_runner(sequences: list[str]) → list[Tensor]``
and must return one ``[L_i, esm_dim]`` tensor per input sequence.
Production code passes ``None`` and the extractor loads ESM-2 from
HuggingFace; tests pass a tiny synthetic runner that produces
deterministic dummy embeddings without downloading any weights.

## CLI

::

    python -m new_enzyme_function_prediction.features.forgeas.esm_extract \\
        --fasta data/generated/forgeas_training/train_filtered.fasta \\
        --output-dir data/generated/esm2_650m_pt/ \\
        --device cuda:0 \\
        --batch-size 4

By default the extractor skips proteins whose ``.pt`` file already
exists — the extraction is resumable across multiple runs / GPU
preemptions.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional

import torch

logger = logging.getLogger(__name__)


DEFAULT_ESM_MODEL = "facebook/esm2_t33_650M_UR50D"
DEFAULT_ESM_LAYER = 33  # final layer of ESM-2 650M
DEFAULT_ESM_DIM = 1280


# ---------------------------------------------------------------------------
# Extraction config
# ---------------------------------------------------------------------------

@dataclass
class ExtractionConfig:
    """Knobs for the ESM extraction run."""

    fasta: Path
    output_dir: Path
    model_name: str = DEFAULT_ESM_MODEL
    layer: int = DEFAULT_ESM_LAYER
    device: str = "cpu"
    batch_size: int = 4
    max_length: int = 1024
    overwrite: bool = False


# ---------------------------------------------------------------------------
# Model runner — pluggable for testing
# ---------------------------------------------------------------------------

# A model runner takes a batch of amino-acid sequences and returns a list of
# per-residue embedding tensors (one per input sequence, shape [L_i, esm_dim]).
# The batch length and the per-sequence lengths are independent: the runner
# handles tokenization, padding, and unpadding internally.
ModelRunner = Callable[[list[str]], list[torch.Tensor]]


def build_huggingface_runner(
    *,
    model_name: str = DEFAULT_ESM_MODEL,
    layer: int = DEFAULT_ESM_LAYER,
    device: str = "cpu",
    max_length: int = 1024,
) -> ModelRunner:
    """Return a model runner backed by HuggingFace ``transformers``.

    The returned callable loads ``model_name`` once, keeps it on
    ``device``, and uses the specified hidden-state layer as the
    per-residue embedding. Amino-acid strings longer than
    ``max_length`` are truncated (ESM-2 was trained on 1022-token
    context; 1024 leaves headroom for the CLS + SEP tokens).

    The ``transformers`` import is deferred to the first call so tests
    that use a synthetic ``model_runner`` don't incur the import cost.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier. Default is ``facebook/esm2_t33_650M_UR50D``.
    layer : int
        Which hidden state to extract. Default 33 (final layer of ESM-2 650M).
    device : str
        ``"cpu"`` or ``"cuda:N"``.
    max_length : int
        Maximum sequence length (residues) that the runner will process
        before truncation.

    Returns
    -------
    A :data:`ModelRunner` callable. Subsequent calls reuse the loaded model.
    """
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
    model.to(device)
    model.eval()

    @torch.no_grad()
    def _runner(sequences: list[str]) -> list[torch.Tensor]:
        batch = tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length + 2,  # +2 for CLS + SEP
        ).to(device)

        outputs = model(**batch)
        hidden_states = outputs.hidden_states[layer]  # [B, L_max_with_special, D]

        attention_mask = batch["attention_mask"]  # [B, L_max_with_special]

        per_sequence: list[torch.Tensor] = []
        for i, seq in enumerate(sequences):
            mask = attention_mask[i].bool()
            # Drop CLS (first) and SEP (last True position) to get per-residue
            # embeddings aligned with the amino-acid sequence.
            valid_idx = mask.nonzero(as_tuple=True)[0]
            if valid_idx.numel() < 2:
                per_sequence.append(
                    torch.zeros(len(seq), hidden_states.shape[-1])
                )
                continue
            start = int(valid_idx[0]) + 1         # skip CLS
            end = int(valid_idx[-1])               # end is the SEP position (exclusive)
            per_residue = hidden_states[i, start:end].detach().cpu().float()
            per_sequence.append(per_residue)
        return per_sequence

    return _runner


# ---------------------------------------------------------------------------
# FASTA loader
# ---------------------------------------------------------------------------

def read_fasta(path: Path) -> list[tuple[str, str]]:
    """Return a list of ``(uniprot_id, sequence)`` pairs from a FASTA file."""
    pairs: list[tuple[str, str]] = []
    current_id: Optional[str] = None
    current_seq: list[str] = []
    with Path(path).open() as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    pairs.append((current_id, "".join(current_seq)))
                header_body = line[1:].strip()
                current_id = header_body.split()[0] if header_body else ""
                current_seq = []
            else:
                current_seq.append(line.strip())
    if current_id:
        pairs.append((current_id, "".join(current_seq)))
    return pairs


# ---------------------------------------------------------------------------
# Extraction driver
# ---------------------------------------------------------------------------

def extract_esm_to_cache(
    proteins: Iterable[tuple[str, str]],
    config: ExtractionConfig,
    *,
    model_runner: Optional[ModelRunner] = None,
) -> dict[str, list[str]]:
    """Run ESM extraction on ``proteins`` and write ``.pt`` files to ``output_dir``.

    ``proteins`` yields ``(uniprot_id, amino_acid_sequence)`` pairs.
    Existing cache files are skipped unless ``config.overwrite`` is True.
    When ``model_runner`` is None, a HuggingFace runner is built on
    demand via :func:`build_huggingface_runner`.

    Returns
    -------
    dict with keys ``"saved"``, ``"skipped"``, ``"failed"``. Each value
    is a list of UniProt IDs. Intended for the manifest.json output.
    """
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runner = model_runner
    saved: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []

    # Batch the proteins to amortize the cost of forward passes.
    batch: list[tuple[str, str]] = []

    def _flush() -> None:
        nonlocal runner
        if not batch:
            return
        # Lazy-load the real runner the first time we actually need it.
        if runner is None:
            logger.info("Loading ESM model %s on %s", config.model_name, config.device)
            runner = build_huggingface_runner(
                model_name=config.model_name,
                layer=config.layer,
                device=config.device,
                max_length=config.max_length,
            )
        ids = [p[0] for p in batch]
        seqs = [p[1] for p in batch]
        try:
            per_residue = runner(seqs)
        except Exception as exc:  # noqa: BLE001 — batch failure should not kill the run
            logger.warning("batch of %d failed: %s", len(batch), exc)
            failed.extend(ids)
            batch.clear()
            return
        if len(per_residue) != len(batch):
            logger.warning(
                "runner returned %d tensors for batch of %d; skipping",
                len(per_residue), len(batch),
            )
            failed.extend(ids)
            batch.clear()
            return
        for (uid, _seq), tensor in zip(batch, per_residue):
            target = output_dir / f"{uid}.pt"
            torch.save(tensor.to(torch.float32).cpu(), target)
            saved.append(uid)
        batch.clear()

    for uid, seq in proteins:
        out_path = output_dir / f"{uid}.pt"
        if out_path.exists() and not config.overwrite:
            skipped.append(uid)
            continue
        batch.append((uid, seq))
        if len(batch) >= config.batch_size:
            _flush()

    _flush()

    logger.info(
        "ESM extraction finished: saved=%d skipped=%d failed=%d",
        len(saved), len(skipped), len(failed),
    )
    return {"saved": saved, "skipped": skipped, "failed": failed}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m new_enzyme_function_prediction.features.forgeas.esm_extract",
        description="Extract ESM-2 per-residue embeddings to a per-protein cache.",
    )
    parser.add_argument("--fasta", type=Path, required=True,
                        help="Input FASTA (one protein per record).")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Where to write {uniprot_id}.pt cache files.")
    parser.add_argument("--model-name", default=DEFAULT_ESM_MODEL,
                        help="HuggingFace model identifier.")
    parser.add_argument("--layer", type=int, default=DEFAULT_ESM_LAYER,
                        help="Hidden-state layer to extract (default: last layer).")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=1024,
                        help="Truncate sequences longer than this (residues).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing cache files (default: skip them).")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    config = ExtractionConfig(
        fasta=args.fasta,
        output_dir=args.output_dir,
        model_name=args.model_name,
        layer=args.layer,
        device=args.device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        overwrite=args.overwrite,
    )

    logger.info("Reading FASTA: %s", config.fasta)
    proteins = read_fasta(config.fasta)
    logger.info("Loaded %d proteins", len(proteins))

    result = extract_esm_to_cache(proteins, config)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = config.output_dir / "esm_extraction_manifest.json"
    manifest_path.write_text(json.dumps(
        {
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "model_name": config.model_name,
            "layer": config.layer,
            "device": config.device,
            "batch_size": config.batch_size,
            "max_length": config.max_length,
            "num_saved": len(result["saved"]),
            "num_skipped": len(result["skipped"]),
            "num_failed": len(result["failed"]),
        },
        indent=2,
    ))
    logger.info("Wrote manifest: %s", manifest_path)

    return 0 if not result["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
