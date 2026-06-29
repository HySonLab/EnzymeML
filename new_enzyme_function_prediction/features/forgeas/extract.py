"""ForgeAS feature extraction (milestone M6).

Loads a trained :class:`ForgeASModel` + an optional :class:`IsotonicCatalyticCalibrator`,
runs ``num_mc_passes`` forward passes with dropout active, and writes a
``[L, 130]`` per-residue feature tensor to disk for every protein in the
supplied list. This cached tensor is what EnzymeForge v2 will eventually
consume as a fourth BridgeNet modality (milestone M7).

## Output tensor layout

For a protein of length L the extractor writes a single ``[L, 130]``
float32 tensor with the following column layout (matches §4.8 and §6.1
of the design doc):

| Slice         | Dim | Semantics                                                          |
|---------------|----:|--------------------------------------------------------------------|
| ``[:, 0]``    |   1 | Calibrated per-residue catalytic probability in [0, 1]             |
| ``[:, 1]``    |   1 | Per-residue epistemic uncertainty (std over MC-dropout passes)     |
| ``[:, 2:130]``| 128 | Mean active-site embedding across MC passes, re-normalized to unit |

If no calibrator is supplied, ``[:, 0]`` is the raw mean catalytic
probability (still in [0, 1]) and a warning is logged. Downstream code
consuming the cache can always trust the layout and dtype.

## MC dropout protocol

Dropout is enabled by calling ``model.train()`` on the whole model
before the N forward passes. ForgeAS has no BatchNorm layers (only
LayerNorm), so this does not affect any other normalization statistics.
The extraction loop itself is wrapped in ``@torch.no_grad`` to avoid
tracking gradients during inference.

For ``num_mc_passes=1`` the per-residue uncertainty column is all zeros
(std of a single element is undefined). Tests assert this explicitly.

## API

- :class:`ExtractionConfig` — hyperparameters for extraction.
- :func:`collect_scores_and_labels` — helper that runs the model in eval
  mode on a list of :class:`ProteinExample` and returns flat (score, label)
  arrays suitable for calibrator fitting.
- :class:`ForgeASFeatureExtractor` — the extractor class.
- :func:`main` / CLI — extract features for a list of UniProt IDs from
  on-disk pickles, writing to ``--output-dir``.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from new_enzyme_function_prediction.features.forgeas.calibration import (
    IsotonicCatalyticCalibrator,
)
from new_enzyme_function_prediction.features.forgeas.model import (
    DEFAULT_ACTIVE_SITE_DIM,
    ForgeASModel,
)
from new_enzyme_function_prediction.features.forgeas.pretrain import (
    CatalyticLabelBuilder,
    ProteinExample,
    TrainingConfig,
    _build_training_examples,
)

logger = logging.getLogger(__name__)

# Total width of the per-residue feature tensor (§4.8):
# 1 calibrated score + 1 uncertainty + 128 embedding = 130.
FEATURE_WIDTH = 2 + DEFAULT_ACTIVE_SITE_DIM


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class ExtractionConfig:
    """Knobs for the feature extraction run."""

    num_mc_passes: int = 20
    device: str = "cpu"
    output_dir: Path = Path("data/generated/forgeas_features")
    overwrite: bool = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_scores_and_labels(
    model: ForgeASModel,
    examples: Iterable[ProteinExample],
    *,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``model`` in **eval mode** over a list of examples and return
    flat ``(raw_scores, labels)`` numpy arrays suitable for calibrator fitting.

    The model is put into ``eval()`` mode (dropout off) because calibration
    should operate on the **deterministic** head output; the MC-dropout
    protocol lives inside :class:`ForgeASFeatureExtractor`.

    Residues with a negative catalytic label are dropped (the pretrain
    module only produces 0/1 labels, but this is a defensive filter in
    case a caller reuses -1 for "unknown").
    """
    device = torch.device(device)
    model.to(device)
    model.eval()

    scores_parts: list[np.ndarray] = []
    labels_parts: list[np.ndarray] = []

    for example in examples:
        graph = example.ensure_graph().to(device)
        esm = example.load_esm().to(device)
        out = model(esm, graph, return_ec=False, return_mlm=False)
        scores_parts.append(out.catalytic_scores.detach().cpu().numpy().reshape(-1))
        labels_parts.append(example.catalytic_labels.detach().cpu().numpy().reshape(-1))

    if not scores_parts:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    scores = np.concatenate(scores_parts)
    labels = np.concatenate(labels_parts)

    valid = labels >= 0
    return scores[valid], labels[valid]


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

class ForgeASFeatureExtractor:
    """Runs MC-dropout inference + calibration + caching.

    Parameters
    ----------
    model : ForgeASModel
        Trained ForgeAS model. Typically loaded from a
        ``ForgeASTrainer.save_checkpoint`` output.
    calibrator : IsotonicCatalyticCalibrator or None
        Optional fitted calibrator. If ``None``, raw MC-mean scores are
        written to the first column of the output tensor and a warning
        is logged once.
    config : ExtractionConfig or None
        Extraction hyperparameters. Defaults to ``ExtractionConfig()``.
    """

    def __init__(
        self,
        model: ForgeASModel,
        *,
        calibrator: Optional[IsotonicCatalyticCalibrator] = None,
        config: Optional[ExtractionConfig] = None,
    ) -> None:
        self.config = config or ExtractionConfig()
        self.device = torch.device(self.config.device)
        self.model = model.to(self.device)
        self.calibrator = calibrator

        if self.calibrator is None or not self.calibrator.is_fitted:
            logger.warning(
                "ForgeASFeatureExtractor: no fitted calibrator supplied — "
                "column 0 of the output tensor will hold raw MC-mean scores."
            )

    # ------------------------------------------------------------------
    # Single-protein extraction
    # ------------------------------------------------------------------

    @torch.no_grad()
    def extract_features(
        self,
        example: ProteinExample,
        *,
        num_mc_passes: Optional[int] = None,
    ) -> torch.Tensor:
        """Return the ``[L, FEATURE_WIDTH]`` tensor for a single protein.

        Performs ``num_mc_passes`` forward passes with dropout active
        (model is put into ``train()`` mode for the duration of the
        extraction call), aggregates, re-normalizes the mean embedding to
        the unit sphere, applies the calibrator (if present), and stacks
        the three slices into a single float32 tensor on CPU.
        """
        n = num_mc_passes if num_mc_passes is not None else self.config.num_mc_passes
        if n < 1:
            raise ValueError(f"num_mc_passes must be ≥ 1, got {n}")

        graph = example.ensure_graph().to(self.device)
        esm = example.load_esm().to(self.device)

        prev_training = self.model.training
        self.model.train()  # enable dropout; ForgeAS has no BN, so this is safe
        try:
            scores_stack: list[torch.Tensor] = []
            embeds_stack: list[torch.Tensor] = []
            for _ in range(n):
                out = self.model(esm, graph, return_ec=False, return_mlm=False)
                scores_stack.append(out.catalytic_scores.detach().cpu())
                embeds_stack.append(out.active_site_embed.detach().cpu())
        finally:
            self.model.train(prev_training)

        scores = torch.stack(scores_stack, dim=0)  # [N, L]
        embeds = torch.stack(embeds_stack, dim=0)  # [N, L, D]

        mean_score = scores.mean(dim=0)  # [L]
        if n > 1:
            std_score = scores.std(dim=0)
        else:
            std_score = torch.zeros_like(mean_score)

        mean_embed = embeds.mean(dim=0)            # [L, D]
        mean_embed = F.normalize(mean_embed, dim=-1)  # back onto the unit sphere

        if self.calibrator is not None and self.calibrator.is_fitted:
            calibrated = self.calibrator.transform(mean_score)
        else:
            calibrated = mean_score

        calibrated = calibrated.to(torch.float32).clamp(0.0, 1.0)
        std_score = std_score.to(torch.float32)
        mean_embed = mean_embed.to(torch.float32)

        feat = torch.cat(
            [
                calibrated.unsqueeze(-1),
                std_score.unsqueeze(-1),
                mean_embed,
            ],
            dim=-1,
        )
        if feat.shape != (example.length, FEATURE_WIDTH):
            raise RuntimeError(
                f"Feature tensor shape {tuple(feat.shape)} does not match "
                f"expected [{example.length}, {FEATURE_WIDTH}]"
            )
        return feat

    # ------------------------------------------------------------------
    # Batch extraction + on-disk cache
    # ------------------------------------------------------------------

    def extract_to_cache(
        self,
        examples: Iterable[ProteinExample],
        *,
        output_dir: Optional[Path] = None,
        overwrite: Optional[bool] = None,
        num_mc_passes: Optional[int] = None,
    ) -> dict[str, list[str]]:
        """Write ``[L, FEATURE_WIDTH]`` tensors to ``output_dir`` for every example.

        Returns a dict with two lists: ``{"saved": [...], "skipped": [...]}``
        keyed by UniProt ID. Existing files are skipped unless
        ``overwrite`` is ``True``.
        """
        out_dir = Path(output_dir or self.config.output_dir)
        over = overwrite if overwrite is not None else self.config.overwrite
        out_dir.mkdir(parents=True, exist_ok=True)

        saved: list[str] = []
        skipped: list[str] = []
        for example in examples:
            target = out_dir / f"{example.uniprot_id}.pt"
            if target.exists() and not over:
                skipped.append(example.uniprot_id)
                continue
            feat = self.extract_features(example, num_mc_passes=num_mc_passes)
            torch.save(feat, target)
            saved.append(example.uniprot_id)

        logger.info(
            "Extraction complete — saved %d, skipped %d (out_dir=%s)",
            len(saved), len(skipped), out_dir,
        )
        return {"saved": saved, "skipped": skipped}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m new_enzyme_function_prediction.features.forgeas.extract",
        description="Extract per-residue ForgeAS features for the EnzymeForge v2 cache.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to a ForgeASTrainer checkpoint (forgeas_pretrained.pt).")
    parser.add_argument("--calibrator", type=Path, default=None,
                        help="Path to a saved IsotonicCatalyticCalibrator (.pkl). Optional.")
    parser.add_argument("--uniprot-ids-file", type=Path, required=True,
                        help="Text file with one UniProt ID per line.")
    parser.add_argument("--esm-cache-dir", type=Path, required=True,
                        help="Directory of {uniprot_id}.pt ESM embeddings.")
    parser.add_argument("--structures-pkl", type=Path,
                        default=Path("data/enzymeforge/processed/all_structures.pkl"))
    parser.add_argument("--clean-records-pkl", type=Path,
                        default=Path("data/enzymeforge/processed/clean_records.pkl"))
    parser.add_argument("--uniprot-active-pkl", type=Path,
                        default=Path(
                            "new_enzyme_function_prediction/data/"
                            "uniprot_active_sites/uniprot_active_sites.pkl"
                        ))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("data/generated/forgeas_features"))
    parser.add_argument("--num-mc-passes", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def _load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device | str,
) -> tuple[ForgeASModel, TrainingConfig]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config_dict = ckpt.get("config", {})
    # Strip path fields that were serialized as strings for round-trip compatibility.
    model_kwargs = {
        k: config_dict.get(k)
        for k in (
            "esm_dim", "hidden_dim", "active_site_dim", "ec_embed_dim",
            "num_heads", "num_gat_layers", "dropout", "zero_structure",
        )
        if k in config_dict and config_dict.get(k) is not None
    }
    model = ForgeASModel(**model_kwargs)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    # Reconstruct a minimal TrainingConfig for downstream use.
    config = TrainingConfig(**{
        k: v for k, v in config_dict.items()
        if k in TrainingConfig.__dataclass_fields__ and v is not None
    })
    return model, config


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    device = torch.device(args.device)
    logger.info("Loading ForgeAS checkpoint: %s", args.checkpoint)
    model, config = _load_model_from_checkpoint(args.checkpoint, device)

    # Override data paths from CLI.
    config.esm_cache_dir = args.esm_cache_dir
    config.structures_pkl = args.structures_pkl
    config.clean_records_pkl = args.clean_records_pkl
    config.uniprot_active_pkl = args.uniprot_active_pkl
    config.device = args.device

    calibrator: Optional[IsotonicCatalyticCalibrator] = None
    if args.calibrator is not None:
        logger.info("Loading calibrator: %s", args.calibrator)
        calibrator = IsotonicCatalyticCalibrator.load(args.calibrator)
        logger.info("Calibrator metadata: %s", calibrator.metadata)

    # Load the supporting pickles.
    logger.info("Loading sequences via FASTA or UniProt ID list")
    ids_text = args.uniprot_ids_file.read_text().splitlines()
    uniprot_ids = [line.strip() for line in ids_text if line.strip()]
    logger.info("Processing %d UniProt IDs", len(uniprot_ids))

    with open(args.structures_pkl, "rb") as fh:
        structures = pickle.load(fh)

    with open(args.clean_records_pkl, "rb") as fh:
        records = pickle.load(fh)
    sequences = {r["entry"]: r["sequence"] for r in records if "entry" in r and "sequence" in r}
    ec_by_uniprot = {r["entry"]: r["ec"] for r in records if "entry" in r and "ec" in r}

    label_builder = CatalyticLabelBuilder.from_pickle(args.uniprot_active_pkl)

    extractor = ForgeASFeatureExtractor(
        model,
        calibrator=calibrator,
        config=ExtractionConfig(
            num_mc_passes=args.num_mc_passes,
            device=args.device,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
        ),
    )

    # Chunked build + extract to keep peak RSS bounded.
    #
    # Holding all ~42k ProteinGraph objects in memory simultaneously costs
    # roughly 1 MB per graph (edge_index + edge_rbf + edge_quat +
    # edge_sep_emb) which easily pushes past the 64 GB Slurm cgroup limit.
    # The ESM tensors are already lazy-loaded via `esm_path` — the graphs
    # are now the dominant resident cost. Chunking the outer loop bounds
    # peak RSS at (shared pickles + CHUNK_SIZE graphs) ≈ a few GB.
    import gc

    CHUNK_SIZE = 5000
    saved_total: list[str] = []
    skipped_total: list[str] = []
    num_built_total = 0

    for chunk_start in range(0, len(uniprot_ids), CHUNK_SIZE):
        chunk_ids = uniprot_ids[chunk_start : chunk_start + CHUNK_SIZE]
        logger.info(
            "Processing chunk %d-%d / %d",
            chunk_start, chunk_start + len(chunk_ids), len(uniprot_ids),
        )
        chunk_examples = _build_training_examples(
            config,
            chunk_ids,
            label_builder=label_builder,
            structures=structures,
            sequences=sequences,
            ec_by_uniprot=ec_by_uniprot,
        )
        logger.info("  built %d usable examples in this chunk", len(chunk_examples))
        num_built_total += len(chunk_examples)

        if chunk_examples:
            chunk_result = extractor.extract_to_cache(chunk_examples)
            saved_total.extend(chunk_result["saved"])
            skipped_total.extend(chunk_result["skipped"])

        # Release every graph/example from the finished chunk before the
        # next one is built. `gc.collect()` is defensive — PyTorch tensors
        # are released via refcount decrement, but a cycle-collector sweep
        # guarantees the edge-index / edge-feature buffers are reclaimed.
        del chunk_examples
        gc.collect()

    result = {"saved": saved_total, "skipped": skipped_total}
    logger.info(
        "All chunks done — total built %d, saved %d, skipped %d",
        num_built_total, len(saved_total), len(skipped_total),
    )

    if num_built_total == 0:
        logger.error("No usable examples — check inputs.")
        return 2

    # Write a manifest summarizing the run.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    num_requested = len(uniprot_ids)
    num_missing = num_requested - num_built_total
    manifest_data = {
        "checkpoint": str(args.checkpoint),
        "calibrator": str(args.calibrator) if args.calibrator else None,
        "calibrator_fitted": calibrator is not None and calibrator.is_fitted,
        "calibrator_metadata": calibrator.metadata if calibrator is not None and calibrator.is_fitted else None,
        "num_mc_passes": args.num_mc_passes,
        "device": args.device,
        "num_requested": num_requested,
        "num_built": num_built_total,
        "num_missing_inputs": num_missing,
        "num_saved": len(result["saved"]),
        "num_skipped": len(result["skipped"]),
        "coverage_pct": round(100.0 * num_built_total / max(num_requested, 1), 1),
        "config": asdict(extractor.config),
    }
    manifest_path = args.output_dir / "extraction_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest_data, indent=2, default=str),
    )
    logger.info("Wrote extraction manifest: %s", manifest_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
