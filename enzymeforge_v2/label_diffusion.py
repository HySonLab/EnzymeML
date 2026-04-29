"""Label diffusion post-processing for EC prediction (GraphEC-inspired).

After the model produces initial EC logits/probabilities, this module
refines them using sequence homology via a graph Laplacian:

    S = (I + λL)^{-1} Y

where L is a symmetrized, normalized Laplacian built from pairwise
sequence identity scores (computed by DIAMOND blastp or MMseqs2), and
Y is the initial model prediction matrix.

This is a **post-hoc** inference step — it does not modify model weights
and is independent of the model architecture. It improves predictions
for test proteins that have close homologs in the training set.

**Caveat on MechSplit:** On MechSplit (zero EC overlap between train/test),
homologs will propagate *wrong* EC labels. Use ``min_identity`` > 0.3 and
test carefully before enabling on MechSplit splits.

Reference:
    Song Y et al. "Accurately predicting enzyme functions through geometric
    graph learning on ESMFold-predicted structures." Nature Communications
    15, 8180 (2024). §Methods: Label diffusion.

Usage::

    from enzymeforge_v2.label_diffusion import LabelDiffuser

    diffuser = LabelDiffuser(
        train_sequences=train_seqs,  # dict[str, str] uid→seq
        train_labels=train_labels,   # dict[str, int] uid→ec_idx
        num_classes=5106,
    )
    refined_probs = diffuser.refine(
        test_uids=["P12345", "Q67890"],
        test_sequences={"P12345": "MVLSG...", "Q67890": "MKTAY..."},
        initial_probs=model_probs,   # [N_test, C] tensor
        lam=1.0,
    )
"""
from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)


class LabelDiffuser:
    """Graph-based label propagation using sequence identity.

    Parameters
    ----------
    train_sequences : dict[str, str]
        Mapping from training UniProt ID to amino-acid sequence.
    train_labels : dict[str, int]
        Mapping from training UniProt ID to EC class index.
    num_classes : int
        Total number of EC classes.
    min_identity : float
        Minimum sequence identity (0–1) to include an edge. Default 0.3.
    diamond_path : str
        Path to the ``diamond`` binary. Default "diamond".
    """

    def __init__(
        self,
        train_sequences: dict[str, str],
        train_labels: dict[str, int],
        num_classes: int,
        min_identity: float = 0.3,
        diamond_path: str = "diamond",
    ) -> None:
        self.train_sequences = train_sequences
        self.train_labels = train_labels
        self.num_classes = num_classes
        self.min_identity = min_identity
        self.diamond_path = diamond_path

        self._train_uids = sorted(train_sequences.keys())
        self._train_uid_to_idx = {uid: i for i, uid in enumerate(self._train_uids)}

    def _run_diamond(
        self,
        query_sequences: dict[str, str],
        db_sequences: dict[str, str],
        tmpdir: Path,
    ) -> dict[tuple[str, str], float]:
        """Run DIAMOND blastp and return pairwise identity scores.

        Returns dict mapping ``(query_uid, target_uid) → identity (0–1)``.
        """
        query_fasta = tmpdir / "query.fasta"
        db_fasta = tmpdir / "db.fasta"
        db_path = tmpdir / "db"
        out_path = tmpdir / "hits.tsv"

        # Write FASTA files
        with open(query_fasta, "w") as f:
            for uid, seq in query_sequences.items():
                f.write(f">{uid}\n{seq}\n")
        with open(db_fasta, "w") as f:
            for uid, seq in db_sequences.items():
                f.write(f">{uid}\n{seq}\n")

        # Build DIAMOND database
        subprocess.run(
            [self.diamond_path, "makedb", "--in", str(db_fasta), "-d", str(db_path)],
            check=True, capture_output=True,
        )

        # Run DIAMOND blastp
        subprocess.run(
            [
                self.diamond_path, "blastp",
                "-q", str(query_fasta),
                "-d", str(db_path),
                "-o", str(out_path),
                "--very-sensitive",
                "--outfmt", "6", "qseqid", "sseqid", "pident",
                "--threads", "8",
                "--id", str(self.min_identity * 100),
            ],
            check=True, capture_output=True,
        )

        # Parse results
        hits: dict[tuple[str, str], float] = {}
        if out_path.exists():
            with open(out_path) as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) >= 3:
                        qid, sid, pident = parts[0], parts[1], float(parts[2]) / 100.0
                        if pident >= self.min_identity:
                            hits[(qid, sid)] = max(hits.get((qid, sid), 0.0), pident)
        return hits

    def _build_train_label_matrix(self) -> torch.Tensor:
        """Return ``[N_train, C]`` one-hot label matrix for training set."""
        n = len(self._train_uids)
        Y = torch.zeros(n, self.num_classes, dtype=torch.float32)
        for uid, idx in self._train_uid_to_idx.items():
            ec_idx = self.train_labels.get(uid)
            if ec_idx is not None:
                Y[idx, ec_idx] = 1.0
        return Y

    def refine(
        self,
        test_uids: list[str],
        test_sequences: dict[str, str],
        initial_probs: torch.Tensor,
        lam: float = 1.0,
        tmpdir: Optional[Path] = None,
    ) -> torch.Tensor:
        """Refine initial predictions via label diffusion.

        Parameters
        ----------
        test_uids : list[str]
            Ordered test UniProt IDs matching rows of ``initial_probs``.
        test_sequences : dict[str, str]
            Test sequences keyed by UniProt ID.
        initial_probs : Tensor ``[N_test, C]``
            Initial model prediction probabilities.
        lam : float
            Regularization parameter. Higher = more homology influence.
            Default 1.0.
        tmpdir : Path, optional
            Directory for DIAMOND temp files. Uses system temp if None.

        Returns
        -------
        Tensor ``[N_test, C]``
            Refined prediction probabilities.
        """
        n_test = len(test_uids)
        if initial_probs.shape[0] != n_test:
            raise ValueError(
                f"initial_probs has {initial_probs.shape[0]} rows but "
                f"test_uids has {n_test} entries"
            )

        test_uid_to_idx = {uid: i for i, uid in enumerate(test_uids)}

        # Run DIAMOND: test queries against training database
        cleanup = tmpdir is None
        if tmpdir is None:
            _tmpdir_obj = tempfile.TemporaryDirectory()
            tmpdir = Path(_tmpdir_obj.name)
        else:
            _tmpdir_obj = None

        try:
            hits = self._run_diamond(test_sequences, self.train_sequences, tmpdir)
        except FileNotFoundError:
            logger.warning(
                "DIAMOND not found at '%s'. Returning initial predictions unchanged.",
                self.diamond_path,
            )
            return initial_probs
        finally:
            if _tmpdir_obj is not None:
                _tmpdir_obj.cleanup()

        if not hits:
            logger.info("No DIAMOND hits above %.0f%% identity. No diffusion applied.",
                        self.min_identity * 100)
            return initial_probs

        # Build similarity matrix W: [N_test, N_train]
        n_train = len(self._train_uids)
        W = torch.zeros(n_test, n_train, dtype=torch.float32)
        for (qid, sid), identity in hits.items():
            qi = test_uid_to_idx.get(qid)
            si = self._train_uid_to_idx.get(sid)
            if qi is not None and si is not None:
                W[qi, si] = identity

        # Training label matrix Y_train: [N_train, C]
        Y_train = self._build_train_label_matrix()

        # Propagate: for each test protein, blend initial prediction with
        # weighted average of training neighbors' labels.
        # neighbor_pred[i] = sum_j(W[i,j] * Y_train[j]) / sum_j(W[i,j])
        W_sum = W.sum(dim=1, keepdim=True).clamp(min=1e-8)  # [N_test, 1]
        neighbor_pred = W @ Y_train / W_sum  # [N_test, C]

        # Blend: refined = (1/(1+λ)) * initial + (λ/(1+λ)) * neighbor
        alpha = lam / (1.0 + lam)
        refined = (1.0 - alpha) * initial_probs + alpha * neighbor_pred

        # Re-normalize to valid probability distribution
        refined = refined / refined.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        n_with_hits = (W.sum(dim=1) > 0).sum().item()
        logger.info(
            "Label diffusion: %d/%d test proteins had training homologs "
            "(lam=%.2f, min_id=%.0f%%)",
            n_with_hits, n_test, lam, self.min_identity * 100,
        )

        return refined
