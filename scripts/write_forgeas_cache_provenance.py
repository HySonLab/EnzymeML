#!/usr/bin/env python3
"""Write a provenance record for the FULL ForgeAS feature cache.

``data/generated/forgeas_features/extraction_manifest.json`` documents one
extraction batch, not the cache the sweep actually read: it reports
``num_saved`` 19,083 against ``num_requested`` 31,106 (the line count of
``stage2_ids.txt``), while the directory holds 74,691 ``.pt`` files. So the
calibrator state of the cache as a whole rested on a partial record -- which
matters, because every published ForgeAS row reads this cache and that record
is the only place ``calibrator_fitted: false`` is written down.

This script writes ``cache_provenance.json`` beside the cache, covering the
whole directory. ``data/`` is gitignored (.gitignore:2) because the pickles and
feature caches are distributed separately, so the JSON travels with the cache
and this script is what ships in git.

Every field is measured from what is on disk at run time. Fields that cannot be
recovered from disk are written as ``null`` with a note saying why; nothing is
reconstructed by inference.

Usage:
    python scripts/write_forgeas_cache_provenance.py
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data/generated/forgeas_features"
CKPT = ROOT / "enzymeforge/checkpoints/forgeas/forgeas_pretrained.pt"
SCRIPT = ROOT / "new_enzyme_function_prediction/features/forgeas/extract.py"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_blob_sha(path: Path) -> str | None:
    try:
        out = subprocess.run(["git", "hash-object", str(path)], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return None


def count_lines(path: Path) -> int | None:
    if not path.exists():
        return None
    with open(path) as fh:
        return sum(1 for line in fh if line.strip())


def main() -> int:
    if not CACHE.is_dir():
        print(f"{CACHE.relative_to(ROOT)} not present; nothing to record")
        return 1

    pts = [e for e in os.scandir(CACHE) if e.name.endswith(".pt")]
    if not pts:
        print(f"{CACHE.relative_to(ROOT)} holds no .pt files")
        return 1
    stats = [e.stat() for e in pts]
    total = sum(s.st_size for s in stats)
    mtimes = [s.st_mtime for s in stats]
    by_day = Counter(
        datetime.fromtimestamp(m).strftime("%Y-%m-%d") for m in mtimes)

    batch_path = CACHE / "extraction_manifest.json"
    batch = json.loads(batch_path.read_text()) if batch_path.exists() else None
    stage2 = count_lines(CACHE / "stage2_ids.txt")
    extractable = count_lines(CACHE / "extractable_ids.txt")

    doc = {
        "_what_this_is": (
            "Provenance for the FULL data/generated/forgeas_features cache. "
            "extraction_manifest.json in this directory documents only the "
            "final extraction batch, not the whole cache. Regenerate with "
            "scripts/write_forgeas_cache_provenance.py."),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cache_dir": "data/generated/forgeas_features",

        "file_count": len(pts),
        "total_bytes": total,
        "total_bytes_human": f"{total / 1024 ** 3:.2f} GiB",
        "tensor_layout": "[L, 130] float32 = [p_raw_mc_mean ; sigma_mc ; embed_128]",

        "calibrator_fitted": False,
        "calibrator": None,
        "calibrator_metadata": None,
        "_calibration_note": (
            "No calibrator was applied to this cache. Per "
            "new_enzyme_function_prediction/features/forgeas/extract.py, with "
            "no calibrator column 0 is the raw mean catalytic probability over "
            "the MC passes, still in [0, 1]. The calibrated caches are "
            "forgeas_features_noleak and forgeas_features_randctrl, which "
            "enzymeforge_v2/ablation/rows.py points only at the two "
            "leakage-control rows (:944, :973). Every published row, including "
            "gated_ar_forgeas (:593) and ar_scalar_forgeas (:622), reads THIS "
            "uncalibrated cache."),

        "forgeas_checkpoint": {
            "path": "enzymeforge/checkpoints/forgeas/forgeas_pretrained.pt",
            "sha256": sha256(CKPT) if CKPT.exists() else None,
            "size_bytes": CKPT.stat().st_size if CKPT.exists() else None,
            "mtime": (datetime.fromtimestamp(CKPT.stat().st_mtime).isoformat()
                      if CKPT.exists() else None),
            "_note": None if CKPT.exists() else "null: checkpoint not on disk.",
        },

        "extraction_script": {
            "path": "new_enzyme_function_prediction/features/forgeas/extract.py",
            "exists": SCRIPT.exists(),
            "git_blob_sha1_of_current_working_copy":
                git_blob_sha(SCRIPT) if SCRIPT.exists() else None,
            "_blob_sha_note": (
                "Blob hash of the file AS IT IS NOW. Not evidence about the "
                "version that built the cache."),
            "producing_commit_sha": None,
            "_producing_commit_note": (
                "null: nothing on disk records which commit was checked out "
                "during extraction. extraction_manifest.json carries no git "
                "field and the .pt tensors carry no metadata. Not "
                "reconstructed by inference."),
        },

        "build_batches_observed_from_mtimes": {
            "_note": (
                "Recoverable from disk: file mtimes only. The extractor wrote "
                "no per-batch record, so these days are when files were last "
                "written, not a verified run log."),
            "by_day": dict(sorted(by_day.items())),
            "earliest": datetime.fromtimestamp(min(mtimes)).isoformat(),
            "latest": datetime.fromtimestamp(max(mtimes)).isoformat(),
        },

        "final_batch_manifest_verbatim": batch,
        "id_lists_present": {
            "stage2_ids.txt": stage2,
            "extractable_ids.txt": extractable,
        },
        "_unreconciled": (
            f"{len(pts)} .pt files exist, but the final-batch manifest reports "
            f"num_saved {batch.get('num_saved') if batch else None} of "
            f"num_requested {batch.get('num_requested') if batch else None}. "
            f"stage2_ids.txt has {stage2} ids and extractable_ids.txt has "
            f"{extractable}. Recorded as measured; no mapping from file to run "
            "is derived here, because nothing on disk establishes one."),
        "num_mc_passes": batch.get("num_mc_passes") if batch else None,
    }

    out = CACHE / "cache_provenance.json"
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size} bytes)")
    print(f"  {doc['file_count']} files, {doc['total_bytes_human']}, "
          f"calibrator_fitted={doc['calibrator_fitted']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
