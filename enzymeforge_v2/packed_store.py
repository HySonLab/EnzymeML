"""Packed per-protein tensor store: one binary file plus a JSON index.

Why
---
The v2 data loader opens one ``{uniprot_id}.pt`` file per protein per epoch
for the ESM embedding and, on ForgeAS rows, a second one for the active-site
feature (plus an ``exists()`` check). On GPFS each open is a metadata round
trip, and ForgeAS rows measured about 43 min/epoch against about 11 min/epoch
for rows that read one file per protein. A packed store replaces those opens
with offset reads from a single file.

Contract
--------
* :func:`pack` writes every tensor's raw bytes, C-contiguous, back to back,
  and an index ``{uid: [offset, dtype, shape]}``. Optionally only the first
  ``max_cols`` columns of 2-D tensors are kept (ForgeAS-scalar rows read 2 of
  130 columns, and the loader truncates to ``active_site_dim`` anyway).
* :meth:`PackedTensorStore.get` returns a tensor that is ``torch.equal`` to
  ``torch.load(path)`` (or to ``torch.load(path)[:, :max_cols]``) with the same
  dtype and shape. :func:`verify` checks that claim against the source files.
* Nothing is converted: dtypes are stored as they were on disk.

Loader integration is by registration: :func:`register_store` maps a source
directory to a store, and :func:`load_tensor` / :func:`tensor_exists` consult
the registry before touching the filesystem. With no store registered they
behave exactly like ``torch.load`` / ``Path.exists``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch

INDEX_VERSION = 1


def _index_path(prefix: Path) -> Path:
    return Path(str(prefix) + ".index.json")


def _bin_path(prefix: Path) -> Path:
    return Path(str(prefix) + ".bin")


def _dtype_name(dt: torch.dtype) -> str:
    return str(dt).replace("torch.", "")


def _torch_dtype(name: str) -> torch.dtype:
    dt = getattr(torch, name, None)
    if not isinstance(dt, torch.dtype):
        raise ValueError(f"unknown dtype in index: {name!r}")
    return dt


def _prepare(t: torch.Tensor, max_cols: Optional[int]) -> torch.Tensor:
    if max_cols is not None and t.dim() == 2 and t.shape[1] > max_cols:
        t = t[:, :max_cols]
    return t.detach().cpu().contiguous()


class PackedTensorStore:
    """Read-only view of a packed store. Safe to pickle into DataLoader workers:
    the memory map is opened lazily in each process."""

    def __init__(self, prefix: str | Path) -> None:
        self.prefix = Path(prefix)
        meta = json.loads(_index_path(self.prefix).read_text())
        if meta.get("version") != INDEX_VERSION:
            raise ValueError(f"{_index_path(self.prefix)}: unsupported index version "
                             f"{meta.get('version')!r}")
        self.meta = {k: v for k, v in meta.items() if k != "entries"}
        self.entries: dict[str, list] = meta["entries"]
        self.max_cols: Optional[int] = meta.get("max_cols")
        # uids that were looked up at pack time and had no file: the store can
        # answer "absent" for these. Any other uid is unknown to the store and
        # the registry falls back to the filesystem for it.
        self.known_missing: frozenset[str] = frozenset(meta.get("missing", []))
        self._mm: Optional[np.memmap] = None
        size = _bin_path(self.prefix).stat().st_size
        if size != meta["total_bytes"]:
            raise ValueError(f"{_bin_path(self.prefix)} is {size} bytes, index says "
                             f"{meta['total_bytes']} (incomplete copy?)")

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_mm"] = None
        return state

    def __contains__(self, uid: str) -> bool:
        return uid in self.entries

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, uid: str) -> torch.Tensor:
        offset, dtype_name, shape = self.entries[uid]
        if self._mm is None:
            self._mm = np.memmap(_bin_path(self.prefix), dtype=np.uint8, mode="r")
        dt = _torch_dtype(dtype_name)
        n = int(np.prod(shape, dtype=np.int64)) * torch.empty((), dtype=dt).element_size()
        buf = bytearray(self._mm[offset:offset + n])  # one copy, owned by the tensor
        if n == 0:
            return torch.empty(shape, dtype=dt)
        return torch.frombuffer(buf, dtype=dt).reshape(shape)


def pack(src_dir: str | Path, uids: Iterable[str], prefix: str | Path, *,
         max_cols: Optional[int] = None, progress_every: int = 0) -> dict:
    """Pack ``src_dir/{uid}.pt`` for every uid that has a file. Missing files are
    recorded in the index under ``missing`` (the loader zero-fills or skips them
    exactly as before, because :func:`tensor_exists` reports them absent)."""
    src_dir, prefix = Path(src_dir), Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    entries: dict[str, list] = {}
    missing: list[str] = []
    offset = 0
    tmp_bin = Path(str(_bin_path(prefix)) + ".partial")
    with open(tmp_bin, "wb") as fh:
        for i, uid in enumerate(dict.fromkeys(uids)):
            p = src_dir / f"{uid}.pt"
            if not p.exists():
                missing.append(uid)
                continue
            t = torch.load(p, map_location="cpu", weights_only=True)
            if not torch.is_tensor(t):
                raise TypeError(f"{p} holds {type(t).__name__}, not a tensor")
            t = _prepare(t, max_cols)
            raw = t.view(torch.uint8).numpy().tobytes() if t.numel() else b""
            fh.write(raw)
            entries[uid] = [offset, _dtype_name(t.dtype), list(t.shape)]
            offset += len(raw)
            if progress_every and (i + 1) % progress_every == 0:
                print(f"packed {i + 1} ({offset / 2**30:.2f} GiB)", flush=True)
    os.replace(tmp_bin, _bin_path(prefix))
    meta = {
        "version": INDEX_VERSION,
        "source_dir": str(src_dir.resolve()),
        "max_cols": max_cols,
        "total_bytes": offset,
        "n_entries": len(entries),
        "missing": missing,
        "entries": entries,
    }
    tmp_idx = Path(str(_index_path(prefix)) + ".partial")
    tmp_idx.write_text(json.dumps(meta))
    os.replace(tmp_idx, _index_path(prefix))
    return {k: v for k, v in meta.items() if k != "entries"}


def verify(prefix: str | Path, src_dir: Optional[str | Path] = None,
           uids: Optional[Iterable[str]] = None) -> dict:
    """Compare stored tensors with the source files bitwise (dtype, shape, values,
    with NaNs compared by position). Returns counts; ``mismatched`` lists uids."""
    store = PackedTensorStore(prefix)
    src = Path(src_dir) if src_dir is not None else Path(store.meta["source_dir"])
    todo = list(uids) if uids is not None else list(store.entries)
    bad: list[str] = []
    absent_in_store: list[str] = []
    for uid in todo:
        p = src / f"{uid}.pt"
        if uid not in store:
            if p.exists():
                absent_in_store.append(uid)
            continue
        ref = _prepare(torch.load(p, map_location="cpu", weights_only=True), store.max_cols)
        got = store.get(uid)
        same = (ref.dtype == got.dtype and tuple(ref.shape) == tuple(got.shape)
                and torch.equal(torch.nan_to_num(ref, nan=0.0), torch.nan_to_num(got, nan=0.0))
                and torch.equal(torch.isnan(ref) if ref.is_floating_point() else torch.zeros(()),
                                torch.isnan(got) if got.is_floating_point() else torch.zeros(())))
        if not same:
            bad.append(uid)
    return {"checked": len(todo), "mismatched": bad, "absent_in_store": absent_in_store}


# ---------------------------------------------------------------------------
# Registry used by the data loader
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, PackedTensorStore] = {}


def _key(d: str | Path) -> str:
    return os.path.realpath(str(d))


def register_store(src_dir: str | Path, prefix: str | Path) -> PackedTensorStore:
    store = PackedTensorStore(prefix)
    _REGISTRY[_key(src_dir)] = store
    return store


def clear_registry() -> None:
    _REGISTRY.clear()


def registered() -> dict[str, str]:
    return {d: str(s.prefix) for d, s in _REGISTRY.items()}


def _lookup(path: Path) -> Optional[PackedTensorStore]:
    if not _REGISTRY or path.suffix != ".pt":
        return None
    return _REGISTRY.get(_key(path.parent))


def load_tensor(path: str | Path) -> torch.Tensor:
    """``torch.load(path)`` unless a registered store holds ``path.stem``."""
    path = Path(path)
    store = _lookup(path)
    if store is not None and path.stem in store:
        return store.get(path.stem)
    return torch.load(path, map_location="cpu", weights_only=True)


def tensor_exists(path: str | Path) -> bool:
    """``path.exists()`` unless a registered store knows the uid (present, or
    recorded missing at pack time). Unknown uids fall back to the filesystem,
    so a store packed for one id list can never silently zero-fill another."""
    path = Path(path)
    store = _lookup(path)
    if store is not None:
        if path.stem in store:
            return True
        if path.stem in store.known_missing:
            return False
    return path.exists()
