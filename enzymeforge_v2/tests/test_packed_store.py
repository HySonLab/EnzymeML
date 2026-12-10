"""Packed store must be invisible to the model: same tensors, same dataset items."""
from __future__ import annotations

import pickle

import pytest
import torch

from enzymeforge_v2 import packed_store as ps
from enzymeforge_v2.data_loader import (
    EnzymeForgeV2Dataset, V2Record, build_records_from_pickles,
)


@pytest.fixture(autouse=True)
def _clean_registry():
    ps.clear_registry()
    yield
    ps.clear_registry()


def _write(d, uid, t):
    d.mkdir(parents=True, exist_ok=True)
    torch.save(t, d / f"{uid}.pt")


def test_roundtrip_dtypes_shapes_nan(tmp_path):
    src = tmp_path / "src"
    g = torch.Generator().manual_seed(0)
    tensors = {
        "A": torch.randn(7, 5, generator=g),
        "B": torch.randn(3, 5, generator=g).to(torch.float16),
        "C": torch.randn(4, 5, generator=g).to(torch.bfloat16),
        "D": torch.tensor([[float("nan"), 1.0], [2.0, -0.0]]),
        "E": torch.zeros(0, 5),
    }
    for k, t in tensors.items():
        _write(src, k, t)
    meta = ps.pack(src, list(tensors) + ["MISSING"], tmp_path / "st")
    assert meta["n_entries"] == 5 and meta["missing"] == ["MISSING"]
    store = ps.PackedTensorStore(tmp_path / "st")
    for k, t in tensors.items():
        got = store.get(k)
        assert got.dtype == t.dtype and got.shape == t.shape
        assert torch.equal(torch.nan_to_num(got), torch.nan_to_num(t))
        assert torch.equal(torch.isnan(got.float()), torch.isnan(t.float()))
    # -0.0 sign bit preserved (bitwise, not just ==)
    assert torch.signbit(store.get("D"))[1, 1]
    assert ps.verify(tmp_path / "st")["mismatched"] == []


def test_verify_detects_changed_source(tmp_path):
    src = tmp_path / "src"
    _write(src, "A", torch.ones(3, 2))
    ps.pack(src, ["A"], tmp_path / "st")
    _write(src, "A", torch.ones(3, 2) * 2)
    assert ps.verify(tmp_path / "st")["mismatched"] == ["A"]


def test_truncated_bin_is_rejected(tmp_path):
    src = tmp_path / "src"
    _write(src, "A", torch.ones(30, 2))
    ps.pack(src, ["A"], tmp_path / "st")
    b = tmp_path / "st.bin"
    b.write_bytes(b.read_bytes()[:-4])
    with pytest.raises(ValueError, match="incomplete"):
        ps.PackedTensorStore(tmp_path / "st")


def test_max_cols_and_pickle(tmp_path):
    src = tmp_path / "src"
    t = torch.arange(30.0).reshape(10, 3)
    _write(src, "A", t)
    ps.pack(src, ["A"], tmp_path / "st", max_cols=2)
    store = pickle.loads(pickle.dumps(ps.PackedTensorStore(tmp_path / "st")))
    assert torch.equal(store.get("A"), t[:, :2])
    assert ps.verify(tmp_path / "st")["mismatched"] == []


def test_registry_fallbacks(tmp_path):
    src = tmp_path / "src"
    _write(src, "A", torch.ones(2, 2))
    ps.pack(src, ["A", "GONE"], tmp_path / "st")
    _write(src, "LATER", torch.full((2, 2), 3.0))   # not in the pack's id list
    ps.register_store(src, tmp_path / "st")
    (src / "A.pt").unlink()                       # store must serve A without the file
    assert ps.tensor_exists(src / "A.pt")
    assert torch.equal(ps.load_tensor(src / "A.pt"), torch.ones(2, 2))
    assert not ps.tensor_exists(src / "GONE.pt")  # recorded missing at pack time
    assert ps.tensor_exists(src / "LATER.pt")     # unknown uid -> filesystem
    assert torch.equal(ps.load_tensor(src / "LATER.pt"), torch.full((2, 2), 3.0))


def _records(emb_dir, n=6, L=9, d=8):
    g = torch.Generator().manual_seed(1)
    recs = []
    for i in range(n):
        uid = f"P{i:05d}"
        Li = L + i
        _write(emb_dir, uid, torch.randn(Li, d, generator=g).to(torch.float16))
        recs.append(V2Record(
            uniprot_id=uid, structure=torch.randn(Li, 5, 3, generator=g),
            cofactor=torch.rand(Li, 21, generator=g), ec_label=i % 3,
            embedding_path=emb_dir / f"{uid}.pt", seq_length=Li))
    return recs


def _items(ds):
    return [ds[i] for i in range(len(ds))]


def test_dataset_items_identical_with_store(tmp_path):
    emb, act = tmp_path / "emb", tmp_path / "act"
    recs = _records(emb)
    g = torch.Generator().manual_seed(2)
    for j, r in enumerate(recs):
        if j == 2:
            continue  # one protein without ForgeAS features -> zero-fill path
        # one cache longer and one shorter than the record -> trim / pad paths
        Lc = r.length + (3 if j == 0 else -2 if j == 1 else 0)
        _write(act, r.uniprot_id, torch.randn(Lc, 130, generator=g))
    ids = [r.uniprot_id for r in recs]
    ref = _items(EnzymeForgeV2Dataset(recs, act, active_site_dim=2))

    ps.pack(emb, ids, tmp_path / "pe")
    ps.pack(act, ids, tmp_path / "pa", max_cols=2)
    ps.register_store(emb, tmp_path / "pe")
    ps.register_store(act, tmp_path / "pa")
    for r in recs:  # prove the files are no longer read
        (emb / f"{r.uniprot_id}.pt").unlink()
        if (act / f"{r.uniprot_id}.pt").exists():
            (act / f"{r.uniprot_id}.pt").unlink()
    got = _items(EnzymeForgeV2Dataset(recs, act, active_site_dim=2))
    assert len(got) == len(ref)
    for a, b in zip(ref, got):
        assert a.keys() == b.keys()
        for k in a:
            if torch.is_tensor(a[k]):
                assert a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]), k
            else:
                assert a[k] == b[k], k


def test_store_too_narrow_for_row_fails_loudly(tmp_path):
    emb, act = tmp_path / "emb", tmp_path / "act"
    recs = _records(emb, n=1)
    _write(act, recs[0].uniprot_id, torch.randn(recs[0].length, 130))
    ps.pack(act, [recs[0].uniprot_id], tmp_path / "pa", max_cols=2)
    ps.register_store(act, tmp_path / "pa")
    with pytest.raises(ValueError, match="feature dim"):
        EnzymeForgeV2Dataset(recs, act, active_site_dim=130)[0]


def test_build_loader_persistent_workers_flag(tmp_path):
    from enzymeforge_v2.ablation.run_sweep import _build_cli, _build_loader
    recs = _records(tmp_path / "emb", n=2)
    kw = dict(active_site_dim=2, batch_size=2, shuffle=True, num_workers=2, seed=0)
    assert _build_loader(recs, tmp_path, **kw).persistent_workers is True
    assert _build_loader(recs, tmp_path, persistent_workers=False, **kw).persistent_workers is False
    assert _build_cli().parse_args(["--row", "x"]).persistent_workers is True
    assert _build_cli().parse_args(["--row", "x", "--no-persistent-workers"]).persistent_workers is False
    a = _build_cli().parse_args(["--row", "x", "--packed-store", "a=b", "--packed-store", "c=d"])
    assert a.packed_store == ["a=b", "c=d"]


def test_run_sweep_main_registers_store_and_records_it(tmp_path):
    import json as _json
    from enzymeforge_v2.ablation.run_sweep import main
    src = tmp_path / "src"
    _write(src, "A", torch.ones(2, 2))
    ps.pack(src, ["A"], tmp_path / "st")
    rc = main(["--row", "ar_scalar_forgeas", "--dry-run", "--output-dir", str(tmp_path / "o"),
               "--packed-store", f"{src}={tmp_path / 'st'}"])
    assert rc == 0
    assert ps.registered() == {str(src.resolve()): str(tmp_path / "st")}
    man = _json.loads((tmp_path / "o" / "sweep_manifest.json").read_text())
    assert man["packed_stores"] == [f"{src}={tmp_path / 'st'}"]
