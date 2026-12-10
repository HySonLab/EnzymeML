"""End-to-end CPU smoke test of the cofactor-study rows through run_sweep.main.

Trains rows 22/40/41/42 for 2 epochs on a tiny synthetic project (real code
path: record building, input control, packed stores, training loop, per-epoch
timing, test evaluation, per-protein predictions, metrics.json) and then runs
the study reducer on the outputs. Anything that would only fail at the end of
a multi-hour cluster run fails here in seconds.
"""
from __future__ import annotations

import dataclasses
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from enzymeforge_v2 import packed_store as ps
from enzymeforge_v2.ablation import rows as rows_mod
from enzymeforge_v2.ablation import run_sweep
from enzymeforge_v2.ablation.run_sweep import ARTIFACT_PATHS

ROWS = ["ar_scalar_forgeas", "ar_scalar_forgeas_cofzero", "ar_scalar_forgeas_cofshuffle",
        "ar_scalar_forgeas_cofnoleak", "ar_scalar_forgeas_nocofactor"]
D_EMB = 32


def _project(root: Path, n_train=40, n_test=16):
    g = torch.Generator().manual_seed(0)
    ecs = [f"{a}.{b}.{c}.{d}" for a in (1, 2) for b in (1, 2) for c in (1, 2) for d in (1, 2)]
    proc = root / "data/enzymeforge/processed"
    proc.mkdir(parents=True)
    emb = root / ARTIFACT_PATHS["esm_cache"]
    act = root / ARTIFACT_PATHS["forgeas_features"]
    emb.mkdir(parents=True)
    act.mkdir(parents=True)
    ck = root / ARTIFACT_PATHS["forgeas_main_checkpoint"]
    ck.parent.mkdir(parents=True, exist_ok=True)
    ck.write_bytes(b"x")
    recs, structs, cofs, cofs_noleak = [], {}, {}, {}
    ids = [f"P{i:05d}" for i in range(n_train + n_test)]
    for i, u in enumerate(ids):
        L = 12 + i % 7
        ec = ecs[i % 8] if i < n_train else ecs[8 + i % 8]   # test ECs unseen at L4
        recs.append({"entry": u, "ec": ec, "sequence": "A" * L})
        structs[u] = (torch.randn(L, 5, 3, generator=g), "A" * L)
        c = torch.zeros(L, 21)
        if i % 4:
            c[:, 0] = torch.rand(L, generator=g)
            c[torch.arange(L), 1 + (i % 20)] = 1.0
        cofs[u] = c
        cofs_noleak[u] = c * (i % 2)                           # some proteins lose sources
        torch.save(torch.randn(L, D_EMB, generator=g), emb / f"{u}.pt")
        if i % 5:
            torch.save(torch.randn(L + 1, 130, generator=g), act / f"{u}.pt")
    (proc / "clean_records.pkl").write_bytes(pickle.dumps(recs))
    (proc / "all_structures.pkl").write_bytes(pickle.dumps(structs))
    (proc / "all_cofactors.pkl").write_bytes(pickle.dumps(cofs))
    (proc / "all_cofactors_noleak_mechsplit.pkl").write_bytes(pickle.dumps(cofs_noleak))
    (proc / "ec_mapping.pkl").write_bytes(pickle.dumps(
        {"ec_to_idx": {e: k for k, e in enumerate(ecs)}, "num_classes": len(ecs)}))
    (root / "train.txt").write_text("\n".join(ids[:n_train]))
    (root / "test.txt").write_text("\n".join(ids[n_train:]))
    return ids, emb, act


@pytest.fixture
def short_rows(monkeypatch):
    """Same rows, 2 epochs, so the loop, early stop bookkeeping and eval all run."""
    orig = rows_mod.get_row_by_name

    def short(name):
        r = orig(name)
        ov = {**r.v2_config_overrides, "epochs": 2, "patience": 8}
        if "input_dim" in _fields():
            ov["input_dim"] = D_EMB
        return dataclasses.replace(r, v2_config_overrides=ov)
    monkeypatch.setattr(run_sweep, "get_row_by_name", short)
    yield
    ps.clear_registry()


def _fields():
    from enzymeforge_v2.train import V2TrainingConfig
    return {f.name for f in dataclasses.fields(V2TrainingConfig)}


def _run(root, row, seed, extra=()):
    out = root / "reports/cofactor_study/runs" / f"{row}_seed{seed}"
    rc = run_sweep.main([
        "--row", row, "--run-disabled", "--seed", str(seed), "--device", "cpu",
        "--batch-size", "8", "--gradient-accumulation-steps", "1", "--num-workers", "0",
        "--no-persistent-workers", "--project-root", str(root), "--output-dir", str(out),
        "--train-uniprot-ids-file", str(root / "train.txt"),
        "--mechsplit-test-ids-file", str(root / "test.txt"),
        "--clean-records-pkl", str(root / "data/enzymeforge/processed/clean_records.pkl"),
        "--structures-pkl", str(root / "data/enzymeforge/processed/all_structures.pkl"),
        "--cofactors-pkl", str(root / "data/enzymeforge/processed/all_cofactors.pkl"),
        "--embeddings-pt-dir", str(root / ARTIFACT_PATHS["esm_cache"]),
        "--log-level", "WARNING", *extra])
    return rc, out / row


def test_study_rows_end_to_end(tmp_path, short_rows, monkeypatch):
    if "input_dim" not in _fields():
        pytest.skip("V2TrainingConfig has no input_dim")
    root = tmp_path
    ids, emb, act = _project(root)
    monkeypatch.chdir(root)
    # pack both feature directories; the run must read through the stores
    ps.pack(emb, ids, root / "packed/emb")
    ps.pack(act, ids, root / "packed/act", max_cols=2)
    stores = ["--packed-store", f"{emb}={root / 'packed/emb'}",
              "--packed-store", f"{act}={root / 'packed/act'}"]
    for f in list(emb.glob("*.pt")) + list(act.glob("*.pt")):
        f.unlink()   # from here on the features exist only inside the stores
    for seed in (42, 43):
        for row in ROWS:
            rc, d = _run(root, row, seed, stores)
            assert rc == 0, (row, seed, (d.parent / "sweep_manifest.json").read_text())
            m = json.loads((d / "metrics.json").read_text())
            assert m["eval"]["mechsplit"]["num_samples"] == 16
            assert 0 <= m["eval"]["mechsplit"]["acc_L1"] <= 1
            mode = {"ar_scalar_forgeas_cofzero": "zero",
                    "ar_scalar_forgeas_cofshuffle": "shuffle"}.get(row, "normal")
            assert m["cofactor_input_mode"] == mode
            assert m["cofactors_pkl"].endswith(
                "all_cofactors_noleak_mechsplit.pkl" if row.endswith("noleak")
                else "all_cofactors.pkl")
            h = json.loads((d / "epoch_history.json").read_text())
            assert len(h) == 2 and all(e["train_s"] >= 0 and "epoch_wall_s" in e for e in h)
            p = np.load(d / "mechsplit_pred.npz")
            assert len(p["uniprot_ids"]) == 16 and p["preds"].shape == (16,)
            acc_from_preds = None  # L4 exact accuracy must match metrics.json
            acc_from_preds = float((p["preds"] == p["targets"]).mean())
            assert abs(acc_from_preds - m["eval"]["mechsplit"]["accuracy"]) < 1e-6
            if mode == "zero":
                assert not p["cofactor_present"].any()
            elif row == "ar_scalar_forgeas":
                assert p["cofactor_present"].sum() == 12          # 3 of every 4 test proteins
            assert (d / "checkpoint.pt").exists()
    # rerun is a no-op (idempotent skip on metrics.json)
    rc, d = _run(root, "ar_scalar_forgeas", 42, stores)
    assert rc == 0
    # reducer runs on the real outputs
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    import cofactor_study as cs
    out = root / "reports/cofactor_study"
    assert cs.main(["reduce", "--root", str(out / "runs"), "--out", str(out),
                    "--ec-mapping", str(root / "data/enzymeforge/processed/ec_mapping.pkl"),
                    "--n-boot", "50"]) == 0
    txt = (out / "contrasts.csv").read_text()
    assert "primary,on-zero,acc_L1,2," in txt
    assert (out / "stratified.csv").exists() and (out / "protein_level_intervals.csv").exists()


def test_noleak_row_fails_loudly_without_pickle(tmp_path, short_rows, monkeypatch):
    if "input_dim" not in _fields():
        pytest.skip("V2TrainingConfig has no input_dim")
    _project(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/enzymeforge/processed/all_cofactors_noleak_mechsplit.pkl").unlink()
    rc, d = _run(tmp_path, "ar_scalar_forgeas_cofnoleak", 42)
    assert rc == 1 and not (d / "metrics.json").exists()
    man = json.loads((d.parent / "sweep_manifest.json").read_text())
    assert "not found" in man["rows"][0]["error"]
