"""Tests for scripts/cofactor_descriptor_rebuild.py on synthetic AlphaFill files."""
from __future__ import annotations

import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cofactor_descriptor_rebuild as r  # noqa: E402

HEADER = """data_AF-{uid}-F1
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
"""


def _cif(path: Path, uid: str, L: int, ligands: list[tuple[str, str, list]], quoted=False):
    """Residue i has CA at (i*3.8, 0, 0); ligands: (comp, asym, [xyz,...])."""
    lines = [HEADER.format(uid=uid)]
    n = 1
    for i in range(L):
        for atom in ("N", "CA"):
            x = i * 3.8 + (0.0 if atom == "CA" else -1.0)
            lines.append(f"ATOM {n} {atom[0]} {atom} . ALA A 1 {i + 1} ? {x:.3f} 0.000 0.000")
            n += 1
    for comp, asym, xyzs in ligands:
        for j, (x, y, z) in enumerate(xyzs):
            el = comp[:2] if len(comp) <= 2 else "C"
            name = f"'X{j} Y'" if quoted else f"X{j}"   # AlphaFill names have no spaces
            lines.append(f"HETATM {n} {el} {name} . {comp} {asym} 2 . ? {x:.3f} {y:.3f} {z:.3f}")
            n += 1
        lines.append(f"HETATM {n} H H1 . {comp} {asym} 2 . ? 0.0 0.0 0.0")  # hydrogen
        n += 1
    lines.append("#")
    path.write_text("\n".join(lines) + "\n")


def _json(path: Path, hits: list[tuple[str, list[str]]]):
    path.write_text(json.dumps({"hits": [
        {"pdb_id": pid, "transplants": [{"asym_id": a, "compound_id": "X"} for a in asyms]}
        for pid, asyms in hits]}))


def test_parse_quoted_tokens_and_ca_order(tmp_path):
    _cif(tmp_path / "a.cif", "A", 4, [("ZN", "B", [(0.0, 5.0, 0.0)])], quoted=True)
    at = r.parse_atom_site(tmp_path / "a.cif")
    assert at["label_atom_id"].count("X0 Y") == 1          # quoted token kept whole
    ca = r.model_ca(at)
    assert ca.shape == (4, 3) and np.allclose(ca[:, 0], [0, 3.8, 7.6, 11.4])
    ligs = r.ligand_atoms(at, {"B"})
    assert len(ligs) == 1 and ligs[0][0] == "ZN" and ligs[0][1].shape == (1, 3)  # H dropped


def test_parse_gzip(tmp_path):
    _cif(tmp_path / "a.cif", "A", 2, [])
    with gzip.open(tmp_path / "a.cif.gz", "wt") as fh:
        fh.write((tmp_path / "a.cif").read_text())
    assert r.model_ca(r.parse_atom_site(tmp_path / "a.cif.gz")).shape == (2, 3)


def test_descriptor_definition():
    ca = np.array([[0.0, 0, 0], [10.0, 0, 0], [50.0, 0, 0]])
    ligs = [("ZN", np.array([[0.0, 4.0, 0.0]])), ("XYZ", np.array([[10.0, 1.0, 0.0]]))]
    d = r.descriptor(ca, ligs, "all")
    assert d.shape == (3, 21) and d.dtype == np.float32
    assert np.isclose(d[0, 0], 4 / 20) and d[0, 1 + r.TYPE_INDEX["ZN"]] == 1
    assert np.isclose(d[1, 0], 1 / 20) and d[1, 1:].sum() == 0     # nearest is uncurated
    assert d[2, 0] == 1.0                                           # clipped
    c = r.descriptor(ca, ligs, "curated")
    assert c[1, 1 + r.TYPE_INDEX["ZN"]] == 1                        # XYZ ignored
    t = r.descriptor(ca, ligs, "all", type_cut=True)
    assert t[2, 1:].sum() == 0 and d[2, 1:].sum() == 0              # 40 A > cutoff
    assert r.descriptor(ca, [], "all").sum() == 0                   # no ligand -> all zero


def test_exclusion_drops_hits_and_their_ligands(tmp_path):
    _cif(tmp_path / "P1.cif", "P1", 5, [("ZN", "B", [(0.0, 3.0, 0.0)]),
                                         ("HEM", "C", [(15.2, 2.0, 0.0)])])
    _json(tmp_path / "P1.json", [("1ABC", ["B"]), ("2XYZ", ["C"]), ("3NON", [])])
    struct = torch.zeros(5, 5, 3)
    full, nh, nd = r.build_one("P1", tmp_path / "P1.json", tmp_path / "P1.cif", "cif_all", struct)
    assert nh == 2 and nd == 0
    assert full[0, 1 + r.TYPE_INDEX["ZN"]] == 1 and full[4, 1 + r.TYPE_INDEX["HEM"]] == 1
    cut, nh, nd = r.build_one("P1", tmp_path / "P1.json", tmp_path / "P1.cif", "cif_all", struct,
                              exclude_pdb={"1abc"})
    assert nd == 1 and cut[:, 1 + r.TYPE_INDEX["ZN"]].sum() == 0
    assert (cut[:, 1 + r.TYPE_INDEX["HEM"]] == 1).all()
    none, _, nd = r.build_one("P1", tmp_path / "P1.json", tmp_path / "P1.cif", "cif_all", struct,
                              exclude_pdb={"1abc", "2xyz"})
    assert nd == 2 and none.sum() == 0


def test_null_hits_give_zero_descriptor(tmp_path):
    _cif(tmp_path / "P1.cif", "P1", 3, [])
    (tmp_path / "P1.json").write_text(json.dumps({"hits": None}))
    d, nh, nd = r.build_one("P1", tmp_path / "P1.json", tmp_path / "P1.cif", "cif_all", None)
    assert d.shape == (3, 21) and d.sum() == 0 and nh == 0


def _workspace(tmp_path, ref_variant="cif_curated"):
    jd, cd = tmp_path / "json", tmp_path / "cif"
    jd.mkdir()
    cd.mkdir()
    ref, structs, ids = {}, {}, []
    rng = np.random.default_rng(0)
    for k in range(30):
        uid = f"Q{k:04d}"
        L = 6 + k % 4
        ligs = [("ZN", "B", [(rng.uniform(0, 20), 4.0, 0.0)]),
                ("XYZ", "C", [(rng.uniform(0, 20), 1.0, 0.0)])] if k % 5 else []
        _cif(cd / f"{uid}.cif", uid, L, ligs)
        _json(jd / f"{uid}.json", [("1AAA", ["B"]), ("2BBB", ["C"])] if ligs else [])
        st = torch.zeros(L, 5, 3)
        st[:, 1, 0] = torch.arange(L) * 3.8
        structs[uid] = st
        got, _, _ = r.build_one(uid, jd / f"{uid}.json", cd / f"{uid}.cif", ref_variant, st)
        ref[uid] = torch.from_numpy(got)
        ids.append(uid)
    (tmp_path / "ids.txt").write_text("\n".join(ids))
    (tmp_path / "cof.pkl").write_bytes(pickle.dumps(ref))
    (tmp_path / "st.pkl").write_bytes(pickle.dumps(structs))
    return ["--ids", str(tmp_path / "ids.txt"), "--json-dir", str(jd), "--cif-dir", str(cd),
            "--cofactors-pkl", str(tmp_path / "cof.pkl"), "--structures-pkl", str(tmp_path / "st.pkl")]


def test_verify_identifies_generating_variant(tmp_path):
    args = _workspace(tmp_path, "cif_curated")
    rep = tmp_path / "rep.json"
    rc = r.main(["verify", *args, "--n", "30", "--report", str(rep)])
    out = json.loads(rep.read_text())
    assert rc == 0 and out["_passes"]
    assert out["cif_curated"]["exact_frac"] == 1.0
    assert out["cif_all"]["exact_frac"] < 1.0
    assert out["extractor"]["n"] == out["cif_all"]["n"]


def test_build_refuses_without_passing_verify(tmp_path):
    args = _workspace(tmp_path, "cif_curated")
    rep = tmp_path / "rep.json"
    rep.write_text(json.dumps({"_passes": True, "_best": "cif_curated",
                               "cif_curated": {"passes": False}}))
    sifts = tmp_path / "sifts.tsv"
    sifts.write_text("PDB\tCHAIN\tACCESSION\tEC_NUMBER\n1aaa\tA\tX\t1.1.1.1\n")
    (tmp_path / "ex.txt").write_text("1.1.1.1\n")
    rc = r.main(["build", *args, "--variant", "cif_curated", "--verify-report", str(rep),
                 "--exclude-ec-file", str(tmp_path / "ex.txt"), "--pdb2ec", str(sifts),
                 "--out", str(tmp_path / "o.pkl")])
    assert rc == 3 and not (tmp_path / "o.pkl").exists()


def test_build_removes_excluded_source(tmp_path):
    args = _workspace(tmp_path, "cif_curated")
    rep = tmp_path / "rep.json"
    r.main(["verify", *args, "--n", "30", "--report", str(rep)])
    sifts = tmp_path / "sifts.tsv"
    sifts.write_text("# comment\nPDB\tCHAIN\tACCESSION\tEC_NUMBER\n1aaa\tA\tX\t1.1.1.1\n"
                     "2bbb\tA\tY\t2.2.2.2\n")
    (tmp_path / "ex.txt").write_text("1.1.1.1\n")
    out = tmp_path / "o.pkl"
    rc = r.main(["build", *args, "--variant", "cif_curated", "--verify-report", str(rep),
                 "--exclude-ec-file", str(tmp_path / "ex.txt"), "--pdb2ec", str(sifts),
                 "--out", str(out)])
    assert rc == 0
    new = pickle.loads(out.read_bytes())
    ref = pickle.loads((tmp_path / "cof.pkl").read_bytes())
    assert set(new) == set(ref)
    for u in new:
        assert new[u].shape == ref[u].shape and new[u].dtype == torch.float32
        # ZN came only from the excluded entry 1AAA; XYZ is uncurated -> nothing typed
        assert new[u][:, 1 + r.TYPE_INDEX["ZN"]].sum() == 0
    assert any(ref[u][:, 1 + r.TYPE_INDEX["ZN"]].sum() > 0 for u in ref)


def test_extractor_variant_matches_original_and_drops_excluded(tmp_path):
    from enzymeforge.data.cofactor_extractor import (
        compute_residue_cofactor_features, parse_transplanted_ligands)
    _cif(tmp_path / "P1.cif", "P1", 5, [("ZN", "B", [(0.0, 3.0, 0.0)]),
                                         ("HEM", "C", [(15.2, 2.0, 0.0)])])
    _json(tmp_path / "P1.json", [("1ABC", ["B"]), ("2XYZ", ["C"])])
    st = torch.zeros(5, 5, 3)
    st[:, 1, 0] = torch.arange(5) * 3.8
    ref = compute_residue_cofactor_features(
        st[:, 1, :].numpy(), parse_transplanted_ligands((tmp_path / "P1.cif").read_text())).numpy()
    got, _, _ = r.build_one("P1", tmp_path / "P1.json", tmp_path / "P1.cif", "extractor", (st, "AAAAA"))
    assert np.array_equal(got, ref)
    cut, _, nd = r.build_one("P1", tmp_path / "P1.json", tmp_path / "P1.cif", "extractor", st,
                             exclude_pdb={"1abc"})
    assert ref[:, 1:].sum() > 0                       # the original code parsed the file
    assert nd == 1 and cut[:, 1 + r.TYPE_INDEX["ZN"]].sum() == 0 and cut[:, 1:].sum() > 0
    none, _, _ = r.build_one("P1", None, tmp_path / "P1.cif", "extractor", st, exclude_pdb={"1abc"})
    assert none is None   # excluding without the JSON is refused, never silently kept


def test_model_ca_skips_nonnumeric_seq_id(tmp_path):
    _cif(tmp_path / "a.cif", "A", 3, [])
    lines = (tmp_path / "a.cif").read_text().splitlines()
    k = max(i for i, l in enumerate(lines) if l.startswith("ATOM"))
    lines.insert(k + 1, "ATOM 99 C CA . UNK A 1 . ? 9.0 9.0 9.0")
    (tmp_path / "a.cif").write_text("\n".join(lines) + "\n")
    assert r.model_ca(r.parse_atom_site(tmp_path / "a.cif")).shape == (3, 3)


def test_verify_survives_a_broken_file(tmp_path):
    args = _workspace(tmp_path, "cif_curated")
    bad = sorted((tmp_path / "cif").glob("*.cif"))[1]
    bad.write_text("data_x\n# no atom_site loop\n")
    rep = tmp_path / "rep.json"
    r.main(["verify", *args, "--n", "30", "--report", str(rep)])
    out = json.loads(rep.read_text())
    assert out["cif_curated"]["errors"] >= 1
    assert out["cif_curated"]["exact_frac"] < 1.0      # errors count against the gate


def test_missing_file_scored_as_zeros_and_gate_is_per_variant(tmp_path):
    args = _workspace(tmp_path, "cif_curated")
    zero_ids = [f"Q{k:04d}" for k in range(30) if k % 5 == 0]      # no ligands -> zero ref
    for u in zero_ids:
        (tmp_path / "cif" / f"{u}.cif").unlink()                     # like an AlphaFill 404
    rep = tmp_path / "rep.json"
    r.main(["verify", *args, "--n", "30", "--report", str(rep)])
    out = json.loads(rep.read_text())
    assert 0 < out["extractor"]["no_input"] <= len(zero_ids)   # sample holds n//10 zero refs
    # every sampled protein is scored, including those without a file
    assert out["extractor"]["n"] == out["pkl_all"]["n"]
    assert out["cif_curated"]["exact_frac"] == 1.0 and out["cif_curated"]["passes"]
    assert "cif_curated" in out["_passing"] and "pkl_curated" in out["_passing"]
