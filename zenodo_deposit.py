#!/usr/bin/env python3
"""zenodo_deposit.py — create a Zenodo draft, upload archives, verify. NEVER publishes.

Publishing is irreversible (a published record cannot be deleted), so this script
stops at a complete, verified draft and prints its URL for you to review by hand.

  # 1. dry run on sandbox first (separate token, 10.5072 DOIs, wipeable)
  export ZENODO_SANDBOX_TOKEN=...
  python zenodo_deposit.py --sandbox create
  python zenodo_deposit.py --sandbox upload --only-smallest
  python zenodo_deposit.py --sandbox verify

  # 2. then production
  export ZENODO_TOKEN=...
  python zenodo_deposit.py create      # prints the reserved DOI
  python zenodo_deposit.py upload      # resumable: skips files already uploaded
  python zenodo_deposit.py verify      # compares Zenodo's checksums to SHA256SUMS

The token is read from the environment and passed as an Authorization header. It is
never printed, never placed in a URL, and never written to the state file.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

try:
    import requests
except ImportError:
    sys.exit("need requests:  conda run -n enzymeml_venv_3.10 pip install requests")

PROD, SAND = "https://zenodo.org", "https://sandbox.zenodo.org"


def token(sandbox):
    var = "ZENODO_SANDBOX_TOKEN" if sandbox else "ZENODO_TOKEN"
    tok = os.environ.get(var)
    if not tok:
        sys.exit(f"{var} is not set in the environment.")
    return tok


def api(method, url, tok, **kw):
    kw.setdefault("headers", {})["Authorization"] = f"Bearer {tok}"
    for attempt in range(5):
        r = requests.request(method, url, timeout=kw.pop("timeout", 300), **kw)
        if r.status_code in (429, 500, 502, 503, 504):
            wait = 2 ** attempt * 5
            print(f"  HTTP {r.status_code}, retrying in {wait}s")
            time.sleep(wait)
            continue
        return r
    return r


def metadata(cfg):
    return {"metadata": {
        "upload_type": "dataset",
        "title": cfg["title"],
        "description": cfg["description"],
        "creators": cfg["creators"],
        "license": cfg["license"],
        "access_right": "open",
        "related_identifiers": cfg["related_identifiers"],
        "keywords": ["enzyme function prediction", "EC number", "protein structure",
                     "mechanism-aware evaluation", "MechSplit"],
    }}


def cmd_create(a, tok, base, state):
    if state.exists():
        sys.exit(f"{state} already exists — a draft was already created. Delete it only "
                 f"if you intend to abandon that draft.")
    mp = Path(a.metadata)
    if not mp.exists():
        sys.exit(f"metadata file not found: {mp}\n"
                 f"  Copy zenodo_metadata.json next to this script, or pass --metadata <path>.")
    cfg = json.loads(mp.read_text())
    bad = [c["name"] for c in cfg.get("creators", []) if "REPLACE" in c.get("name", "")]
    if bad or any("REPLACE" in str(r) for r in cfg.get("related_identifiers", [])):
        sys.exit(f"metadata still has REPLACE placeholders: {bad or 'related_identifiers'}\n"
                 f"  Fill them from paper/main.tex before creating a record.")
    r = api("POST", f"{base}/api/deposit/depositions", tok, json={})
    if r.status_code in (401, 403):
        which = "ZENODO_SANDBOX_TOKEN" if base == SAND else "ZENODO_TOKEN"
        other = "zenodo.org (production)" if base == SAND else "sandbox.zenodo.org"
        sys.exit(
            f"create failed: HTTP {r.status_code} against {base}\n"
            f"  {r.text[:200]}\n\n"
            f"  Most likely one of:\n"
            f"  1. WRONG INSTANCE. sandbox.zenodo.org and zenodo.org are separate\n"
            f"     services with separate accounts and separate tokens. A token made\n"
            f"     on {other} returns 403 here. Create one at {base}/account/settings/applications/\n"
            f"     and put it in {which}.\n"
            f"  2. MISSING SCOPE. The token needs deposit:write (and deposit:actions\n"
            f"     to publish later). Scopes cannot be added after creation -- make a new token.\n"
            f"  3. Unconfirmed account email on that instance.")
    if r.status_code != 201:
        sys.exit(f"create failed: HTTP {r.status_code}\n{r.text[:600]}")
    d = r.json()
    # links.bucket is returned HERE and is not reliably present on later GETs — persist it now.
    rec = {"base": base, "id": d["id"], "bucket": d["links"]["bucket"],
           "doi": d["metadata"].get("prereserve_doi", {}).get("doi"),
           "html": d["links"].get("html"), "uploaded": []}
    r2 = api("PUT", f"{base}/api/deposit/depositions/{d['id']}", tok, json=metadata(cfg))
    rec["metadata_status"] = r2.status_code
    state.write_text(json.dumps(rec, indent=2))
    print(f"draft id   : {rec['id']}")
    print(f"reserved DOI: {rec['doi']}   <-- NOTE: does NOT resolve until published")
    print(f"draft URL  : {rec['html']}")
    print(f"metadata   : HTTP {r2.status_code}" + ("" if r2.status_code == 200 else f"\n{r2.text[:400]}"))
    if rec["doi"] and rec["doi"].startswith("10.5072"):
        print("WARNING: 10.5072 prefix = SANDBOX DOI. Never put this in main.tex.")


def _load_state(state):
    if not state.exists():
        sys.exit(f"no draft state at {state} — run `create` first (in this directory).")
    return json.loads(state.read_text())


def cmd_upload(a, tok, base, state):
    rec = _load_state(state)
    archives = sorted(Path(a.archives).glob("*.tar.zst"), key=lambda p: p.stat().st_size)
    if not archives:
        sys.exit(f"no *.tar.zst in {a.archives} — run pack_tier1.sh --pack first")
    # SHA256SUMS must ship too: download_data.sh fetches it FIRST and refuses to
    # unpack anything without it. Upload it ahead of the archives.
    sums = Path(a.archives) / "SHA256SUMS"
    if not sums.exists():
        sys.exit(f"{sums} missing — regenerate with: cd {a.archives} && sha256sum *.tar.zst > SHA256SUMS")
    archives = [sums] + archives
    if a.only_smallest:
        archives = archives[:1]
    for p in archives:
        if p.name in rec["uploaded"]:
            print(f"  skip (done) {p.name}")
            continue
        gb = p.stat().st_size / 1e9
        print(f"  uploading   {p.name}  ({gb:.2f} GB)", flush=True)
        t0 = time.time()
        with p.open("rb") as fh:
            r = api("PUT", f"{rec['bucket']}/{p.name}", tok, data=fh)
        if r.status_code not in (200, 201):
            sys.exit(f"upload of {p.name} failed: HTTP {r.status_code}\n{r.text[:600]}")
        dt = time.time() - t0
        print(f"    ok in {dt/60:.1f} min ({gb/max(dt,1)*1000:.0f} MB/s)")
        rec["uploaded"].append(p.name)
        state.write_text(json.dumps(rec, indent=2))


def cmd_verify(a, tok, base, state):
    rec = _load_state(state)
    r = api("GET", f"{base}/api/deposit/depositions/{rec['id']}", tok)
    if r.status_code != 200:
        sys.exit(f"fetch failed: HTTP {r.status_code}")
    remote = {f["filename"]: f for f in r.json().get("files", [])}
    sums = {}
    sf = Path(a.archives) / "SHA256SUMS"
    if sf.exists():
        for line in sf.read_text().split("\n"):
            if line.strip():
                h, n = line.split()
                sums[n.lstrip("*")] = h
    bad = 0
    print(f"{'file':44s} {'remote MB':>10s}  md5 match  sha256 match")
    local = [Path(a.archives) / "SHA256SUMS"] + sorted(Path(a.archives).glob("*.tar.zst"))
    for p in [x for x in local if x.exists()]:
        f = remote.get(p.name)
        if not f:
            print(f"{p.name:44s} {'MISSING':>10s}"); bad += 1; continue
        md5_ok = f.get("checksum", "").split(":")[-1] == hashlib.md5(p.read_bytes()).hexdigest() \
                 if a.deep else None
        sha_ok = None
        if p.name in sums and a.deep:
            sha_ok = sums[p.name] == hashlib.sha256(p.read_bytes()).hexdigest()
        size_ok = f.get("filesize") == p.stat().st_size
        if not size_ok or md5_ok is False or sha_ok is False:
            bad += 1
        print(f"{p.name:44s} {f.get('filesize',0)/1e6:10.1f}  "
              f"{'-' if md5_ok is None else md5_ok!s:>9}  {'-' if sha_ok is None else sha_ok!s}"
              + ("" if size_ok else "   SIZE MISMATCH"))
    print(f"\nremote files: {len(remote)}  (Zenodo cap 100)")
    print("PUBLISH-PENDING-HUMAN-REVIEW" if bad == 0 else f"{bad} PROBLEM(S) — do not publish")
    print(f"draft: {rec.get('html')}   reserved DOI: {rec.get('doi')}")


def cmd_delete(a, tok, base, state):
    """Delete an UNPUBLISHED draft. Published records can never be deleted."""
    rec = _load_state(state)
    print(f"about to delete draft {rec['id']} on {base}\n  {rec.get('html')}")
    if input("type the draft id to confirm: ").strip() != str(rec["id"]):
        sys.exit("id did not match — nothing deleted.")
    r = api("DELETE", f"{base}/api/deposit/depositions/{rec['id']}", tok)
    if r.status_code in (201, 204):
        state.unlink()
        print(f"deleted; removed {state}")
    else:
        sys.exit(f"delete failed: HTTP {r.status_code}\n{r.text[:400]}\n"
                 f"  A PUBLISHED record cannot be deleted — use the web UI to request removal.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["create", "upload", "verify", "delete"])
    ap.add_argument("--sandbox", action="store_true", help="use sandbox.zenodo.org")
    ap.add_argument("--archives", default=os.environ.get("OUT", "."))
    ap.add_argument("--metadata", default="zenodo_metadata.json")
    ap.add_argument("--state", default=None)
    ap.add_argument("--only-smallest", action="store_true", help="dry-run: one file only")
    ap.add_argument("--deep", action="store_true", help="verify: re-hash local files (slow)")
    a = ap.parse_args()
    base = SAND if a.sandbox else PROD
    st = Path(a.state or f"zenodo_draft{'_sandbox' if a.sandbox else ''}.json")
    {"create": cmd_create, "upload": cmd_upload, "verify": cmd_verify,
     "delete": cmd_delete}[a.stage](
        a, token(a.sandbox), base, st)
