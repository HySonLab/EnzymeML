#!/usr/bin/env python3
"""Fetch AlphaFill per-entry JSON for test proteins missing from the local cache
(J-BHI review M6). Stdlib only. Resumable, single-threaded and throttled.

STATUS: UNTESTED against the live server (written where alphafill.eu is not
reachable). The request form was confirmed on Cheaha: GET
https://alphafill.eu/v1/aff/<UNIPROT>/json returned HTTP 200 with the same
layout as data/enzymeforge/processed/alphafill/json_cache.

Outputs, under --out-dir: <UNIPROT>.json for HTTP 200, and fetch_log.tsv with
one row per attempt (id, http status, bytes, UTC time). HTTP 404 means AlphaFill
has no entry; it is logged and not retried. Other failures are retried with
backoff and, if they persist, logged and left for a later run.

Usage:
  python scripts/jbhi_fetch_alphafill.py --split mechsplit \
      --cache-dir data/enzymeforge/processed/alphafill/json_cache \
      --out-dir reports/jbhi_revision/alphafill_fetch --delay 1.0
Add --limit N to fetch only N proteins (smoke test).
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDS = {
    "mechsplit": "enzymeforge_v2/ablation/ids/mechsplit.txt",
    "standard": "enzymeforge_v2/ablation/ids/standard.txt",
}
URL = "https://alphafill.eu/v1/aff/{}/json"


def fetch_one(uid: str, timeout: float, retries: int):
    """Return (status, body_bytes_or_None). status is an int HTTP code or a string."""
    last = "error"
    for k in range(retries + 1):
        try:
            with urllib.request.urlopen(URL.format(uid), timeout=timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, None
            last = e.code
        except Exception as e:  # network error, timeout
            last = type(e).__name__
        time.sleep(min(60, 5 * 2 ** k))
    return last, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", choices=list(IDS), default="mechsplit")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.delay < 0.5:
        raise SystemExit("--delay below 0.5 s is refused: this is a public server")

    ids = [x.strip() for x in open(ROOT / IDS[a.split]) if x.strip()]
    cache = {p.stem for p in Path(a.cache_dir).glob("*.json")}
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "fetch_log.tsv"
    done404 = set()
    if log.exists():
        for ln in log.read_text().splitlines():
            f = ln.split("\t")
            if len(f) >= 2 and f[1] == "404":
                done404.add(f[0])
    todo = [u for u in ids if u not in cache and not (out / f"{u}.json").exists() and u not in done404]
    print(f"split={a.split} ids={len(ids)} cached={len(set(ids) & cache)} "
          f"already_fetched={sum((out / f'{u}.json').exists() for u in ids)} "
          f"known_404={len(done404 & set(ids))} to_fetch={len(todo)}", flush=True)
    if a.limit:
        todo = todo[: a.limit]
    n_ok = n_404 = n_fail = 0
    with log.open("a") as lg:
        for i, u in enumerate(todo, 1):
            status, body = fetch_one(u, a.timeout, a.retries)
            if status == 200 and body is not None:
                try:
                    obj = json.loads(body)
                    assert isinstance(obj, dict) and "hits" in obj
                except Exception:
                    status, body = "bad_json", None
            if status == 200:
                tmp = out / f"{u}.json.part"
                tmp.write_bytes(body)
                tmp.rename(out / f"{u}.json")
                n_ok += 1
            elif status == 404:
                n_404 += 1
            else:
                n_fail += 1
            lg.write(f"{u}\t{status}\t{len(body) if body else 0}\t"
                     f"{datetime.now(timezone.utc).isoformat(timespec='seconds')}\n")
            lg.flush()
            if i % 100 == 0:
                print(f"{i}/{len(todo)} ok={n_ok} 404={n_404} failed={n_fail}", flush=True)
            time.sleep(a.delay)
    print(f"finished: ok={n_ok} 404={n_404} failed={n_fail} (failed ids are retried on the next run)")
    return 0 if n_fail == 0 else 3


if __name__ == "__main__":
    raise SystemExit(main())
