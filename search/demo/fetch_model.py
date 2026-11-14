#!/usr/bin/env python3
"""Download one pinned file and verify its size and SHA-256 before keeping it. Stdlib only; runs at docker build time.

usage: python fetch_model.py --url URL --sha256 HEX --size BYTES --out PATH

A connection that drops early (urllib doesn't raise on a short body) is resumed with an HTTP Range request. A final
size or hash mismatch deletes the partial file and exits non-zero, which fails the build. The demo Dockerfile uses it
for the agent planner's GGUF (search/llm_planner.py MODEL), so the 2.5 GB file is fetched by the builder, not uploaded.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request


def fetch(url: str, sha256: str, size: int, out: str, tries: int = 6) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    part = out + ".part"
    h, n, t0 = hashlib.sha256(), 0, time.time()
    with open(part, "wb") as f:
        for attempt in range(1, tries + 1):
            headers = {"User-Agent": "photos-demo-build"}
            if n:
                headers["Range"] = f"bytes={n}-"
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                    if n and r.status != 206:  # the server ignored the range: start over
                        f.seek(0)
                        f.truncate()
                        h, n = hashlib.sha256(), 0
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        h.update(chunk)
                        n += len(chunk)
            except (OSError, urllib.error.URLError) as e:
                print(f"attempt {attempt}: {type(e).__name__}: {e} ({n} bytes so far)", file=sys.stderr)
            if n >= size:
                break
            print(f"attempt {attempt}: connection ended at {n} of {size} bytes; resuming", file=sys.stderr)
            time.sleep(min(30, 3 * attempt))
    if n != size or h.hexdigest() != sha256.lower():
        os.remove(part)
        sys.exit(f"{os.path.basename(out)}: got {n} bytes, sha256 {h.hexdigest()}; expected {size}, {sha256}")
    os.replace(part, out)
    os.chmod(out, 0o444)
    print(f"{os.path.basename(out)}: {n / 1e9:.2f} GB in {time.time() - t0:.0f}s, sha256 ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--size", required=True, type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fetch(a.url, a.sha256, a.size, a.out)


if __name__ == "__main__":
    main()
