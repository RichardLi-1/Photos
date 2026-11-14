#!/usr/bin/env python3
"""Large versions of a few featured photos for the demo's full-screen hero (the panel the scroll opens into).

The bundle only carries 384 px thumbnails, which look soft and blocky stretched across a screen. This picks the
best-scoring landscape photos from featured.py, fetches each one's 1024 px version from its Flickr page (the same
CC BY photo the bundle already credits), checks it, and writes BUNDLE/hero/<id>.jpg plus hero.json. demo_server.py
serves these for large requests and names the first in /api/stats, so the panel opens into a sharp photo.

  PYTHONPATH=<onnxruntime> search/.venv/bin/python search/demo/fetch_heroes.py --bundle demo-bundle [--n 6]
"""
import argparse
import io
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from PIL import Image  # noqa: E402

from engine import open_bundle  # noqa: E402
from featured import featured_order  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (photo-demo hero fetch)"}
OG = re.compile(r'<meta property="og:image" content="(https://live\.staticflickr\.com/[^"]+_b\.jpg)"')


def get(url: str, timeout: int = 30) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--n", type=int, default=6, help="hero photos to keep")
    ap.add_argument("--candidates", type=int, default=40, help="top featured photos to try")
    a = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        db_copy = os.path.join(tmp, "library.sqlite")
        shutil.copyfile(os.path.join(a.bundle, "library.sqlite"), db_copy)
        S = open_bundle(a.bundle, db_copy)
        embed = getattr(S, "embed_text", None) or S.lib.enc.embed_text
        order = featured_order(S.X, S.ids, embed, skip=getattr(S, "has_text", None))
        credits = {r[0]: (r[1], r[2]) for r in sqlite3.connect(db_copy).execute("SELECT id, flickr_url, creator FROM credits")}

    out = os.path.join(a.bundle, "hero")
    os.makedirs(out, exist_ok=True)
    kept = []
    for pid in order[: a.candidates]:
        if len(kept) >= a.n:
            break
        page, creator = credits.get(pid, (None, None))
        if not page:
            continue
        try:
            m = OG.search(get(page.replace("http://", "https://")).decode("utf-8", "replace"))
            time.sleep(1)
            if not m:
                print(f"  {pid}: no large version on Flickr")
                continue
            data = get(m.group(1))
            time.sleep(1)
            im = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception as e:  # gone from Flickr, private now, network: try the next one
            print(f"  {pid}: skipped ({type(e).__name__})")
            continue
        w, h = im.size
        if max(w, h) < 1000 or not 1.25 <= w / h <= 2.0:  # needs real resolution and a landscape shape for full-bleed
            print(f"  {pid}: {w}x{h}, not used")
            continue
        im.save(os.path.join(out, f"{pid}.jpg"), quality=86, optimize=True, progressive=True)
        kept.append(pid)
        print(f"  {pid}: {w}x{h} by {creator}")
    json.dump({"ids": kept, "source": "Flickr _b (1024 px) of the credited CC BY photo"},
              open(os.path.join(out, "hero.json"), "w"), indent=1)
    print(f"kept {len(kept)} hero photos -> {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
