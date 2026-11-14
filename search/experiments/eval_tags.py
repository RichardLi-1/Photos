"""Photos keyword tagging (docs/photos-integration.md): how findable photos are through Apple Photos' own search bar.

Mirrors ios/Core/Search/Tagger.swift on stored embeddings (no model is loaded) and simulates Photos keyword search:
a query word matches a photo when it equals a word of one of the photo's keywords ("dog" matches "hunting dog").

  findability   Flickr1k: share of photos where >=1 salient caption noun (in >=2 of its 5 captions, singular, in the
                vocabulary) is a keyword; coverage = share of those nouns found
  confirmed     share of a photo's direct concepts that some caption names: a LOWER bound on precision (captions
                omit most things); real precision = --sample, checked by hand
  library       eval_set.json object/scene queries through keyword search on the 21k library: recall, precision

usage (repo root; uses ml/.venv for nltk/WordNet): ml/.venv/bin/python search/experiments/eval_tags.py [--tune] [--sample 50]
"""
import argparse
import csv
import itertools
import json
import os
import random
import sqlite3
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
D = f"{ROOT}/search/data"
MODELS = f"{ROOT}/ios/Core/Models"
STOP = set("a an the of in on at to with and or for from by is are was were be its it his her their this that these "
           "those some two three four one several other while near into through over under up down out off "
           "front side top back next behind".split())


class Tagger:
    """numpy twin of Tagger.swift."""

    def __init__(self, select=None):
        meta = json.load(open(f"{MODELS}/siglip2_tags.json"))
        cal = json.load(open(f"{MODELS}/siglip2_meta.json"))
        self.concepts = meta["concepts"]
        self.T = np.fromfile(f"{MODELS}/siglip2_tags.f16", "<f2").astype(np.float32).reshape(len(self.concepts), meta["dim"])
        self.mean = np.array([c["mean"] for c in self.concepts], np.float32)
        self.std = np.maximum(np.array([c["std"] for c in self.concepts], np.float32), 1e-4)
        self.scale, self.bias = cal["logit_scale"], cal["logit_bias"]
        self.select = dict(meta["select"], **(select or {}))

    def direct(self, V):
        """Per photo: indices of kept concepts, best first."""
        S = V @ self.T.T
        Z = (S - self.mean) / self.std
        P = 1 / (1 + np.exp(-(self.scale * S + self.bias)))
        s = self.select
        Z = np.where((P >= s["floor"]) & (Z >= s["z_min"]), Z, -np.inf)
        Zall = (S - self.mean) / self.std
        always = [i for i, c in enumerate(self.concepts) if c["term"] in set(s.get("always", []))]
        k = s["k"]
        top = np.argpartition(-Z, k, axis=1)[:, :k]
        out = []
        for r, (row, idx) in enumerate(zip(Z, top)):
            idx = idx[np.isfinite(row[idx])]
            kept = list(idx[np.argsort(-row[idx])])
            kept += [i for i in always if Zall[r, i] >= s.get("always_z", np.inf) and i not in kept]
            out.append(kept)
        return out

    def keywords(self, kept):
        words, seen = [], set()
        for i in kept:  # direct terms first, then their synonyms and parents
            for w in [self.concepts[i]["term"]]:
                if w not in seen:
                    seen.add(w); words.append(w)
        for i in kept:
            for w in self.concepts[i]["syn"] + self.concepts[i]["parents"]:
                if w not in seen:
                    seen.add(w); words.append(w)
        return words[:self.select["max"]]


def tokens(keywords):
    return {t for k in keywords for t in k.split()}


def wordnet():
    import nltk
    nltk.data.path.insert(0, f"{ROOT}/ml/data/nltk")
    from nltk.corpus import wordnet as wn
    return wn


def flickr(tagger, wn):
    rows = list(csv.DictReader(open(f"{D}/flickr1k/captions.csv")))
    V = np.load(f"{D}/cache/flickr_img__siglip2-b16-384.npy").astype(np.float32)
    vocab_words = {t for c in tagger.concepts for w in [c["term"], *c["syn"], *c["parents"]] for t in w.split()}
    kept = tagger.direct(V)
    found = scored = cover = cover_n = conf = conf_n = 0
    n_kw = []
    for r, k in zip(rows, kept):
        caps = json.loads(r["tokens"])
        counts = {}
        for cap in caps:
            for w in {wn.morphy(t, wn.NOUN) or t for t in cap if t not in STOP and t.isalpha()}:
                counts[w] = counts.get(w, 0) + 1
        salient = {w for w, n in counts.items() if n >= 2 and w in vocab_words and wn.synsets(w, wn.NOUN)}
        kw = tagger.keywords(k)
        n_kw.append(len(kw))
        toks = tokens(kw)
        hit = salient & toks
        if salient:
            scored += 1
            found += bool(hit)
        cover += len(hit); cover_n += len(salient)
        named = set(counts)
        for i in k:
            conf_n += 1
            conf += any(t in named for t in tagger.concepts[i]["term"].split())
    return {"findable": found / max(scored, 1), "coverage": cover / max(cover_n, 1), "confirmed": conf / max(conf_n, 1),
            "keywords/photo": float(np.mean(n_kw)), "photos": scored}


def library(tagger):
    con = sqlite3.connect(f"file:{D}/index/library.sqlite?mode=ro", uri=True)
    z = np.load(f"{D}/index/vectors__siglip2-b16-384.npz")
    ids, V = z["ids"], z["X"].astype(np.float32)
    toks = []
    for i in range(0, len(V), 2000):
        toks += [tokens(tagger.keywords(k)) for k in tagger.direct(V[i:i + 2000])]
    queries = [q for q in json.load(open(f"{HERE}/eval_set.json"))["queries"] if q["type"] == "object/scene"]
    rec, prec = [], []
    for q in queries:
        words = [w for w in q["query"].lower().split() if w not in STOP]
        got = {int(pid) for pid, t in zip(ids, toks) if all(w in t for w in words)}
        rel = set(q["relevant"]) & {int(x) for x in ids}
        rec.append(len(got & rel) / max(len(rel), 1))
        prec.append(len(got & rel) / len(got) if got else 0.0)
    con.close()
    return {"queries": len(queries), "recall": float(np.mean(rec)), "precision": float(np.mean(prec))}


def sample(tagger, n):
    """Random demo-library photos with their keywords, for the hand precision check."""
    con = sqlite3.connect(f"file:{D}/index-demo/library.sqlite?mode=ro", uri=True)
    z = np.load(f"{D}/index-demo/vectors__siglip2-b16-384.npz")
    pick = random.Random(0).sample(range(len(z["ids"])), n)
    kept = tagger.direct(z["X"][pick].astype(np.float32))
    out = []
    for j, k in zip(pick, kept):
        path = con.execute("SELECT path FROM photos WHERE id=?", (int(z["ids"][j]),)).fetchone()[0]
        out.append({"path": path, "direct": [tagger.concepts[i]["term"] for i in k], "keywords": tagger.keywords(k)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="grid over z_min, k, floor on Flickr1k")
    ap.add_argument("--sample", type=int, default=0, help="write N random photos + keywords to results/tag_sample.json")
    a = ap.parse_args()
    wn = wordnet()
    t = Tagger()
    print("select", t.select)
    print("flickr ", json.dumps(flickr(t, wn)))
    print("library", json.dumps(library(t)))
    if a.tune:
        for z_min, k, floor in itertools.product([1.5, 2.0, 2.5, 3.0, 3.5], [10, 25, 40], [0.0, 0.0005, 0.002]):
            r = flickr(Tagger({"z_min": z_min, "k": k, "floor": floor}), wn)
            print(f"z_min={z_min} k={k} floor={floor}  " + "  ".join(f"{k_}={v:.3f}" for k_, v in r.items()))
    if a.sample:
        path = f"{HERE}/results/tag_sample.json"
        json.dump(sample(t, a.sample), open(path, "w"), indent=1)
        print("wrote", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    sys.exit(main())
