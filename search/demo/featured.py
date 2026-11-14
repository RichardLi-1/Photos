"""The demo wall's opening photos: the best-looking, varied shots first, then everything else in a fixed shuffle.

Each photo is scored zero-shot against short descriptions of a good photo and of a bad or awkward one, with the
SigLIP2 text tower the demo already ships and the photo vectors it already stores (no image is decoded). Every
description's scores are z-scored over the library first, so a description that matches everything doesn't dominate.
Then the top photos are picked greedily while skipping near-repeats, so the opening screens aren't twenty sunsets.

    order = featured_order(S.X, S.ids, embed=S.embed_text)   # list of photo ids; ~0.3 s for 15k photos
"""
from __future__ import annotations

import random
from typing import Callable

import numpy as np

GOOD = [
    "a stunning, beautiful photograph",
    "a breathtaking landscape photo",
    "beautiful travel photography",
    "a well-composed photo with beautiful light",
    "an award-winning nature photograph",
    "a beautiful city skyline at dusk",
]
BAD = [
    "a blurry, out-of-focus photo",
    "a dark, grainy, underexposed photo",
    "a low-quality snapshot",
    "an awkward close-up of a person's face",
    "a cluttered, messy room",
    "a screenshot or a scanned document",
    "a crowd of people at an event",
    "a strange, unsettling photo",
    "a photo with a watermark or text written over it",
]
# Never featured: photographer watermarks the OCR pass didn't catch (still in the library and in search results).
NEVER_FEATURE = {3011, 1961, 582}
FEATURED = 240      # photos picked for the opening screens
POOL = 1500         # best-scoring photos considered for them
MAX_COS = 0.74      # skip a photo this similar (cosine) to one already picked: keeps the themes varied


def scores(X, embed: Callable[[str], np.ndarray]) -> np.ndarray:
    """Per photo: mean z-score over GOOD minus mean z-score over BAD."""
    def z(text: str) -> np.ndarray:
        v = np.asarray(embed(text), np.float32)
        s = np.asarray(X @ (v / np.linalg.norm(v)), np.float32)
        return (s - s.mean()) / max(float(s.std()), 1e-6)
    return np.mean([z(t) for t in GOOD], axis=0) - np.mean([z(t) for t in BAD], axis=0)


def featured_order(X, ids, embed: Callable[[str], np.ndarray], n: int = FEATURED, seed: int = 7,
                   skip: np.ndarray | None = None) -> list[int]:
    """Photo ids for the wall: n varied, high-scoring photos first, then the rest shuffled with `seed`.
    skip: rows never featured, e.g. photos with readable text in them (watermarks, signs, captions)."""
    sc = scores(X, embed)
    if skip is not None:
        sc = np.where(skip, -np.inf, sc)
    sc = np.where(np.isin(np.asarray(ids), list(NEVER_FEATURE)), -np.inf, sc)
    pool = np.argsort(-sc)[:POOL]
    vecs = np.asarray(X[pool], np.float32)
    vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
    picked: list[int] = []
    for j in range(len(pool)):
        if len(picked) >= n:
            break
        if picked and float(np.max(vecs[picked] @ vecs[j])) >= MAX_COS:
            continue
        picked.append(j)
    first = [int(ids[pool[j]]) for j in picked]
    taken = set(first)
    rest = [int(i) for i in ids if int(i) not in taken]
    random.Random(seed).shuffle(rest)
    return first + rest
