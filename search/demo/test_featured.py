"""featured.py: the demo wall's opening order. Pure numpy: a fake library and a fake text encoder, no model."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import featured  # noqa: E402

D = 16


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def library(seed=0, n=300):
    """Rows 0-9 lean "good" (axis 0), rows 10-19 lean "bad" (axis 1), the rest are random."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, D)).astype(np.float32) * 0.3
    X[:10, 0] += 4  # good-looking...
    X[np.arange(10), 2 + np.arange(10)] += 2  # ...and each about something different, so they aren't near-repeats
    X[10:20, 1] += 3
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    ids = np.arange(1000, 1000 + n)
    return X, ids


def embed(text):
    return unit(np.eye(D)[0] if text in featured.GOOD else np.eye(D)[1])


def test_every_photo_appears_exactly_once():
    X, ids = library()
    order = featured.featured_order(X, ids, embed, n=20)
    assert sorted(order) == sorted(int(i) for i in ids)


def test_best_looking_photos_open_the_wall_and_bad_ones_dont(monkeypatch):
    monkeypatch.setattr(featured, "MAX_COS", 1.01)  # ranking only; the variety filter has its own test below
    X, ids = library()
    order = featured.featured_order(X, ids, embed, n=20)
    good = {1000 + i for i in range(10)}
    assert len(set(order[:10]) & good) >= 9  # random rows are noisy; one may edge out a good one
    assert not set(order[:20]) & {1010 + i for i in range(10)}  # "bad" rows never featured


def test_near_repeats_are_skipped_in_the_featured_set():
    X, ids = library()
    X = np.vstack([X, X[0] + 0.001 * np.ones(D, np.float32)])  # a near-copy of the best photo
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    ids = np.append(ids, 9999)
    order = featured.featured_order(X, ids, embed, n=20)
    assert 9999 not in order[:20]
    assert 9999 in order


def test_skip_mask_and_never_feature_list_are_respected():
    X, ids = library()
    skip = np.zeros(len(ids), bool)
    skip[0] = True  # e.g. the best photo has a watermark the OCR read
    order = featured.featured_order(X, ids, embed, n=20, skip=skip)
    assert 1000 not in order[:20] and 1000 in order
    old = featured.NEVER_FEATURE
    try:
        featured.NEVER_FEATURE = {1001}
        order = featured.featured_order(X, ids, embed, n=20)
        assert 1001 not in order[:20] and 1001 in order
    finally:
        featured.NEVER_FEATURE = old


def test_order_is_stable_between_calls():
    X, ids = library()
    assert featured.featured_order(X, ids, embed, n=20) == featured.featured_order(X, ids, embed, n=20)
