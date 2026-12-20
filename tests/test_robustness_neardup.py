import numpy as np

from ambiglyphnet import robustness as R
from ambiglyphnet.neardup import dhash64, find_candidates


def test_translate_exact():
    X = np.arange(2 * 4 * 4).reshape(2, 4, 4, 1).astype(np.float32)
    t = R.translate(X, 1, 0)
    assert np.all(t[:, 0] == 0) and np.array_equal(t[:, 1:], X[:, :-1])
    t = R.translate(X, 0, -1)
    assert np.all(t[:, :, -1] == 0) and np.array_equal(t[:, :, :-1], X[:, :, 1:])
    assert np.array_equal(R.translate(X, 0, 0), X)


def test_all_perturbations_shape_and_range():
    rng = np.random.default_rng(0)
    X = (rng.random((6, 32, 32, 1)) > .8).astype(np.uint8) * 255
    for name, fn in R.PERTURBATIONS.items():
        Y = fn(X)
        assert Y.shape == X.shape and Y.dtype == np.float32, name
        assert Y.min() >= 0 and Y.max() <= 1, name


def test_small_component_removal_keeps_body():
    im = np.zeros((1, 32, 32, 1), np.float32)
    im[0, 5:25, 10:14] = 1.0          # body: 80 px
    im[0, 2, 20] = 1.0                # dot: 1 px
    out = R.small_component_removal(im)
    assert out[0, 2, 20, 0] == 0 and out[0, 5:25, 10:14].sum() == 80


def test_neardup_finds_identical():
    rng = np.random.default_rng(0)
    A = rng.integers(0, 256, (20, 32, 32, 1), dtype=np.uint8)
    B = np.concatenate([rng.integers(0, 256, (30, 32, 32, 1), dtype=np.uint8), A[[4]]])
    c = find_candidates(A, B, max_hamming=0)
    assert ((c.index_a == 4) & (c.index_b == 30)).any()
    assert dhash64(A[0]) == dhash64(A[0].copy())


def test_find_similar_flags_copies_not_different_glyphs():
    from ambiglyphnet.neardup import find_similar
    rng = np.random.default_rng(1)
    A = np.zeros((50, 32, 32, 1), np.uint8)
    for k in range(50):                                   # sparse random "glyphs"
        A[k, rng.integers(5, 27, 40), rng.integers(5, 27, 40)] = 255
    B = np.concatenate([A[[7]], (A[[9]] * 0.8).astype(np.uint8),
                        np.zeros((1, 32, 32, 1), np.uint8)])
    B[2, 10:20, 15] = 255
    pairs, best = find_similar(A, B, threshold=0.95)
    got = set(zip(pairs.index_a, pairs.index_b))
    assert (7, 0) in got and (9, 1) in got                # exact and rescaled copies
    assert not any(j == 2 for _, j in got)                # unrelated glyph not flagged
    assert best[0] > 0.999 and best[2] < 0.95
