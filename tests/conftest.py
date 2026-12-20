import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def make_probs(rng, y, k=28, acc=0.8):
    n = len(y)
    logits = rng.normal(size=(n, k))
    hit = rng.random(n) < acc
    logits[np.arange(n)[hit], y[hit]] += 6
    p = np.exp(logits - logits.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)
