"""Near-duplicate candidate search with 64-bit difference hashes.

Candidates are for manual review only; nothing is removed automatically and
the official test partition must never be edited on the basis of this list.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image


def dhash64(img: np.ndarray) -> np.uint64:
    a = np.asarray(img).squeeze()
    if a.dtype != np.uint8:
        a = np.uint8(np.clip(a, 0, 1) * 255)
    z = np.asarray(Image.fromarray(a).resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (z[:, 1:] > z[:, :-1]).reshape(-1)
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def bit_matrix(X: np.ndarray) -> np.ndarray:
    h = np.array([dhash64(x) for x in X], dtype=">u8")   # big-endian: bit order is stable
    return np.unpackbits(h.view(np.uint8).reshape(-1, 8), axis=1).astype(bool)


def find_candidates(A: np.ndarray, B: np.ndarray, max_hamming: int = 2,
                    block: int = 256) -> pd.DataFrame:
    """All (i, j) with Hamming(dhash(A_i), dhash(B_j)) <= max_hamming (exhaustive)."""
    a = np.packbits(bit_matrix(A), axis=1).view(">u8").ravel()
    b = np.packbits(bit_matrix(B), axis=1).view(">u8").ravel()
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    rows = []
    for s in range(0, len(a), block):
        x = (a[s:s + block, None] ^ b[None, :])
        d = table[x.view(np.uint8).reshape(x.shape[0], x.shape[1], 8)].sum(-1)
        ii, jj = np.nonzero(d <= max_hamming)
        rows.append(pd.DataFrame({"index_a": ii + s, "index_b": jj, "hamming_distance": d[ii, jj]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["index_a", "index_b", "hamming_distance"])


# ----------------------------------------------------------------------------
# Pixel-space similarity (recommended for 32x32 glyphs).
# dHash downsamples to 9x8; on small dark-background glyphs almost every image
# hashes alike, so it produces mostly false candidates.  Here each image is
# mean-centred and L2-normalised, and pairs are ranked by Pearson correlation
# of the full 32x32 pixel grid (1.0 = identical up to brightness/contrast).
# ----------------------------------------------------------------------------
def _normalise(X: np.ndarray) -> np.ndarray:
    v = np.asarray(X, dtype=np.float32).reshape(len(X), -1)
    v = v - v.mean(1, keepdims=True)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.maximum(n, 1e-8)


def find_similar(A: np.ndarray, B: np.ndarray, threshold: float = 0.95,
                 block: int = 1024) -> tuple[pd.DataFrame, np.ndarray]:
    """Exhaustive pairs (i in A, j in B) with pixel correlation >= threshold.

    Also returns, for every image of B, its highest correlation with any image
    of A (useful to report the distribution, e.g. how close test images get to
    the training set).
    """
    a, b = _normalise(A), _normalise(B)
    best = np.empty(len(b), dtype=np.float32)
    rows = []
    for s in range(0, len(b), block):
        sim = b[s:s + block] @ a.T                       # (blk, |A|)
        best[s:s + block] = sim.max(1)
        jj, ii = np.nonzero(sim >= threshold)
        if len(ii):
            rows.append(pd.DataFrame({"index_a": ii, "index_b": jj + s,
                                      "correlation": sim[jj, ii]}))
    cols = ["index_a", "index_b", "correlation"]
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=cols)
    return out.sort_values("correlation", ascending=False, ignore_index=True), best
