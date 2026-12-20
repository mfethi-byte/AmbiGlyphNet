"""Predeclared synthetic perturbations for stress testing (images as float in [0, 1]).

These are crude, controlled stress tests.  Morphological operators and
small-component removal do not identify Arabic dots semantically, and none of
the perturbations is evidence of real-world robustness.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import ndimage

from .data import to_float


def clip01(x):
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def translate(X, dy: int = 0, dx: int = 0) -> np.ndarray:
    """Zero-filled integer translation (also used for test-time augmentation)."""
    X = np.asarray(X)
    if dy == 0 and dx == 0:
        return X.copy()
    out = np.zeros_like(X)
    h, w = X.shape[1:3]
    out[:, max(0, dy):min(h, h + dy), max(0, dx):min(w, w + dx)] = \
        X[:, max(0, -dy):min(h, h - dy), max(0, -dx):min(w, w - dx)]
    return out


def rotate(X, degrees: float) -> np.ndarray:
    X = to_float(X)
    return ndimage.rotate(X, degrees, axes=(2, 1), reshape=False, order=1,
                          mode="constant", cval=0.0).astype(np.float32)


def contrast(X, factor: float) -> np.ndarray:
    X = to_float(X)
    mu = X.mean(axis=(1, 2, 3), keepdims=True)
    return clip01((X - mu) * factor + mu)


def brightness(X, offset: float) -> np.ndarray:
    return clip01(to_float(X) + offset)


def _morph(X, op, threshold: float, iterations: int) -> np.ndarray:
    X = to_float(X)
    out = np.empty_like(X)
    for i, im in enumerate(X[..., 0]):
        fg = op(im > threshold, iterations=iterations)
        # Keep the original grey level where ink survives; new ink takes the image maximum.
        out[i, ..., 0] = np.where(fg, np.where(im > threshold, im, im.max()), 0.0)
    return out


def erosion(X, threshold: float = 0.35, iterations: int = 1) -> np.ndarray:
    return _morph(X, ndimage.binary_erosion, threshold, iterations)


def dilation(X, threshold: float = 0.35, iterations: int = 1) -> np.ndarray:
    return _morph(X, ndimage.binary_dilation, threshold, iterations)


def small_component_removal(X, threshold: float = 0.35, fraction: float = 0.15) -> np.ndarray:
    """Remove connected components no larger than ``fraction`` of the ink area,
    always keeping the largest component."""
    X = to_float(X)
    out = X.copy()
    for i, im in enumerate(X[..., 0]):
        lab, n = ndimage.label(im > threshold)
        if n <= 1:
            continue
        sizes = np.bincount(lab.ravel()); sizes[0] = 0
        limit = max(1, int(sizes.sum() * fraction))
        small = np.flatnonzero((sizes <= limit) & (sizes > 0))
        small = small[small != sizes.argmax()]
        out[i, ..., 0][np.isin(lab, small)] = 0.0
    return out


PERTURBATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "clean": lambda X: to_float(X),
    "translate_x_plus1": lambda X: to_float(translate(X, 0, 1)),
    "translate_x_minus1": lambda X: to_float(translate(X, 0, -1)),
    "translate_y_plus1": lambda X: to_float(translate(X, 1, 0)),
    "translate_y_minus1": lambda X: to_float(translate(X, -1, 0)),
    "translate_x_plus2": lambda X: to_float(translate(X, 0, 2)),
    "rotate_plus5deg": lambda X: rotate(X, 5),
    "rotate_minus5deg": lambda X: rotate(X, -5),
    "contrast_0.75": lambda X: contrast(X, .75),
    "contrast_1.25": lambda X: contrast(X, 1.25),
    "brightness_minus0.08": lambda X: brightness(X, -.08),
    "brightness_plus0.08": lambda X: brightness(X, .08),
    "erosion_1": lambda X: erosion(X),
    "dilation_1": lambda X: dilation(X),
    "small_component_removal": lambda X: small_component_removal(X),
}
