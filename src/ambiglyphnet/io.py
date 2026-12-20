"""Model-object-free prediction container and file schema.

A :class:`PredictionSet` holds reference labels, an ``(N, K)`` class-score
matrix and optional per-sample diagnostics (gate, entropy, ...).  It is saved
as ``.npz`` (keys ``y_true``, ``probs``, plus extras) or as CSV with columns
``y_true, p_0 ... p_{K-1}``, a plain table that external tools can read.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .metadata import GlyphMetadata, check_labels, default_metadata


@dataclass
class PredictionSet:
    y_true: np.ndarray
    probs: np.ndarray
    extras: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.y_true = np.asarray(self.y_true)
        self.probs = np.asarray(self.probs, dtype=np.float64)
        if self.probs.ndim != 2:
            raise ValueError(f"probs must be 2-D (N, K); got {self.probs.shape}")
        if len(self.y_true) != len(self.probs):
            raise ValueError(f"{len(self.y_true)} labels but {len(self.probs)} score rows")
        if not np.isfinite(self.probs).all():
            raise ValueError("probs contain NaN or inf")
        for k, v in self.extras.items():
            v = np.asarray(v)
            if len(v) != len(self.y_true):
                raise ValueError(f"extra '{k}' has length {len(v)}, expected {len(self.y_true)}")
            self.extras[k] = v

    # ---------------------------------------------------------------- checks
    def validate(self, metadata: GlyphMetadata | None = None,
                 require_probabilities: bool = True, atol: float = 1e-3) -> "PredictionSet":
        md = metadata or default_metadata()
        self.y_true = check_labels(self.y_true, md, "y_true")
        if self.probs.shape[1] != md.num_classes:
            raise ValueError(f"probs have {self.probs.shape[1]} columns; metadata has "
                             f"{md.num_classes} classes")
        if require_probabilities:
            if (self.probs < -atol).any():
                raise ValueError("probs contain negative values")
            s = self.probs.sum(1)
            if np.abs(s - 1).max() > atol:
                raise ValueError(f"probability rows do not sum to 1 (max deviation "
                                 f"{np.abs(s - 1).max():.3g}); pass require_probabilities=False "
                                 "for uncalibrated scores")
        return self

    @property
    def y_pred(self) -> np.ndarray:
        return self.probs.argmax(1)

    def __len__(self) -> int:
        return len(self.y_true)

    # --------------------------------------------------------------- npz I/O
    def save_npz(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, y_true=self.y_true, probs=self.probs.astype(np.float32),
                            **self.extras, _info=np.array(json.dumps(self.info)))

    @classmethod
    def load_npz(cls, path: str | Path, probs_key: str = "probs") -> "PredictionSet":
        z = np.load(path, allow_pickle=False)
        if probs_key not in z.files:
            raise KeyError(f"{path}: key '{probs_key}' not found (available: {z.files})")
        info = json.loads(str(z["_info"])) if "_info" in z.files else {}
        info.setdefault("source", str(path))
        extras = {k: z[k] for k in z.files
                  if k not in ("y_true", "_info", probs_key) and z[k].ndim == 1}
        return cls(z["y_true"], z[probs_key], extras, info)

    # --------------------------------------------------------------- CSV I/O
    def to_frame(self, prefix: str = "p_") -> pd.DataFrame:
        df = pd.DataFrame(self.probs, columns=[f"{prefix}{i}" for i in range(self.probs.shape[1])])
        df.insert(0, "y_pred", self.y_pred)
        df.insert(0, "y_true", self.y_true.astype(int))
        for k, v in self.extras.items():
            df[k] = v
        return df

    def save_csv(self, path: str | Path, prefix: str = "p_") -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.to_frame(prefix).to_csv(path, index=False)

    @classmethod
    def load_csv(cls, path: str | Path, prefix: str = "p_",
                 label_col: str = "y_true") -> "PredictionSet":
        df = pd.read_csv(path)
        cols = sorted([c for c in df.columns if c.startswith(prefix) and c[len(prefix):].isdigit()],
                      key=lambda c: int(c[len(prefix):]))
        if not cols:
            raise ValueError(f"No score columns with prefix '{prefix}' in {path}")
        idx = [int(c[len(prefix):]) for c in cols]
        if idx != list(range(len(idx))):
            raise ValueError(f"Score columns must be {prefix}0..{prefix}{len(idx) - 1} without gaps")
        return cls(df[label_col].to_numpy(), df[cols].to_numpy(), {}, {"source": str(path)})


def ensemble(sets: list[PredictionSet], name: str = "ensemble") -> PredictionSet:
    """Average class scores of prediction sets that share identical labels and order."""
    if not sets:
        raise ValueError("No prediction sets to ensemble")
    y = sets[0].y_true
    for s in sets[1:]:
        if not np.array_equal(s.y_true, y):
            raise ValueError("Prediction sets do not share identical y_true ordering")
    return PredictionSet(y, np.mean([s.probs for s in sets], axis=0), {},
                         {"name": name, "members": [s.info.get("source", "?") for s in sets]})
