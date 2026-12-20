"""Structural metadata for the 28 isolated Arabic letters.

Each class carries an operational skeleton family, a secondary-component
(dot) count and a dot position.  The assignments are an operational convention
for isolated characters, not a unique linguistic taxonomy.
Alternative orderings or conventions can be supplied through
:meth:`GlyphMetadata.from_records` or :meth:`GlyphMetadata.from_csv`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

POSITIONS: tuple[str, ...] = ("none", "above", "below")
REQUIRED_FIELDS = ("id", "name", "family", "dot_count", "dot_position")

_DEFAULT = [
    # id, name, glyph, family, dot_count, dot_position
    (0, "alef", "ا", "alef", 0, "none"),
    (1, "beh", "ب", "beh", 1, "below"),
    (2, "teh", "ت", "beh", 2, "above"),
    (3, "theh", "ث", "beh", 3, "above"),
    (4, "jeem", "ج", "jeem", 1, "below"),
    (5, "hah", "ح", "jeem", 0, "none"),
    (6, "khah", "خ", "jeem", 1, "above"),
    (7, "dal", "د", "dal", 0, "none"),
    (8, "thal", "ذ", "dal", 1, "above"),
    (9, "reh", "ر", "reh", 0, "none"),
    (10, "zain", "ز", "reh", 1, "above"),
    (11, "seen", "س", "seen", 0, "none"),
    (12, "sheen", "ش", "seen", 3, "above"),
    (13, "sad", "ص", "sad", 0, "none"),
    (14, "dad", "ض", "sad", 1, "above"),
    (15, "tah", "ط", "tah", 0, "none"),
    (16, "zah", "ظ", "tah", 1, "above"),
    (17, "ain", "ع", "ain", 0, "none"),
    (18, "ghain", "غ", "ain", 1, "above"),
    (19, "feh", "ف", "feh", 1, "above"),
    (20, "qaf", "ق", "feh", 2, "above"),
    (21, "kaf", "ك", "kaf", 0, "none"),
    (22, "lam", "ل", "lam", 0, "none"),
    (23, "meem", "م", "meem", 0, "none"),
    (24, "noon", "ن", "noon", 1, "above"),
    (25, "heh", "ه", "heh", 0, "none"),
    (26, "waw", "و", "waw", 0, "none"),
    (27, "yeh", "ي", "yeh", 2, "below"),
]


@dataclass(frozen=True)
class GlyphMetadata:
    """Validated class metadata and the derived arrays used by losses and reports."""

    records: tuple[Mapping, ...]

    # ------------------------------------------------------------------ build
    def __post_init__(self):
        ids = [int(r["id"]) for r in self.records]
        if ids != list(range(len(ids))):
            raise ValueError("Metadata ids must be contiguous 0..K-1 in order; got %s" % ids)
        for r in self.records:
            missing = [f for f in REQUIRED_FIELDS if f not in r]
            if missing:
                raise ValueError(f"Metadata record {r} lacks fields {missing}")
            if r["dot_position"] not in POSITIONS:
                raise ValueError(f"Invalid dot_position {r['dot_position']!r} for {r['name']}")
            if int(r["dot_count"]) < 0:
                raise ValueError(f"Negative dot_count for {r['name']}")
            if (int(r["dot_count"]) == 0) != (r["dot_position"] == "none"):
                raise ValueError(f"dot_count/dot_position inconsistent for {r['name']}")
        names = [r["name"] for r in self.records]
        if len(set(names)) != len(names):
            raise ValueError("Class names must be unique")

    @classmethod
    def from_records(cls, records: Iterable[Mapping]) -> "GlyphMetadata":
        recs = tuple(dict(r) for r in sorted(records, key=lambda r: int(r["id"])))
        return cls(recs)

    @classmethod
    def from_csv(cls, path: str | Path) -> "GlyphMetadata":
        df = pd.read_csv(path)
        return cls.from_records(df.to_dict("records"))

    # ------------------------------------------------------------- properties
    @property
    def num_classes(self) -> int:
        return len(self.records)

    @property
    def names(self) -> list[str]:
        return [r["name"] for r in self.records]

    @property
    def family_names(self) -> list[str]:
        return sorted({r["family"] for r in self.records})

    @property
    def class_family(self) -> np.ndarray:
        idx = {f: i for i, f in enumerate(self.family_names)}
        return np.array([idx[r["family"]] for r in self.records], dtype=np.int32)

    @property
    def dot_count(self) -> np.ndarray:
        return np.array([int(r["dot_count"]) for r in self.records], dtype=np.int32)

    @property
    def num_dot_count_classes(self) -> int:
        return int(self.dot_count.max()) + 1

    @property
    def dot_position(self) -> np.ndarray:
        idx = {p: i for i, p in enumerate(POSITIONS)}
        return np.array([idx[r["dot_position"]] for r in self.records], dtype=np.int32)

    @property
    def sibling_mask(self) -> np.ndarray:
        """K x K float mask; entry (y, c) is 1 when c shares y's family and c != y."""
        f = self.class_family
        m = (f[:, None] == f[None, :]).astype(np.float32)
        np.fill_diagonal(m, 0.0)
        return m

    @property
    def dotted_classes(self) -> list[int]:
        return [int(r["id"]) for r in self.records if int(r["dot_count"]) > 0]

    def relation(self, true_id: int, pred_id: int) -> str:
        """Deterministic structural relation of an ordered (true, predicted) pair.

        Hierarchy: skeleton family > dot count > dot position > same structure.
        """
        if true_id == pred_id:
            return "correct"
        a, b = self.records[true_id], self.records[pred_id]
        if a["family"] != b["family"]:
            return "skeleton_confusion"
        if int(a["dot_count"]) != int(b["dot_count"]):
            return "dot_count_confusion"
        if a["dot_position"] != b["dot_position"]:
            return "dot_position_confusion"
        return "same_structure_confusion"

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(list(self.records))

    def to_csv(self, path: str | Path) -> None:
        self.to_frame().to_csv(path, index=False)


def default_metadata() -> GlyphMetadata:
    """The 28-class metadata used for AHCD and Hijja2 (alphabetical order)."""
    return GlyphMetadata.from_records(
        {"id": i, "name": n, "glyph": g, "family": f, "dot_count": c, "dot_position": p}
        for i, n, g, f, c, p in _DEFAULT
    )


def check_labels(y: Sequence[int], metadata: GlyphMetadata, what: str = "labels") -> np.ndarray:
    """Return labels as int64 and raise if any lies outside the metadata."""
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"{what} must be one-dimensional; got shape {y.shape}")
    if not np.issubdtype(y.dtype, np.integer):
        if not np.all(np.equal(np.mod(y, 1), 0)):
            raise ValueError(f"{what} must be integer class ids")
    y = y.astype(np.int64)
    bad = (y < 0) | (y >= metadata.num_classes)
    if bad.any():
        raise ValueError(f"{what} contain ids outside 0..{metadata.num_classes - 1}: "
                         f"{sorted(set(y[bad].tolist()))[:10]}")
    return y
