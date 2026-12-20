"""Development splits, exact-duplicate control, membership audit and split caches.

Protocol
--------
The official training set is divided (stratified) into ``train``, ``fit_val``
(epoch selection) and ``diag`` (post-selection diagnostics).  The official
``test`` partition is never modified.  Exact duplicates are then removed from
development partitions with priority ``test > diag > fit_val > train``: an
image already present in a higher-priority partition, or earlier in the same
partition, is dropped.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split

PARTS = ("train", "fit_val", "diag", "test")
DEV_PRIORITY = ("diag", "fit_val", "train")   # processed after test


def image_hashes(X: np.ndarray) -> list[str]:
    X = np.ascontiguousarray(X)
    return [hashlib.sha256(x.tobytes()).hexdigest() for x in X]


def split_dataset(X_train, y_train, X_test, y_test, seed: int = 42,
                  fit_val_frac: float = 0.10, diag_frac: float = 0.10) -> dict:
    hold = fit_val_frac + diag_frac
    X_tr, X_h, y_tr, y_h = train_test_split(X_train, y_train, test_size=hold,
                                            random_state=seed, stratify=y_train)
    X_f, X_d, y_f, y_d = train_test_split(X_h, y_h, test_size=diag_frac / hold,
                                          random_state=seed + 1, stratify=y_h)
    return {"X_train": X_tr, "y_train": y_tr, "X_fit_val": X_f, "y_fit_val": y_f,
            "X_diag": X_d, "y_diag": y_d, "X_test": X_test, "y_test": y_test}


def reconstruct_split_independently(X_train, y_train, X_test, seed: int = 42,
                                    fit_val_frac: float = 0.10, diag_frac: float = 0.10) -> dict:
    """Index-based re-implementation used to verify :func:`split_dataset`."""
    hold = fit_val_frac + diag_frac
    s1 = StratifiedShuffleSplit(n_splits=1, test_size=hold, random_state=seed)
    i_tr, i_h = next(s1.split(np.zeros(len(y_train)), y_train))
    s2 = StratifiedShuffleSplit(n_splits=1, test_size=diag_frac / hold, random_state=seed + 1)
    i_f, i_d = next(s2.split(np.zeros(len(i_h)), y_train[i_h]))
    return {"train": X_train[i_tr], "fit_val": X_train[i_h[i_f]],
            "diag": X_train[i_h[i_d]], "test": X_test}


def duplicate_audit(s: Mapping) -> tuple[pd.DataFrame, int]:
    """Pairwise exact-hash intersections and number of cross-label hash conflicts."""
    hs = {k: image_hashes(s["X_" + k]) for k in PARTS}
    sets = {k: set(v) for k, v in hs.items()}
    rows = [{"split_a": a, "split_b": b, "exact_hash_intersection": len(sets[a] & sets[b])}
            for i, a in enumerate(PARTS) for b in PARTS[i + 1:]]
    labels: dict[str, set] = {}
    for k in PARTS:
        for h, y in zip(hs[k], s["y_" + k]):
            labels.setdefault(h, set()).add(int(y))
    conflicts = sum(len(v) > 1 for v in labels.values())
    return pd.DataFrame(rows), conflicts


def remove_development_duplicates(s: Mapping) -> dict:
    """Drop development duplicates; the official test partition is returned unchanged."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in s.items()}
    seen = set(image_hashes(out["X_test"]))
    for part in DEV_PRIORITY:
        hs = image_hashes(out["X_" + part])
        keep = np.zeros(len(hs), dtype=bool)
        cur: set = set()
        for i, h in enumerate(hs):
            if h not in seen and h not in cur:
                keep[i] = True
                cur.add(h)
        out["X_" + part] = out["X_" + part][keep]
        out["y_" + part] = out["y_" + part][keep]
        seen |= cur
    return out


def membership_table(name: str, s: Mapping) -> pd.DataFrame:
    rows = []
    for part in PARTS:
        for i, (h, y) in enumerate(zip(image_hashes(s["X_" + part]), s["y_" + part])):
            rows.append({"dataset": name, "partition": part, "row_in_partition": i,
                         "label": int(y), "sha256_image": h})
    return pd.DataFrame(rows)


def within_partition_duplicates(membership: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, part), q in membership.groupby(["dataset", "partition"], sort=False):
        c = q["sha256_image"].value_counts()
        rows.append({"dataset": ds, "partition": part, "n_samples": len(q),
                     "n_unique_exact_images": int(c.size),
                     "n_repeated_hash_groups": int((c > 1).sum()),
                     "n_excess_duplicate_rows": int((c - 1).clip(lower=0).sum())})
    return pd.DataFrame(rows)


def split_fingerprints(membership: pd.DataFrame) -> dict:
    """Order-independent SHA-256 fingerprint of each partition's membership."""
    out = {}
    for (ds, part), q in membership.groupby(["dataset", "partition"], sort=False):
        payload = "\n".join(sorted(q["sha256_image"])).encode()
        out[f"{ds}:{part}"] = hashlib.sha256(payload).hexdigest()
    return out


def prepare_splits(name: str, X_train, y_train, X_test, y_test, seed: int = 42,
                   fit_val_frac: float = 0.10, diag_frac: float = 0.10,
                   num_classes: int = 28) -> tuple[dict, dict]:
    """Full protocol: split, verify reconstruction, de-duplicate, audit.

    Returns ``(clean_split, audit)`` where *audit* holds DataFrames and counts.
    """
    raw = split_dataset(X_train, y_train, X_test, y_test, seed, fit_val_frac, diag_frac)
    rec = reconstruct_split_independently(X_train, y_train, X_test, seed, fit_val_frac, diag_frac)
    recon = []
    for p in PARTS:
        a, b = sorted(image_hashes(rec[p])), sorted(image_hashes(raw["X_" + p]))
        recon.append({"dataset": name, "partition": p, "same_membership": a == b,
                      "n_reconstructed": len(a), "n_original": len(b)})
    recon = pd.DataFrame(recon)
    if not recon["same_membership"].all():
        raise AssertionError(f"{name}: split reconstruction mismatch")
    before, conf_before = duplicate_audit(raw)
    clean = remove_development_duplicates(raw)
    after, conf_after = duplicate_audit(clean)
    if not np.array_equal(clean["X_test"], X_test) or not np.array_equal(clean["y_test"], y_test):
        raise AssertionError("Official test partition was modified")
    for p in PARTS:
        if not set(np.unique(clean["y_" + p])) <= set(range(num_classes)):
            raise AssertionError(f"{name}:{p} labels outside class space")
    missing = sorted(set(range(num_classes)) - set(np.unique(clean["y_test"]).tolist()))
    counts = {"dataset": name, **{p: int(len(clean["y_" + p])) for p in PARTS},
              "removed_train": int(len(raw["y_train"]) - len(clean["y_train"])),
              "removed_fit_val": int(len(raw["y_fit_val"]) - len(clean["y_fit_val"])),
              "removed_diag": int(len(raw["y_diag"]) - len(clean["y_diag"])),
              "cross_label_hash_conflicts_before": conf_before,
              "cross_label_hash_conflicts_after": conf_after,
              "test_classes_missing": ",".join(map(str, missing))}
    before.insert(0, "stage", "before"); after.insert(0, "stage", "after")
    before.insert(0, "dataset", name); after.insert(0, "dataset", name)
    audit = {"counts": counts, "intersections": pd.concat([before, after], ignore_index=True),
             "reconstruction": recon}
    return clean, audit


# ------------------------------------------------------------------ caching
def save_split(path: str | Path, split: Mapping, meta: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in split.items()},
                        _meta=np.array(json.dumps(meta or {})))


def load_split(path: str | Path) -> dict:
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in z.files if k != "_meta"}
    for p in PARTS:
        if "X_" + p not in out or "y_" + p not in out:
            raise KeyError(f"{path} lacks partition {p}")
    return out
