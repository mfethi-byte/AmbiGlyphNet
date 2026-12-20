"""Dataset acquisition with strict file resolution and provenance hashing.

Images are kept as ``uint8`` arrays of shape ``(N, 32, 32, 1)`` throughout the
core package; conversion to ``float32`` in ``[0, 1]`` happens only at the model
input (:func:`to_float`).  This makes exact-duplicate hashing independent of
floating-point representation and keeps split caches small.

Sources are resolved in this order:

1. a pre-extracted copy under one of ``search_roots`` (e.g. an attached Kaggle
   dataset under ``/kaggle/input``), so that internet access is optional;
2. a previously downloaded archive under ``raw_root``;
3. download from the public repository.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

SOURCES = {
    "AHCD": {
        "url": ("https://github.com/mloey/Arabic-Handwritten-Characters-Dataset/"
                "raw/master/Arabic%20Handwritten%20Characters%20Dataset%20CSV.zip"),
        "files": {"x_train": ["train", "images"], "y_train": ["train", "label"],
                  "x_test": ["test", "images"], "y_test": ["test", "label"]},
        "transpose": True,   # AHCD CSV rows are stored column-major
    },
    "Hijja2": {
        "url": "https://github.com/israksu/Hijja2/raw/master/CSV.zip",
        "files": {"x_train": ["x_train"], "y_train": ["y_train"],
                  "x_test": ["x_test"], "y_test": ["y_test"]},
        "transpose": False,
    },
}

DEFAULT_SEARCH_ROOTS = ("/kaggle/input",)


@dataclass
class DatasetArrays:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    info: dict = field(default_factory=dict)


# --------------------------------------------------------------------- hashing
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def to_float(X: np.ndarray) -> np.ndarray:
    """uint8 images -> float32 in [0, 1] (identity for float input)."""
    if X.dtype == np.uint8:
        return X.astype(np.float32) / np.float32(255.0)
    return X.astype(np.float32, copy=False)


# ----------------------------------------------------------- file resolution
def _is_real_csv(path: Path) -> bool:
    name = path.name
    return (name.lower().endswith(".csv") and not name.startswith(".")
            and "__MACOSX" not in path.parts)


def find_csv(root: str | Path, tokens: Sequence[str]) -> Path:
    """Return the unique real CSV under *root* whose name contains all *tokens*.

    macOS archive metadata (``__MACOSX/``, ``._*.csv``) is ignored.  Zero or
    several matches raise, so a source file is never selected silently.
    """
    root = Path(root)
    hits = []
    for r, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d != "__MACOSX" and not d.startswith(".")]
        for f in files:
            p = Path(r) / f
            if _is_real_csv(p) and all(t.lower() in f.lower() for t in tokens):
                hits.append(p)
    if not hits:
        raise FileNotFoundError(f"No CSV matching {list(tokens)} under {root}")
    if len(hits) > 1:
        raise RuntimeError(f"Ambiguous CSV for {list(tokens)}: {[str(h) for h in hits]}")
    return hits[0]


def _dir_has_all(root: Path, files: dict) -> bool:
    try:
        for tokens in files.values():
            find_csv(root, tokens)
        return True
    except (FileNotFoundError, RuntimeError):
        return False


def _walk_dirs(root: str | Path, max_depth: int = 6):
    """Directories under *root* (root first), breadth-first, at most *max_depth* levels deep."""
    root = Path(root)
    if not root.exists():
        return
    level = [root]
    for _ in range(max_depth + 1):
        nxt = []
        for d in level:
            yield d
            try:
                nxt.extend(sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith(".")
                                  and p.name != "__MACOSX"))
            except OSError:
                pass
        level = nxt


def resolve_source(name: str, raw_root: str | Path,
                   search_roots: Sequence[str | Path] = DEFAULT_SEARCH_ROOTS,
                   allow_download: bool = True, retries: int = 3) -> Path:
    """Locate (or download and extract) the directory holding a dataset's CSVs."""
    spec = SOURCES[name]
    for sr in search_roots:
        for d in _walk_dirs(sr, max_depth=6):
            if _dir_has_all(d, spec["files"]):
                return d
    target = Path(raw_root) / name.lower()
    target.mkdir(parents=True, exist_ok=True)
    if _dir_has_all(target, spec["files"]):
        return target
    archive = target / "archive.zip"
    if not archive.exists():
        if not allow_download:
            raise FileNotFoundError(
                f"{name} not found under {list(search_roots)} or {target}, and download is disabled. "
                "Attach the dataset as a Kaggle input or enable internet.")
        last = None
        for attempt in range(retries):
            try:
                urlretrieve(spec["url"], archive)
                break
            except Exception as exc:  # network errors vary by platform
                last = exc
                if archive.exists():
                    archive.unlink()
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"Download of {name} failed after {retries} attempts: {last}")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)
    return target


# ---------------------------------------------------------------- CSV decode
def read_numeric_csv(path: str | Path) -> np.ndarray:
    """Read a numeric CSV, tolerating an optional header row and index column."""
    probe = pd.read_csv(path, header=None, nrows=2, dtype=str, keep_default_na=False)
    first = probe.iloc[0].tolist()
    try:
        vals = np.array([float(v) for v in first])
        # pandas-style header "0,1,...,K-1" (or with an empty index cell, caught above)
        header = 0 if (len(vals) > 2 and np.array_equal(vals, np.arange(len(vals)))) else None
    except ValueError:            # empty or non-numeric cell -> header row
        header = 0
    arr = pd.read_csv(path, header=header, low_memory=False).to_numpy(dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def decode_images(arr: np.ndarray, transpose: bool) -> np.ndarray:
    """Pixel rows -> uint8 images (N, S, S, 1).  Drops a leading index column."""
    n_cols = arr.shape[1]
    side = int(round(math.sqrt(n_cols)))
    if side * side != n_cols:
        side2 = int(round(math.sqrt(n_cols - 1)))
        if side2 * side2 == n_cols - 1 and np.array_equal(arr[:, 0], np.arange(len(arr))):
            arr = arr[:, 1:]
            side = side2
        else:
            raise ValueError(f"Pixel rows have {n_cols} columns, not a square image")
    if arr.max() <= 1.0 + 1e-9:
        arr = arr * 255.0
    if arr.min() < -1e-6 or arr.max() > 255 + 1e-6:
        raise ValueError("Pixel values outside [0, 255]")
    X = np.rint(arr).astype(np.uint8).reshape(-1, side, side, 1)
    if transpose:
        X = np.ascontiguousarray(np.transpose(X, (0, 2, 1, 3)))
    return X


def decode_labels(arr: np.ndarray, num_classes: int, what: str) -> tuple[np.ndarray, dict]:
    """Convert raw labels to 0-based ids; detect 0- vs 1-based encoding explicitly."""
    raw = arr.reshape(-1)
    if not np.all(np.equal(np.mod(raw, 1), 0)):
        raise ValueError(f"{what}: non-integer labels")
    raw = raw.astype(np.int64)
    lo = int(raw.min())
    if lo == 1:
        offset = 1
    elif lo == 0:
        offset = 0
    else:
        raise ValueError(f"{what}: unexpected minimum label {lo}")
    y = raw - offset
    info = {"raw_label_values": sorted(np.unique(raw).tolist()), "label_offset": offset,
            "excluded_outside_class_space": int(((y < 0) | (y >= num_classes)).sum())}
    return y, info


def load_dataset(name: str, raw_root: str | Path, num_classes: int = 28,
                 search_roots: Sequence[str | Path] = DEFAULT_SEARCH_ROOTS,
                 allow_download: bool = True, img_size: int = 32) -> DatasetArrays:
    """Load AHCD, Hijja2 or HMBD into uint8 arrays restricted to ``num_classes`` letters."""
    if name == "HMBD":
        return load_hmbd(raw_root, num_classes, search_roots, allow_download, img_size)
    spec = SOURCES[name]
    root = resolve_source(name, raw_root, search_roots, allow_download)
    paths = {k: find_csv(root, v) for k, v in spec["files"].items()}
    info = {"dataset": name, "source_dir": str(root), "url": spec["url"],
            "files": {k: {"path": str(p), "sha256": sha256_file(p),
                          "size_bytes": p.stat().st_size} for k, p in paths.items()}}
    out = {}
    for part in ("train", "test"):
        X = decode_images(read_numeric_csv(paths[f"x_{part}"]), spec["transpose"])
        y, linfo = decode_labels(read_numeric_csv(paths[f"y_{part}"]), num_classes, f"{name} {part}")
        if len(X) != len(y):
            raise ValueError(f"{name} {part}: {len(X)} images but {len(y)} labels")
        if X.shape[1] != img_size:
            raise ValueError(f"{name}: images are {X.shape[1]}px; expected {img_size}px. "
                             "Resize explicitly before use.")
        keep = (y >= 0) & (y < num_classes)
        out[part] = (X[keep], y[keep])
        info[f"{part}_labels"] = linfo
        info[f"{part}_n_raw"] = int(len(y))
        info[f"{part}_n_kept"] = int(keep.sum())
    return DatasetArrays(name, out["train"][0], out["train"][1], out["test"][0], out["test"][1], info)


def write_source_manifest(datasets: Sequence[DatasetArrays], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({d.name: d.info for d in datasets}, f, indent=2)


# ======================================================================= HMBD
# HMBD v1 isolated-letter subset, mapped to the same 28-class metadata.
HMBD_GITHUB_URL = "https://github.com/HossamBalaha/HMBD-v1.git"
HMBD_KAGGLE_SLUG = "hossammbalaha/hmbd-v1-arabic-handwritten-characters-dataset"
HMBD_FOLDERS = {
    0: "Alf_Isolated", 1: "Baa_Isolated", 2: "Taa_Isolated", 3: "Thaa_Isolated",
    4: "Gem_Isolated", 5: "Haa_Isolated", 6: "Khaa_Isolated", 7: "Dal_Isolated",
    8: "Zal_Isolated", 9: "Raa_Isolated", 10: "Zin_Isolated", 11: "Sin_Isolated",
    12: "Shen_Isolated", 13: "Saad_Isolated", 14: "Daad_Isolated", 15: "Tah_Isolated",
    16: "Zah_Isolated", 17: "Ain_Isolated", 18: "Gen_Isolated", 19: "Faa_Isolated",
    20: "Qaf_Isolated", 21: "Kaf_Isolated", 22: "Lam_Isolated", 23: "Mem_Isolated",
    24: "Non_Isolated", 25: "Ha_Isolated", 26: "Waw_Isolated", 27: "Yaa_Dot_Isolated",
}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def find_hmbd_root(base: str | Path) -> Path | None:
    """Parent directory containing all 28 ``*_Isolated`` folders, or None."""
    base = Path(base)
    if not base.exists():
        return None
    expected = set(HMBD_FOLDERS.values())
    parents: dict = {}
    for p in base.rglob("*_Isolated"):
        if p.is_dir() and p.name in expected:
            parents.setdefault(p.parent.resolve(), set()).add(p.name)
    if not parents:
        return None
    parent, found = max(parents.items(), key=lambda kv: len(kv[1]))
    return parent if expected <= found else None


def _clone_hmbd(target: Path) -> Path | None:
    import shutil
    import subprocess
    if find_hmbd_root(target) is not None:
        return find_hmbd_root(target)
    if target.exists():
        shutil.rmtree(target)
    proc = subprocess.run(["git", "clone", "--depth", "1", HMBD_GITHUB_URL, str(target)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        return None
    return find_hmbd_root(target)


def _git_commit(path: Path) -> str | None:
    import subprocess
    for d in [path, *path.parents]:
        if (d / ".git").exists():
            r = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, text=True)
            return r.stdout.strip() or None
    return None


def _decode_gray(path: Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        im.load()
        return np.asarray(im.convert("L"), dtype=np.uint8)


def _preprocess32(arr: np.ndarray, img_size: int) -> np.ndarray:
    """HMBD preprocessing: LANCZOS resize to the target size, dark background."""
    from PIL import Image
    x = np.asarray(Image.fromarray(arr).resize((img_size, img_size), Image.Resampling.LANCZOS),
                   dtype=np.float32) / 255.0
    if x.mean() > 0.5:
        x = 1.0 - x
    return np.rint(x * 255.0).astype(np.uint8)


def audit_hmbd_folder(root: Path) -> pd.DataFrame:
    """Decode every candidate file; record failures (e.g. 22-byte '429: Too Many Requests')."""
    rows = []
    for cid, folder in HMBD_FOLDERS.items():
        for p in sorted(q for q in (root / folder).rglob("*")
                        if q.is_file() and q.suffix.lower() in IMAGE_SUFFIXES):
            rec = {"class_id": cid, "folder": folder, "path": str(p),
                   "file_size": p.stat().st_size, "decodable": False, "pixel_sha256": "", "error": ""}
            try:
                arr = _decode_gray(p)
                if arr.size == 0:
                    raise ValueError("empty image")
                h = hashlib.sha256()
                h.update(np.asarray(arr.shape, dtype=np.int32).tobytes())
                h.update(np.ascontiguousarray(arr).tobytes())
                rec.update(decodable=True, pixel_sha256=h.hexdigest())
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {exc}"[:200]
                rec["prefix_text"] = p.read_bytes()[:40].decode("utf-8", "replace")
            rows.append(rec)
    return pd.DataFrame(rows)


def load_hmbd(raw_root: str | Path, num_classes: int = 28,
              search_roots: Sequence[str | Path] = DEFAULT_SEARCH_ROOTS,
              allow_download: bool = True, img_size: int = 32,
              split_seed: int = 42) -> DatasetArrays:
    """HMBD v1 isolated letters with a fixed, reproducible protocol.

    Source preference: the original GitHub repository (complete; the public Kaggle copy
    contains thousands of 22-byte HTTP-429 placeholder files), then an attached Kaggle
    copy, then ``kagglehub``.  Undecodable files, cross-class identical images and
    within-class duplicates are removed.  HMBD has no official test split, so the fixed
    70/15/15 stratified image-level split (seeds 42/43) is rebuilt and its 15 %
    test part is used as the held-out test set; the other 85 % is the training pool.
    """
    from sklearn.model_selection import train_test_split
    raw_root = Path(raw_root)
    root, source = None, None
    if allow_download:
        root = _clone_hmbd(raw_root / "HMBD-v1-github")
        source = "github" if root else None
    if root is None:
        for sr in search_roots:
            root = find_hmbd_root(sr)
            if root is not None:
                source = "kaggle_input"
                break
    if root is None and allow_download:
        try:
            import kagglehub
            root = find_hmbd_root(kagglehub.dataset_download(HMBD_KAGGLE_SLUG))
            source = "kagglehub" if root else None
        except Exception:
            root = None
    if root is None:
        raise FileNotFoundError("HMBD not found: enable Internet (GitHub clone) or attach "
                                f"the Kaggle dataset {HMBD_KAGGLE_SLUG}.")
    audit = audit_hmbd_folder(root)
    valid = audit[audit.decodable].copy()
    n_labels = valid.groupby("pixel_sha256")["class_id"].nunique()
    conflicts = set(n_labels[n_labels > 1].index)
    clean = valid[~valid.pixel_sha256.isin(conflicts)]
    n_before = len(clean)
    clean = clean.drop_duplicates(["class_id", "pixel_sha256"], keep="first").reset_index(drop=True)
    X = np.stack([_preprocess32(_decode_gray(Path(p)), img_size) for p in clean.path])[..., None]
    y = clean.class_id.to_numpy(np.int64)
    if len(np.unique(y)) != num_classes:
        raise ValueError("HMBD clean set does not contain all classes")
    idx = np.arange(len(y))
    i_tr, i_tmp = train_test_split(idx, test_size=0.30, random_state=split_seed, stratify=y)
    i_fit, i_te = train_test_split(i_tmp, test_size=0.50, random_state=split_seed + 1, stratify=y[i_tmp])
    i_pool = np.sort(np.concatenate([i_tr, i_fit]))
    per_class = audit.groupby("class_id").agg(candidate=("path", "size"),
                                              decodable=("decodable", "sum")).reset_index()
    info = {"dataset": "HMBD", "source": source, "source_dir": str(root),
            "github_url": HMBD_GITHUB_URL, "git_commit": _git_commit(root) if source == "github" else None,
            "candidate_files": int(len(audit)), "undecodable_files": int((~audit.decodable).sum()),
            "undecodable_examples": audit.loc[~audit.decodable, "error"].value_counts().head(3).to_dict(),
            "cross_class_conflict_rows": int(valid.pixel_sha256.isin(conflicts).sum()),
            "within_class_duplicates_removed": int(n_before - len(clean)),
            "clean_images": int(len(clean)),
            "per_class": per_class.to_dict("records"),
            "test_protocol": "fixed 70/15/15 stratified image-level split (seeds 42/43); "
                             "15% test held out, 85% training pool; not writer-disjoint",
            "train_labels": {"label_offset": 0, "excluded_outside_class_space": 0},
            "test_labels": {"label_offset": 0, "excluded_outside_class_space": 0},
            "train_n_raw": int(len(i_pool)), "train_n_kept": int(len(i_pool)),
            "test_n_raw": int(len(i_te)), "test_n_kept": int(len(i_te))}
    return DatasetArrays("HMBD", X[i_pool], y[i_pool], X[i_te], y[i_te], info)
