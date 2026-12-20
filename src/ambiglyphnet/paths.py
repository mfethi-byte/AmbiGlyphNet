"""Locating and resuming result folders across separate Kaggle sessions."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Sequence

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
RESULTS_NAME = "ambiglyph_net_results"
MARKER = "run_manifest.json"


def default_working_dir() -> Path:
    return KAGGLE_WORKING if KAGGLE_WORKING.exists() else Path.cwd()


def locate_results(name: str = RESULTS_NAME, marker: str = MARKER,
                   roots: Sequence[Path] | None = None, required: bool = True) -> Path | None:
    """Find a results folder named *name* containing *marker* (working dir first)."""
    roots = list(roots) if roots is not None else [default_working_dir(), KAGGLE_INPUT, Path.cwd()]
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        direct = root / name
        if (direct / marker).exists():
            return direct
        for p in sorted(root.rglob(marker)):
            if p.parent.name == name:
                return p.parent
    if required:
        raise FileNotFoundError(
            f"Could not find '{name}/{marker}'. Run the core notebook first, or attach its "
            "output (File > Add input > Your notebooks) to this notebook.")
    return None


def resume_from_inputs(dest: Path, name: str | None = None,
                       roots: Sequence[Path] = (KAGGLE_INPUT,)) -> list[str]:
    """Copy files from a previous session's output (attached as input) into *dest*.

    Existing files in *dest* are never overwritten.  Returns copied relative paths.
    """
    name = name or Path(dest).name
    copied = []
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for src_dir in [p for p in root.rglob(name) if p.is_dir()]:
            if src_dir.resolve() == Path(dest).resolve():
                continue
            for f in src_dir.rglob("*"):
                if f.is_file():
                    rel = f.relative_to(src_dir)
                    tgt = Path(dest) / rel
                    if not tgt.exists():
                        tgt.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f, tgt)
                        copied.append(str(rel))
    return copied
