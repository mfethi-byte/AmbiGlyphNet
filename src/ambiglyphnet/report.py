"""Standardised, machine-readable evaluation reports.

``evaluate_predictions`` writes:

====================== =======================================================
summary.json           counts, headline metrics, calibration, structural shares
metrics.csv            one-row metric bundle
bootstrap_ci.csv       image-bootstrap percentile intervals (headline metrics)
per_class.csv          precision / recall / F1 / support with class metadata
confusion_pairs.csv    ranked off-diagonal pairs with structural relation
structural_summary.csv error-only shares of skeleton/count/position relations
calibration_bins.csv   reliability-diagram table
gate_summary.csv       only when gate and entropy are present
====================== =======================================================

``compare_predictions`` writes paired McNemar and paired-bootstrap results.
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .io import PredictionSet
from .metadata import GlyphMetadata, default_metadata
from .metrics import (bootstrap_ci, calibration_bins, confusion_pairs, gate_summary,
                      metric_bundle, per_class_report, structural_summary)
from .stats import mcnemar, paired_bootstrap


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def evaluate_predictions(pred: PredictionSet, output_dir: str | Path | None = None,
                         metadata: GlyphMetadata | None = None, bootstrap_reps: int = 5000,
                         seed: int = 20261107, n_bins: int = 15,
                         require_probabilities: bool = True) -> dict:
    """Compute the full report for one prediction set; optionally write it to disk."""
    md = metadata or default_metadata()
    pred.validate(md, require_probabilities=require_probabilities)
    y, p = pred.y_true, pred.probs
    yhat = p.argmax(1)
    bundle = metric_bundle(y, p, n_bins)
    out = {
        "metrics": pd.DataFrame([bundle]),
        "bootstrap_ci": bootstrap_ci(y, yhat, md.num_classes, bootstrap_reps, seed)
        if bootstrap_reps > 0 else pd.DataFrame(),
        "per_class": per_class_report(y, yhat, md),
        "confusion_pairs": confusion_pairs(y, yhat, md),
        "structural_summary": structural_summary(y, yhat, md),
        "calibration_bins": calibration_bins(y, p, n_bins),
    }
    if "gate" in pred.extras and "entropy" in pred.extras:
        out["gate_summary"] = gate_summary(y, p, pred.extras["gate"], pred.extras["entropy"])
    ss = out["structural_summary"].set_index("relation")
    summary = {
        "software": "ambiglyphnet", "version": __version__, "python": platform.python_version(),
        "input": pred.info, "n_samples": int(len(y)), "n_classes": md.num_classes,
        "metrics": bundle,
        "structural_counts": {r: int(ss.loc[r, "count"]) for r in ss.index},
        "structural_shares": {r: (None if pd.isna(ss.loc[r, "share_of_errors"])
                                  else float(ss.loc[r, "share_of_errors"])) for r in ss.index},
        "bootstrap": {"reps": bootstrap_reps, "seed": seed, "unit": "image"},
    }
    out["summary"] = summary
    if output_dir is not None:
        d = Path(output_dir); d.mkdir(parents=True, exist_ok=True)
        with open(d / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=_json_default)
        for k, v in out.items():
            if isinstance(v, pd.DataFrame) and len(v):
                v.to_csv(d / f"{k}.csv", index=False)
    return out


def compare_predictions(a: PredictionSet, b: PredictionSet, output_dir: str | Path | None = None,
                        metadata: GlyphMetadata | None = None, reps: int = 10000, seed: int = 0,
                        name_a: str = "a", name_b: str = "b") -> dict:
    """Paired comparison of two prediction sets evaluated on identical examples."""
    md = metadata or default_metadata()
    a.validate(md, require_probabilities=False); b.validate(md, require_probabilities=False)
    if not np.array_equal(a.y_true, b.y_true):
        raise ValueError("Prediction sets are not paired: y_true differs")
    y = a.y_true
    ca, cb = a.y_pred == y, b.y_pred == y
    mc = mcnemar(ca, cb)
    boot = paired_bootstrap(y, a.y_pred, b.y_pred, md.num_classes, reps, seed)
    boot.insert(0, "comparison", f"{name_a}_minus_{name_b}")
    res = {"mcnemar": {"comparison": f"{name_a}_vs_{name_b}", **mc},
           "paired_bootstrap": boot,
           "prediction_agreement": float(np.mean(a.y_pred == b.y_pred))}
    if output_dir is not None:
        d = Path(output_dir); d.mkdir(parents=True, exist_ok=True)
        boot.to_csv(d / "paired_bootstrap.csv", index=False)
        with open(d / "mcnemar.json", "w") as f:
            json.dump({**res["mcnemar"], "prediction_agreement": res["prediction_agreement"],
                       "reps": reps, "seed": seed}, f, indent=2, default=_json_default)
    return res
