"""Recognition, calibration and structural metrics (NumPy only, vectorised).

Metric definitions follow scikit-learn's defaults so that values agree with
``accuracy_score``, ``f1_score(average="macro")`` and
``balanced_accuracy_score`` (verified in the unit tests), but the confusion-
matrix formulation allows thousands of bootstrap replicates in seconds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metadata import GlyphMetadata

HEADLINE = ("accuracy", "macro_f1", "balanced_accuracy")
RELATIONS = ("skeleton_confusion", "dot_count_confusion", "dot_position_confusion",
             "same_structure_confusion")


# ------------------------------------------------------------ confusion form
def confusion(y: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(np.asarray(y) * k + np.asarray(pred), minlength=k * k).reshape(k, k)


def metrics_from_confusion(cm: np.ndarray) -> dict:
    """accuracy, macro-F1 and balanced accuracy with scikit-learn semantics.

    macro-F1 averages over classes present in y_true or y_pred (zero_division=0);
    balanced accuracy averages recall over classes present in y_true.
    """
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    support = cm.sum(1)
    predicted = cm.sum(0)
    n = cm.sum()
    present = (support + predicted) > 0
    denom = support + predicted
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    in_true = support > 0
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=in_true)
    return {"accuracy": float(tp.sum() / n) if n else float("nan"),
            "macro_f1": float(f1[present].mean()) if present.any() else float("nan"),
            "balanced_accuracy": float(recall[in_true].mean()) if in_true.any() else float("nan")}


def _batched_confusions(y, pred, k, idx):
    """Confusion matrices for many resamples at once: idx has shape (R, n)."""
    codes = (y * k + pred)[idx]                              # (R, n)
    offs = (np.arange(idx.shape[0]) * (k * k))[:, None]
    flat = np.bincount((codes + offs).ravel(), minlength=idx.shape[0] * k * k)
    return flat.reshape(idx.shape[0], k, k)


def _metrics_batch(cms: np.ndarray) -> dict:
    cms = cms.astype(np.float64)
    tp = np.diagonal(cms, axis1=1, axis2=2)
    support = cms.sum(2)
    predicted = cms.sum(1)
    n = cms.sum((1, 2))
    denom = support + predicted
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    present = denom > 0
    in_true = support > 0
    rec = np.divide(tp, support, out=np.zeros_like(tp), where=in_true)
    return {"accuracy": tp.sum(1) / n,
            "macro_f1": (f1 * present).sum(1) / np.maximum(present.sum(1), 1),
            "balanced_accuracy": (rec * in_true).sum(1) / np.maximum(in_true.sum(1), 1)}


# ---------------------------------------------------------------- calibration
def log_loss(y, probs, eps: float = 1e-15) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    p = p / p.sum(1, keepdims=True)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def brier(y, probs) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    oh = np.zeros_like(probs)
    oh[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def calibration_bins(y, probs, n_bins: int = 15) -> pd.DataFrame:
    probs = np.asarray(probs)
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        rows.append({"bin": i, "lower": edges[i], "upper": edges[i + 1], "n": int(m.sum()),
                     "mean_confidence": float(conf[m].mean()) if m.any() else np.nan,
                     "accuracy": float(correct[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def ece(y, probs, n_bins: int = 15) -> float:
    b = calibration_bins(y, probs, n_bins)
    n = b["n"].sum()
    b = b[b["n"] > 0]
    return float((b["n"] / n * (b["accuracy"] - b["mean_confidence"]).abs()).sum())


def normalized_entropy(probs) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1) / np.log(p.shape[1])


def metric_bundle(y, probs, n_bins: int = 15) -> dict:
    y = np.asarray(y, dtype=np.int64)
    probs = np.asarray(probs)
    k = probs.shape[1]
    out = metrics_from_confusion(confusion(y, probs.argmax(1), k))
    out.update({"log_loss": log_loss(y, probs), "brier": brier(y, probs),
                f"ece_{n_bins}": ece(y, probs, n_bins),
                "mean_normalized_entropy": float(normalized_entropy(probs).mean()),
                "n": int(len(y)), "errors": int((probs.argmax(1) != y).sum())})
    return out


# ------------------------------------------------------------------ bootstrap
def bootstrap_ci(y, pred, k: int, reps: int = 5000, seed: int = 0, alpha: float = 0.05,
                 batch: int = 250) -> pd.DataFrame:
    """Percentile image-level bootstrap intervals for the headline metrics."""
    y = np.asarray(y, dtype=np.int64); pred = np.asarray(pred, dtype=np.int64)
    rng = np.random.default_rng(seed)
    n = len(y)
    acc = {m: [] for m in HEADLINE}
    for start in range(0, reps, batch):
        r = min(batch, reps - start)
        vals = _metrics_batch(_batched_confusions(y, pred, k, rng.integers(0, n, (r, n))))
        for m in HEADLINE:
            acc[m].append(vals[m])
    point = metrics_from_confusion(confusion(y, pred, k))
    rows = []
    for m in HEADLINE:
        v = np.concatenate(acc[m])
        rows.append({"metric": m, "estimate": point[m],
                     "ci_low": float(np.quantile(v, alpha / 2)),
                     "ci_high": float(np.quantile(v, 1 - alpha / 2)),
                     "bootstrap_reps": reps, "resampling_unit": "image", "seed": seed})
    return pd.DataFrame(rows)


# ------------------------------------------------------------- structural view
def confusion_pairs(y, pred, metadata: GlyphMetadata) -> pd.DataFrame:
    cm = confusion(np.asarray(y), np.asarray(pred), metadata.num_classes)
    names = metadata.names
    rows = [{"true_id": i, "pred_id": j, "true": names[i], "pred": names[j], "count": int(cm[i, j]),
             "relation": metadata.relation(i, j)}
            for i in range(cm.shape[0]) for j in range(cm.shape[1]) if i != j and cm[i, j] > 0]
    df = pd.DataFrame(rows, columns=["true_id", "pred_id", "true", "pred", "count", "relation"])
    return df.sort_values(["count", "true_id", "pred_id"], ascending=[False, True, True],
                          ignore_index=True)


def structural_summary(y, pred, metadata: GlyphMetadata) -> pd.DataFrame:
    """Error-only shares of the four structural relations plus same-family fraction."""
    pairs = confusion_pairs(y, pred, metadata)
    total = int(pairs["count"].sum())
    rows = []
    for r in RELATIONS:
        c = int(pairs.loc[pairs.relation == r, "count"].sum())
        rows.append({"relation": r, "count": c, "share_of_errors": c / total if total else np.nan})
    same = total - rows[0]["count"]
    rows.append({"relation": "within_family_total", "count": same,
                 "share_of_errors": same / total if total else np.nan})
    rows.append({"relation": "all_errors", "count": total, "share_of_errors": 1.0 if total else np.nan})
    return pd.DataFrame(rows)


def per_class_report(y, pred, metadata: GlyphMetadata) -> pd.DataFrame:
    k = metadata.num_classes
    cm = confusion(np.asarray(y), np.asarray(pred), k).astype(float)
    tp, sup, prd = np.diag(cm), cm.sum(1), cm.sum(0)
    prec = np.divide(tp, prd, out=np.zeros_like(tp), where=prd > 0)
    rec = np.divide(tp, sup, out=np.zeros_like(tp), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    md = metadata.to_frame()
    return pd.DataFrame({"id": md["id"], "name": md["name"], "family": md["family"],
                         "dot_count": md["dot_count"], "dot_position": md["dot_position"],
                         "support": sup.astype(int), "precision": prec, "recall": rec, "f1": f1})


# ------------------------------------------------------------- gate summaries
def gate_summary(y, probs, gate, entropy) -> pd.DataFrame:
    """Descriptive gate statistics by correctness and entropy quartile."""
    from scipy.stats import spearmanr
    y = np.asarray(y); pred = np.asarray(probs).argmax(1)
    gate = np.asarray(gate).reshape(-1); entropy = np.asarray(entropy).reshape(-1)
    rho, p = spearmanr(entropy, gate) if np.ptp(gate) > 0 else (np.nan, np.nan)
    groups = [("all", np.ones_like(y, dtype=bool)), ("correct", pred == y),
              ("incorrect", pred != y),
              ("low_entropy_q1", entropy <= np.quantile(entropy, .25)),
              ("high_entropy_q4", entropy >= np.quantile(entropy, .75))]
    rows = []
    for g, m in groups:
        rows.append({"group": g, "n": int(m.sum()),
                     "mean_gate": float(gate[m].mean()) if m.any() else np.nan,
                     "sd_gate": float(gate[m].std()) if m.any() else np.nan,
                     "mean_entropy": float(entropy[m].mean()) if m.any() else np.nan,
                     "accuracy": float((pred[m] == y[m]).mean()) if m.any() else np.nan,
                     "spearman_entropy_gate": float(rho), "spearman_p": float(p)})
    return pd.DataFrame(rows)


def seed_summary(per_seed: pd.DataFrame, metrics=HEADLINE, by=("dataset",)) -> pd.DataFrame:
    """mean +/- sample SD across seeds; n is reported explicitly."""
    agg = {}
    for m in metrics:
        agg[f"{m}_mean"] = (m, "mean")
        agg[f"{m}_sd"] = (m, "std")
    out = per_seed.groupby(list(by)).agg(n_seeds=(metrics[0], "count"), **agg).reset_index()
    return out
