"""Paired statistical comparisons of two prediction sets on the same examples."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, wilcoxon

from .metrics import HEADLINE, _batched_confusions, _metrics_batch, confusion, metrics_from_confusion


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray, exact: bool | None = None) -> dict:
    """McNemar test on paired correctness.  Exact binomial when discordant < 25."""
    a = np.asarray(correct_a, bool); b = np.asarray(correct_b, bool)
    n01 = int(np.sum(a & ~b))   # a right, b wrong
    n10 = int(np.sum(~a & b))   # a wrong, b right
    disc = n01 + n10
    if exact is None:
        exact = disc < 25
    if disc == 0:
        p = 1.0
    elif exact:
        p = float(binomtest(min(n01, n10), disc, 0.5).pvalue)
    else:
        stat = (abs(n01 - n10) - 1) ** 2 / disc
        p = float(chi2.sf(stat, 1))
    return {"a_correct_b_wrong": n01, "a_wrong_b_correct": n10, "discordant": disc,
            "exact": bool(exact), "p_value": p}


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_bootstrap(y, pred_a, pred_b, k: int, reps: int = 10000, seed: int = 0,
                     alpha: float = 0.05, batch: int = 250) -> pd.DataFrame:
    """Percentile CI of metric(a) - metric(b) under shared image resampling."""
    y = np.asarray(y, np.int64); pa = np.asarray(pred_a, np.int64); pb = np.asarray(pred_b, np.int64)
    rng = np.random.default_rng(seed)
    n = len(y)
    d = {m: [] for m in HEADLINE}
    for start in range(0, reps, batch):
        r = min(batch, reps - start)
        idx = rng.integers(0, n, (r, n))
        ma = _metrics_batch(_batched_confusions(y, pa, k, idx))
        mb = _metrics_batch(_batched_confusions(y, pb, k, idx))
        for m in HEADLINE:
            d[m].append(ma[m] - mb[m])
    A = metrics_from_confusion(confusion(y, pa, k)); B = metrics_from_confusion(confusion(y, pb, k))
    rows = []
    for m in HEADLINE:
        v = np.concatenate(d[m])
        rows.append({"metric": m, "a": A[m], "b": B[m], "delta_a_minus_b": A[m] - B[m],
                     "bootstrap_mean_delta": float(v.mean()),
                     "ci_low": float(np.quantile(v, alpha / 2)),
                     "ci_high": float(np.quantile(v, 1 - alpha / 2)),
                     "bootstrap_reps": reps, "resampling_unit": "image"})
    return pd.DataFrame(rows)


def paired_seed_contrasts(df: pd.DataFrame, reference: str, metric: str,
                          variant_col: str = "variant", seed_col: str = "seed") -> pd.DataFrame:
    """Descriptive reference-minus-variant deltas paired by seed (+ exact Wilcoxon).

    With 3-5 seeds the Wilcoxon test has very low power; a non-significant
    result is not evidence of equivalence.
    """
    piv = df.pivot_table(index=seed_col, columns=variant_col, values=metric)
    if reference not in piv.columns:
        return pd.DataFrame()
    rows = []
    for v in piv.columns:
        if v == reference:
            continue
        d = (piv[reference] - piv[v]).dropna().to_numpy()
        p = np.nan
        if len(d) >= 2 and np.any(d != 0):
            try:
                p = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
            except ValueError:
                p = np.nan
        rows.append({"metric": metric, "contrast": f"{reference}_minus_{v}", "n_seeds": len(d),
                     "mean_delta": float(d.mean()) if len(d) else np.nan,
                     "sd_delta": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
                     "n_positive": int((d > 0).sum()), "wilcoxon_p_descriptive": p,
                     "seed_deltas": ",".join(f"{x:.6f}" for x in d)})
    return pd.DataFrame(rows)
