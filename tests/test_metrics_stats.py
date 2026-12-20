import numpy as np
import pytest
from sklearn import metrics as skm

from ambiglyphnet import metrics as M
from ambiglyphnet import stats as S
from ambiglyphnet.metadata import default_metadata
from conftest import make_probs


def test_headline_metrics_equal_sklearn(rng):
    for trial in range(5):
        y = rng.integers(0, 28, 700)
        p = make_probs(rng, y, acc=0.6)
        pred = p.argmax(1)
        pred[:3] = 27  # class possibly absent from y_true
        got = M.metrics_from_confusion(M.confusion(y, pred, 28))
        assert got["accuracy"] == pytest.approx(skm.accuracy_score(y, pred))
        assert got["macro_f1"] == pytest.approx(skm.f1_score(y, pred, average="macro", zero_division=0))
        with np.errstate(all="ignore"):
            import warnings; warnings.simplefilter("ignore")
            assert got["balanced_accuracy"] == pytest.approx(skm.balanced_accuracy_score(y, pred))


def test_calibration_metrics(rng):
    y = rng.integers(0, 28, 500); p = make_probs(rng, y)
    assert M.log_loss(y, p) == pytest.approx(skm.log_loss(y, p, labels=list(range(28))), rel=1e-6)
    oh = np.eye(28)[y]
    assert M.brier(y, p) == pytest.approx(np.mean(np.sum((p - oh) ** 2, 1)))
    e = M.ece(y, p)
    assert 0 <= e <= 1
    ent = M.normalized_entropy(np.full((2, 28), 1 / 28))
    assert np.allclose(ent, 1.0)


def test_bootstrap_batched_matches_loop(rng):
    y = rng.integers(0, 28, 300); pred = np.where(rng.random(300) < .8, y, rng.integers(0, 28, 300))
    idx = np.random.default_rng(3).integers(0, 300, (7, 300))
    batch = M._metrics_batch(M._batched_confusions(y, pred, 28, idx))
    for r in range(7):
        ref = M.metrics_from_confusion(M.confusion(y[idx[r]], pred[idx[r]], 28))
        for m in M.HEADLINE:
            assert batch[m][r] == pytest.approx(ref[m])
    ci = M.bootstrap_ci(y, pred, 28, reps=400, seed=1)
    assert ((ci.ci_low <= ci.estimate) & (ci.estimate <= ci.ci_high)).all()


def test_structural_summary_known_pairs():
    md = default_metadata(); n = {x: i for i, x in enumerate(md.names)}
    y = np.array([n["teh"], n["thal"], n["jeem"], n["alef"]])
    pred = np.array([n["theh"], n["zain"], n["khah"], n["alef"]])
    s = M.structural_summary(y, pred, md).set_index("relation")
    assert s.loc["dot_count_confusion", "count"] == 1
    assert s.loc["skeleton_confusion", "count"] == 1
    assert s.loc["dot_position_confusion", "count"] == 1
    assert s.loc["all_errors", "count"] == 3
    assert s.loc["within_family_total", "share_of_errors"] == pytest.approx(2 / 3)


def test_mcnemar_and_holm():
    a = np.array([1] * 30 + [0] * 10 + [1] * 5, bool)
    b = np.array([1] * 30 + [1] * 10 + [0] * 5, bool)
    r = S.mcnemar(a, b)
    assert r["a_correct_b_wrong"] == 5 and r["a_wrong_b_correct"] == 10 and r["exact"]
    from scipy.stats import binomtest
    assert r["p_value"] == pytest.approx(binomtest(5, 15, .5).pvalue)
    adj = S.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    try:
        from statsmodels.stats.multitest import multipletests
        assert np.allclose(adj, multipletests([0.01, 0.04, 0.03], method="holm")[1])
    except ImportError:
        pass


def test_paired_bootstrap_identical_is_zero(rng):
    y = rng.integers(0, 28, 200); pred = y.copy(); pred[:20] = 0
    df = S.paired_bootstrap(y, pred, pred, 28, reps=200)
    assert np.allclose(df[["delta_a_minus_b", "ci_low", "ci_high"]].to_numpy(), 0)


def test_paired_seed_contrasts():
    import pandas as pd
    df = pd.DataFrame({"seed": [1, 2, 3] * 2, "variant": ["full"] * 3 + ["x"] * 3,
                       "acc": [.9, .91, .92, .89, .9, .9]})
    c = S.paired_seed_contrasts(df, "full", "acc")
    assert c.loc[0, "n_seeds"] == 3 and c.loc[0, "mean_delta"] == pytest.approx(0.01333333)
