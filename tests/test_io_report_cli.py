import json

import numpy as np
import pytest

from ambiglyphnet import PredictionSet, compare_predictions, evaluate_predictions
from ambiglyphnet.cli import main
from ambiglyphnet.io import ensemble
from conftest import make_probs


def test_prediction_validation(rng):
    y = rng.integers(0, 28, 50); p = make_probs(rng, y)
    PredictionSet(y, p).validate()
    with pytest.raises(ValueError):
        PredictionSet(y, p[:, :27]).validate()
    with pytest.raises(ValueError):
        PredictionSet(y, p * 2).validate()
    PredictionSet(y, p * 2).validate(require_probabilities=False)
    with pytest.raises(ValueError):
        PredictionSet(y[:10], p)


def test_roundtrips(tmp_path, rng):
    y = rng.integers(0, 28, 60); p = make_probs(rng, y)
    s = PredictionSet(y, p, {"gate": rng.random(60)}, {"name": "x"})
    s.save_npz(tmp_path / "a.npz"); s.save_csv(tmp_path / "a.csv")
    a = PredictionSet.load_npz(tmp_path / "a.npz"); b = PredictionSet.load_csv(tmp_path / "a.csv")
    assert np.allclose(a.probs, p, atol=1e-6) and np.allclose(b.probs, p)
    assert "gate" in a.extras and a.info["name"] == "x"
    e = ensemble([a, b]); assert np.array_equal(e.y_true, y)


def test_report_files(tmp_path, rng):
    y = np.tile(np.arange(28), 10); p = make_probs(rng, y)
    s = PredictionSet(y, p, {"gate": rng.random(len(y)), "entropy": rng.random(len(y))})
    out = evaluate_predictions(s, tmp_path / "r", bootstrap_reps=200)
    for f in ["summary.json", "metrics.csv", "bootstrap_ci.csv", "per_class.csv",
              "confusion_pairs.csv", "structural_summary.csv", "calibration_bins.csv",
              "gate_summary.csv"]:
        assert (tmp_path / "r" / f).exists(), f
    summ = json.load(open(tmp_path / "r" / "summary.json"))
    assert summ["metrics"]["accuracy"] == pytest.approx(np.mean(p.argmax(1) == y))
    assert summ["structural_counts"]["all_errors"] == int((p.argmax(1) != y).sum())


def test_compare_and_cli(tmp_path, rng):
    y = np.tile(np.arange(28), 8)
    a = PredictionSet(y, make_probs(rng, y, acc=.9)); b = PredictionSet(y, make_probs(rng, y, acc=.6))
    a.save_npz(tmp_path / "a.npz"); b.save_npz(tmp_path / "b.npz")
    r = compare_predictions(a, b, tmp_path / "c", reps=200)
    assert r["paired_bootstrap"].loc[0, "delta_a_minus_b"] > 0
    assert main(["evaluate", str(tmp_path / "a.npz"), "--output-dir", str(tmp_path / "cli"),
                 "--bootstrap-reps", "100"]) == 0
    assert (tmp_path / "cli" / "summary.json").exists()
    assert main(["compare", str(tmp_path / "a.npz"), str(tmp_path / "b.npz"),
                 "--output-dir", str(tmp_path / "cmp"), "--reps", "100"]) == 0
    assert main(["export-csv", str(tmp_path / "a.npz"), str(tmp_path / "a.csv")]) == 0
    assert PredictionSet.load_csv(tmp_path / "a.csv").probs.shape == (len(y), 28)
    with pytest.raises(ValueError):
        compare_predictions(a, PredictionSet(y[::-1].copy(), b.probs))
