"""Smoke tests for the optional recognizer; skipped when TensorFlow is absent."""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from ambiglyphnet.config import ProtocolConfig, ablation_variants          # noqa: E402
from ambiglyphnet.keras import (build_model, count_parameters, fit_development, fit_locked,  # noqa: E402
                                load_trained, predict, predict_tta, reset)

CFG = ProtocolConfig(batch_size=16, max_dev_epochs=2, early_stop_patience=1)


def _split(rng, n=64):
    X = rng.integers(0, 256, (n, 32, 32, 1), dtype=np.uint8)
    y = np.tile(np.arange(28), n // 28 + 1)[:n]
    return {"X_train": X, "y_train": y, "X_fit_val": X[:28], "y_fit_val": y[:28],
            "X_diag": X[:28], "y_diag": y[:28], "X_test": X[:30], "y_test": y[:30]}


def test_build_outputs_and_params():
    reset(42, CFG)
    m = build_model(seed=42)
    out = m(tf.zeros((3, 32, 32, 1)), training=False)
    assert out["letter"].shape == (3, 28) and out["dot_count"].shape == (3, 4)
    assert out["skeleton"].shape == (3, 17) and out["gate"].shape == (3, 1)
    assert np.allclose(out["letter"].numpy().sum(1), 1, atol=1e-5)
    assert count_parameters(m)["trainable_parameters"] > 1_000_000


@pytest.mark.parametrize("name", list(ablation_variants()))
def test_every_variant_loss_finite(name):
    reset(1, CFG)
    m = build_model(seed=1, **ablation_variants()[name])
    x = tf.random.uniform((8, 32, 32, 1)); y = tf.constant(np.arange(8) * 3 % 28)
    parts = m.compute_losses(y, m(x, training=True))
    assert all(np.isfinite(float(v)) for v in parts.values())
    if name == "global_only_prototype":
        assert float(tf.reduce_max(m(x)["gate"])) == 0.0


def test_train_save_load_reproduce(tmp_path):
    rng = np.random.default_rng(0); s = _split(rng)
    reset(7, CFG); m = build_model(seed=7)
    hist, best, _ = fit_development(m, s, CFG, 7, verbose=0)
    assert 1 <= best <= 2 and "val_letter_accuracy" in hist
    p1 = predict(m, s["X_test"])
    m.save_weights(str(tmp_path / "w.weights.h5"))
    m2 = load_trained(tmp_path / "w.weights.h5", None, 7, CFG)
    p2 = predict(m2, s["X_test"])
    assert np.allclose(p1["letter"], p2["letter"], atol=1e-5)
    assert p1["gate"].shape == (30,)
    t = predict_tta(m2, s["X_test"], CFG.tta_shifts)
    assert np.allclose(t["letter"].sum(1), 1, atol=1e-4)


def test_seed_determinism():
    rng = np.random.default_rng(0); s = _split(rng)
    res = []
    for _ in range(2):
        reset(11, CFG); m = build_model(seed=11)
        fit_locked(m, s["X_train"], s["y_train"], 1, CFG, 11, verbose=0)
        res.append(predict(m, s["X_test"])["letter"])
    assert np.allclose(res[0], res[1], atol=1e-6)
