"""Minimal, dataset-free demonstration of the prediction-to-report API."""
import numpy as np

from ambiglyphnet import PredictionSet, compare_predictions, evaluate_predictions

rng = np.random.default_rng(0)
y = np.repeat(np.arange(28), 20)


def fake_model(acc):
    logits = rng.normal(size=(len(y), 28))
    hit = rng.random(len(y)) < acc
    logits[np.flatnonzero(hit), y[hit]] += 5
    p = np.exp(logits - logits.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


a = PredictionSet(y, fake_model(0.9), info={"name": "model_a"})
b = PredictionSet(y, fake_model(0.8), info={"name": "model_b"})
rep = evaluate_predictions(a, "example_report", bootstrap_reps=1000)
print("accuracy:", round(rep["summary"]["metrics"]["accuracy"], 4))
print(rep["structural_summary"])
cmp = compare_predictions(a, b, "example_comparison", reps=2000)
print(cmp["mcnemar"])
a.save_csv("example_predictions_probs.csv")   # y_true, p_0 ... p_27
