"""Training, locked retraining, inference, TTA and resumable run bookkeeping."""
from __future__ import annotations

import gc
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from ..config import ProtocolConfig
from ..data import to_float
from ..metadata import GlyphMetadata
from ..robustness import translate
from .model import build_model

PRED_KEYS = ("letter", "gate", "learned_gate", "entropy")


# ------------------------------------------------------------------ setup
def set_global_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(int(seed)); np.random.seed(int(seed))
    keras.utils.set_random_seed(int(seed))
    if deterministic:
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass


def configure_precision(cfg: ProtocolConfig) -> str:
    policy = "mixed_float16" if cfg.mixed_precision and tf.config.list_physical_devices("GPU") else "float32"
    keras.mixed_precision.set_global_policy(policy)
    return policy


def reset(seed: int, cfg: ProtocolConfig) -> None:
    keras.backend.clear_session(); gc.collect()
    configure_precision(cfg)
    set_global_seed(seed, cfg.deterministic)


def make_optimizer(n_examples: int, epochs: int, cfg: ProtocolConfig):
    steps = max(1, math.ceil(n_examples / cfg.batch_size) * int(epochs))
    lr = keras.optimizers.schedules.CosineDecay(cfg.base_lr, steps, alpha=cfg.min_lr / cfg.base_lr)
    return keras.optimizers.AdamW(learning_rate=lr, weight_decay=cfg.weight_decay, clipnorm=cfg.clipnorm)


def make_dataset(X, y, batch_size: int, seed: int, training: bool) -> tf.data.Dataset:
    X = np.asarray(X); y = np.asarray(y, np.int32)
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if training:
        ds = ds.shuffle(min(len(y), 60000), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    if X.dtype == np.uint8:
        ds = ds.map(lambda a, b: (tf.cast(a, tf.float32) / 255.0, b), num_parallel_calls=1,
                    deterministic=True)
    return ds.prefetch(tf.data.AUTOTUNE)


# ------------------------------------------------------------------ training
def fit_development(model, split: dict, cfg: ProtocolConfig, seed: int, verbose: int = 2):
    """Train on ``train``; select the epoch on ``fit_val`` only (early stopping, best weights)."""
    model.compile(optimizer=make_optimizer(len(split["y_train"]), cfg.max_dev_epochs, cfg))
    cb = [keras.callbacks.EarlyStopping(monitor="val_letter_accuracy", mode="max",
                                        patience=cfg.early_stop_patience, restore_best_weights=True)]
    t0 = time.time()
    h = model.fit(make_dataset(split["X_train"], split["y_train"], cfg.batch_size, seed, True),
                  validation_data=make_dataset(split["X_fit_val"], split["y_fit_val"],
                                               cfg.batch_size, seed + 99, False),
                  epochs=cfg.max_dev_epochs, verbose=verbose, callbacks=cb)
    hist = pd.DataFrame(h.history)
    hist.insert(0, "epoch", np.arange(1, len(hist) + 1))
    best = int(hist["val_letter_accuracy"].to_numpy().argmax() + 1)
    return hist, best, time.time() - t0


def fit_locked(model, X, y, epochs: int, cfg: ProtocolConfig, seed: int, verbose: int = 2):
    """Retrain on the merged development pool for a fixed, pre-locked number of epochs."""
    model.compile(optimizer=make_optimizer(len(y), epochs, cfg))
    t0 = time.time()
    h = model.fit(make_dataset(X, y, cfg.batch_size, seed, True), epochs=int(epochs), verbose=verbose)
    hist = pd.DataFrame(h.history)
    hist.insert(0, "epoch", np.arange(1, len(hist) + 1))
    return hist, time.time() - t0


def merge_development(split: dict):
    X = np.concatenate([split["X_train"], split["X_fit_val"], split["X_diag"]])
    y = np.concatenate([split["y_train"], split["y_fit_val"], split["y_diag"]])
    return X, y


# ------------------------------------------------------------------ inference
def predict(model, X, batch_size: int = 512) -> dict:
    out = model.predict(to_float(X), batch_size=batch_size, verbose=0)
    res = {}
    for k in PRED_KEYS:
        v = np.asarray(out[k], dtype=np.float32)
        res[k] = v[:, 0] if v.ndim == 2 and v.shape[1] == 1 else v
    return res


def predict_tta(model, X, shifts, batch_size: int = 512) -> dict:
    """Average outputs over the fixed, predeclared integer translations."""
    acc = None
    for dy, dx in shifts:
        o = predict(model, translate(np.asarray(X), int(dy), int(dx)), batch_size)
        acc = {k: v.copy() for k, v in o.items()} if acc is None else {k: acc[k] + o[k] for k in acc}
    return {k: v / len(shifts) for k, v in acc.items()}


def load_trained(weights_path, metadata: GlyphMetadata, seed: int, cfg: ProtocolConfig, **variant):
    reset(seed, cfg)
    model = build_model(metadata, seed=seed, img_size=cfg.img_size,
                        prototype_margin=cfg.prototype_margin, **variant)
    model.load_weights(str(weights_path))
    return model


# ------------------------------------------------------------------ bookkeeping
class RunStore:
    """File-based registry: a run is complete when its JSON record exists."""

    def __init__(self, root: Path):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)

    def path(self, kind: str, dataset: str, seed: int, variant: str = "full") -> Path:
        return self.root / f"{kind}_{dataset}_{variant}_seed{seed}.json"

    def done(self, *a, **k) -> bool:
        return self.path(*a, **k).exists()

    def save(self, record: dict, *a, **k) -> None:
        with open(self.path(*a, **k), "w") as f:
            json.dump(record, f, indent=2, default=float)

    def load_all(self, kind: str) -> pd.DataFrame:
        rows = [json.load(open(p)) for p in sorted(self.root.glob(f"{kind}_*.json"))]
        return pd.DataFrame(rows)


def count_parameters(model) -> dict:
    tr = int(sum(np.prod(v.shape) for v in model.trainable_variables))
    nt = int(sum(np.prod(v.shape) for v in model.non_trainable_variables))
    return {"trainable_parameters": tr, "nontrainable_parameters": nt, "total_parameters": tr + nt}


def measure_latency(model, X, batch_size: int = 256, reps: int = 5) -> dict:
    Xf = to_float(X)
    model.predict(Xf[:batch_size], batch_size=batch_size, verbose=0)   # warm-up / trace
    times = []
    for _ in range(reps):
        t0 = time.perf_counter(); model.predict(Xf, batch_size=batch_size, verbose=0)
        times.append(time.perf_counter() - t0)
    med = float(np.median(times))
    return {"n_images": len(Xf), "batch_size": batch_size, "reps": reps,
            "median_seconds": med, "median_ms_per_image": 1000 * med / len(Xf),
            "gpu": [d.name for d in tf.config.list_physical_devices("GPU")]}
