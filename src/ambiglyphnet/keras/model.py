"""AmbiGlyph-Net recognizer (Keras 3, TensorFlow backend).

Architecture: residual CNN encoder (GroupNorm + squeeze-and-excitation) ->
256-d global evidence (average pooling) and 128-d local evidence (1x1 conv +
global max pooling) -> supervised preliminary global classifier -> normalised
predictive entropy -> sample-dependent scalar gate -> fused 256-d embedding ->
cosine class prototypes (or a dense classifier) + auxiliary skeleton,
dot-count and dot-position heads.

V3 corrections relative to the notebook prototype
--------------------------------------------------
* the preliminary classifier is supervised (``loss_weights["preliminary"]``);
* head sizes are derived from the metadata instead of being hard-coded;
* all losses are computed from logits with dense one-hot targets (stable and
  deterministic on GPU under ``enable_op_determinism``);
* the encoder may run in mixed precision while every head runs in float32;
* built-in ``GroupNormalization`` replaces the hand-written layer.
"""
from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from ..config import DEFAULT_LOSS_WEIGHTS
from ..metadata import GlyphMetadata, default_metadata

GATE_MODES = ("learned", "fixed_half", "global_only", "local_only")


def _groups(channels: int, groups: int = 8) -> int:
    g = min(groups, channels)
    while channels % g:
        g -= 1
    return g


def make_augmentation(seed: int) -> keras.Sequential:
    """Conservative geometric/photometric augmentation; no flips (script is not mirror-symmetric)."""
    try:
        contrast = layers.RandomContrast(0.06, value_range=(0.0, 1.0), seed=seed + 3)
    except TypeError:  # older Keras without value_range
        contrast = layers.RandomContrast(0.06, seed=seed + 3)
    return keras.Sequential([
        layers.RandomRotation(0.025, fill_mode="constant", fill_value=0.0, seed=seed),
        layers.RandomTranslation(0.035, 0.035, fill_mode="constant", fill_value=0.0, seed=seed + 1),
        layers.RandomZoom((-0.04, 0.04), (-0.04, 0.04), fill_mode="constant", fill_value=0.0, seed=seed + 2),
        contrast,
    ], name="conservative_augmentation")


class SEBlock(layers.Layer):
    def __init__(self, channels: int, ratio: int = 8, **kw):
        super().__init__(**kw)
        self.pool = layers.GlobalAveragePooling2D(keepdims=True)
        self.reduce = layers.Conv2D(max(channels // ratio, 8), 1, activation="swish")
        self.expand = layers.Conv2D(channels, 1, activation="sigmoid")

    def call(self, x):
        return x * self.expand(self.reduce(self.pool(x)))


class ResidualBlock(layers.Layer):
    def __init__(self, channels: int, stride: int = 1, **kw):
        super().__init__(**kw)
        self.channels, self.stride = channels, stride
        self.conv1 = layers.Conv2D(channels, 3, strides=stride, padding="same", use_bias=False,
                                   kernel_initializer="he_normal")
        self.gn1 = layers.GroupNormalization(_groups(channels), epsilon=1e-5)
        self.conv2 = layers.Conv2D(channels, 3, padding="same", use_bias=False,
                                   kernel_initializer="he_normal")
        self.gn2 = layers.GroupNormalization(_groups(channels), epsilon=1e-5)
        self.se = SEBlock(channels)
        self.proj = None
        self.proj_gn = None

    def build(self, input_shape):
        if self.stride != 1 or int(input_shape[-1]) != self.channels:
            self.proj = layers.Conv2D(self.channels, 1, strides=self.stride, padding="same", use_bias=False)
            self.proj_gn = layers.GroupNormalization(_groups(self.channels), epsilon=1e-5)
        super().build(input_shape)

    def call(self, x):
        y = tf.nn.swish(self.gn1(self.conv1(x)))
        y = self.se(self.gn2(self.conv2(y)))
        s = self.proj_gn(self.proj(x)) if self.proj is not None else x
        return tf.nn.swish(s + y)


class CosinePrototypes(layers.Layer):
    """Scaled cosine similarity to trainable, L2-normalised class prototypes (float32)."""

    def __init__(self, num_classes: int, dim: int, seed: int, init_scale: float = 16.0, **kw):
        kw.setdefault("dtype", "float32")
        super().__init__(**kw)
        self.prototypes = self.add_weight(name="class_prototypes", shape=(num_classes, dim),
                                          initializer=keras.initializers.GlorotUniform(seed=seed),
                                          trainable=True)
        self.logit_scale = self.add_weight(name="logit_scale", shape=(),
                                           initializer=keras.initializers.Constant(init_scale),
                                           trainable=True)

    def call(self, emb):
        en = tf.math.l2_normalize(emb, axis=1)
        pn = tf.math.l2_normalize(self.prototypes, axis=1)
        return tf.clip_by_value(self.logit_scale, 5.0, 30.0) * tf.matmul(en, pn, transpose_b=True)


def _ce(logits, onehot):
    """Mean cross-entropy from logits and dense one-hot targets (float32)."""
    return tf.reduce_mean(-tf.reduce_sum(onehot * tf.nn.log_softmax(logits, axis=-1), axis=-1))


class AmbiGlyphNet(keras.Model):
    def __init__(self, metadata: GlyphMetadata | None = None, seed: int = 42,
                 loss_weights: dict | None = None, gate_mode: str = "learned",
                 use_prototypes: bool = True, prototype_margin: float = 0.15,
                 embedding_dim: int = 256, **kw):
        super().__init__(**kw)
        if gate_mode not in GATE_MODES:
            raise ValueError(f"gate_mode must be one of {GATE_MODES}")
        md = metadata or default_metadata()
        self.num_classes = md.num_classes
        self.n_families = len(md.family_names)
        self.n_dot_counts = md.num_dot_count_classes
        self.seed = int(seed)
        self.loss_weights = {**{k: 0.0 for k in DEFAULT_LOSS_WEIGHTS},
                             **dict(DEFAULT_LOSS_WEIGHTS if loss_weights is None else loss_weights)}
        self.gate_mode = gate_mode
        self.use_prototypes = bool(use_prototypes)
        self.prototype_margin = float(prototype_margin)

        f32 = "float32"
        self.augmentation = make_augmentation(seed)
        self.stem = layers.Conv2D(64, 3, padding="same", use_bias=False, kernel_initializer="he_normal")
        self.stem_gn = layers.GroupNormalization(8, epsilon=1e-5)
        self.blocks = [ResidualBlock(64, 1), ResidualBlock(64, 1), ResidualBlock(128, 2),
                       ResidualBlock(128, 1), ResidualBlock(256, 2), ResidualBlock(256, 1)]
        self.global_pool = layers.GlobalAveragePooling2D(dtype=f32)
        self.global_dense = layers.Dense(256, activation="swish", dtype=f32)
        self.preliminary = layers.Dense(self.num_classes, dtype=f32, name="preliminary_logits")
        self.local_conv = layers.Conv2D(128, 1, activation="swish", dtype=f32)
        self.local_pool = layers.GlobalMaxPooling2D(dtype=f32)
        self.local_dense = layers.Dense(128, activation="swish", dtype=f32)
        self.gate_dense = layers.Dense(64, activation="swish", dtype=f32)
        self.gate_out = layers.Dense(1, activation="sigmoid", dtype=f32)
        self.local_projection = layers.Dense(256, use_bias=False, dtype=f32)
        self.fusion_norm = layers.LayerNormalization(dtype=f32)
        self.embedding_dense = layers.Dense(embedding_dim, dtype=f32)
        self.embedding_dropout = layers.Dropout(0.15, seed=seed + 17, dtype=f32)
        self.dense_classifier = layers.Dense(self.num_classes, dtype=f32, name="dense_letter")
        self.skeleton_head = layers.Dense(self.n_families, dtype=f32, name="skeleton")
        self.dot_count_head = layers.Dense(self.n_dot_counts, dtype=f32, name="dot_count")
        self.dot_position_head = layers.Dense(3, dtype=f32, name="dot_position")

        self._family = tf.constant(md.class_family, tf.int32)
        self._dot_count = tf.constant(md.dot_count, tf.int32)
        self._dot_position = tf.constant(md.dot_position, tf.int32)
        self._sibling = tf.constant(md.sibling_mask, tf.float32)
        self._log_k = float(np.log(self.num_classes))

        self.prototype_head = CosinePrototypes(self.num_classes, embedding_dim, seed, name="prototypes")
        names = ["loss", "letter_ce", "preliminary_ce", "sibling_loss", "prototype_margin_loss"]
        self._trackers = {n: keras.metrics.Mean(name=n) for n in names}
        self.letter_accuracy = keras.metrics.SparseCategoricalAccuracy(name="letter_accuracy")

    @property
    def metrics(self):
        return [*self._trackers.values(), self.letter_accuracy]

    # ------------------------------------------------------------------ call
    def call(self, inputs, training=False):
        x = self.augmentation(inputs, training=training)
        x = tf.nn.swish(self.stem_gn(self.stem(x)))
        for block in self.blocks:
            x = block(x, training=training)
        x = tf.cast(x, tf.float32)
        g = self.global_dense(self.global_pool(x))
        pre_logits = self.preliminary(g)
        pre = tf.nn.softmax(pre_logits)
        entropy = -tf.reduce_sum(pre * tf.math.log(tf.clip_by_value(pre, 1e-7, 1.0)),
                                 axis=1, keepdims=True) / self._log_k
        local = self.local_dense(self.local_pool(self.local_conv(x)))
        learned = self.gate_out(self.gate_dense(tf.concat([g, local, entropy], axis=1)))
        if self.gate_mode == "learned":
            alpha = learned
        elif self.gate_mode == "fixed_half":
            alpha = tf.ones_like(learned) * 0.5
        elif self.gate_mode == "global_only":
            alpha = tf.zeros_like(learned)
        else:  # local_only: local evidence only; global branch removed from the fusion
            alpha = tf.ones_like(learned)
        if self.gate_mode == "local_only":
            fused = self.fusion_norm(self.local_projection(local))
        else:
            fused = self.fusion_norm(g + alpha * self.local_projection(local))
        emb = self.embedding_dropout(self.embedding_dense(fused), training=training)
        if self.use_prototypes:
            logits = self.prototype_head(emb)
        else:
            logits = self.dense_classifier(emb)
        sk, dc, dp = self.skeleton_head(fused), self.dot_count_head(fused), self.dot_position_head(fused)
        return {"letter": tf.nn.softmax(logits), "letter_logits": logits,
                "skeleton_logits": sk, "dot_count_logits": dc, "dot_position_logits": dp,
                "skeleton": tf.nn.softmax(sk), "dot_count": tf.nn.softmax(dc),
                "dot_position": tf.nn.softmax(dp),
                "gate": alpha, "learned_gate": learned, "entropy": entropy,
                "preliminary_letter": pre, "preliminary_logits": pre_logits}

    # ------------------------------------------------------------------ loss
    def compute_losses(self, y, out):
        y = tf.cast(tf.reshape(y, [-1]), tf.int32)
        k = self.num_classes
        oh = tf.one_hot(y, k)
        w = self.loss_weights
        logits = out["letter_logits"]
        ce = _ce(logits, oh)
        pre_ce = _ce(out["preliminary_logits"], oh)
        # Auxiliary targets via one-hot matmul (avoids gather gradients).
        fam_oh = tf.matmul(oh, tf.one_hot(self._family, self.n_families))
        cnt_oh = tf.matmul(oh, tf.one_hot(self._dot_count, self.n_dot_counts))
        pos_oh = tf.matmul(oh, tf.one_hot(self._dot_position, 3))
        sk = _ce(out["skeleton_logits"], fam_oh)
        dc = _ce(out["dot_count_logits"], cnt_oh)
        dp = _ce(out["dot_position_logits"], pos_oh)
        # Sibling mass: probability assigned to same-family classes other than y.
        sib_mask = tf.matmul(oh, self._sibling)                      # [B, K]
        sib = tf.reduce_mean(tf.reduce_sum(out["letter"] * sib_mask, axis=1))
        # Margin between the true logit and the best sibling logit (singletons excluded).
        valid = tf.reduce_sum(sib_mask, axis=1) > 0
        max_sib = tf.reduce_max(tf.where(sib_mask > 0, logits, tf.fill(tf.shape(logits), -1e9)), axis=1)
        true_logit = tf.reduce_sum(logits * oh, axis=1)
        margin = tf.nn.relu(self.prototype_margin - true_logit + max_sib)
        n_valid = tf.reduce_sum(tf.cast(valid, tf.float32))
        proto = tf.reduce_sum(tf.where(valid, margin, 0.0)) / tf.maximum(n_valid, 1.0)
        total = (w["letter"] * ce + w["preliminary"] * pre_ce + w["skeleton"] * sk
                 + w["dot_count"] * dc + w["dot_position"] * dp + w["sibling"] * sib
                 + w["prototype"] * proto)
        if self.losses:
            total = total + tf.add_n([tf.cast(l, tf.float32) for l in self.losses])
        return {"loss": total, "letter_ce": ce, "preliminary_ce": pre_ce,
                "sibling_loss": sib, "prototype_margin_loss": proto}

    def _update(self, y, out, parts):
        for n, t in self._trackers.items():
            t.update_state(parts[n])
        self.letter_accuracy.update_state(y, out["letter"])
        return {m.name: m.result() for m in self.metrics}

    def train_step(self, data):
        x, y = data[0], data[1]
        with tf.GradientTape() as tape:
            out = self(x, training=True)
            parts = self.compute_losses(y, out)
            scaled = self.optimizer.scale_loss(parts["loss"]) if hasattr(self.optimizer, "scale_loss") \
                else parts["loss"]
        grads = tape.gradient(scaled, self.trainable_variables)
        self.optimizer.apply_gradients([(g, v) for g, v in zip(grads, self.trainable_variables)
                                        if g is not None])
        return self._update(y, out, parts)

    def test_step(self, data):
        x, y = data[0], data[1]
        out = self(x, training=False)
        return self._update(y, out, self.compute_losses(y, out))


def build_model(metadata: GlyphMetadata | None = None, seed: int = 42, img_size: int = 32,
                **variant) -> AmbiGlyphNet:
    """Instantiate and build all weights (required before load_weights)."""
    model = AmbiGlyphNet(metadata=metadata, seed=seed, **variant)
    model(tf.zeros((1, img_size, img_size, 1), tf.float32), training=False)
    return model
