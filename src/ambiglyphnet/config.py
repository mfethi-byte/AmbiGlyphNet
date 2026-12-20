"""Protocol configuration and the controlled-ablation matrix (framework independent)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

DEFAULT_LOSS_WEIGHTS = {
    "letter": 1.0,
    # The preliminary global classifier supplies the entropy that conditions the
    # gate.  Without its own supervision its entropy is not a meaningful
    # uncertainty signal, so it receives a cross-entropy term (V3 fix).
    "preliminary": 0.20,
    "skeleton": 0.15,
    "dot_count": 0.10,
    "dot_position": 0.05,
    "sibling": 0.20,
    "prototype": 0.10,
}


@dataclass
class ProtocolConfig:
    img_size: int = 32
    num_classes: int = 28
    seeds: tuple = (42, 123, 777, 2026, 31415)
    split_seed: int = 42
    fit_val_frac: float = 0.10
    diag_frac: float = 0.10
    batch_size: int = 128
    max_dev_epochs: int = 60
    early_stop_patience: int = 10
    base_lr: float = 1.2e-3
    min_lr: float = 5.0e-5
    weight_decay: float = 1.0e-4
    clipnorm: float = 1.0
    prototype_margin: float = 0.15
    bootstrap_reps: int = 5000
    ece_bins: int = 15
    tta_shifts: tuple = ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))
    loss_weights: dict = field(default_factory=lambda: dict(DEFAULT_LOSS_WEIGHTS))
    mixed_precision: bool = False
    deterministic: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "ProtocolConfig":
        d = dict(d)
        if "seeds" in d:
            d["seeds"] = tuple(int(x) for x in d["seeds"])
        if "tta_shifts" in d:
            d["tta_shifts"] = tuple(tuple(int(v) for v in s) for s in d["tta_shifts"])
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_dict(self) -> dict:
        d = asdict(self)
        d["seeds"] = list(self.seeds)
        d["tta_shifts"] = [list(s) for s in self.tta_shifts]
        return d


def ablation_variants(base_weights: dict | None = None) -> dict:
    """Variants share encoder, data, augmentation, optimiser and seeds; they differ
    only in the listed gating / classifier / loss mechanism."""
    base = dict(base_weights or DEFAULT_LOSS_WEIGHTS)
    ce = {k: 0.0 for k in base}
    ce["letter"] = 1.0
    ce_pre = dict(ce, preliminary=base.get("preliminary", 0.0))
    return {
        "residual_cnn_ce": dict(loss_weights=ce, gate_mode="global_only", use_prototypes=False),
        "global_local_fixed_gate_ce": dict(loss_weights=ce, gate_mode="fixed_half", use_prototypes=False),
        "global_local_learned_gate_ce": dict(loss_weights=ce_pre, gate_mode="learned", use_prototypes=False),
        "global_only_prototype": dict(loss_weights=ce, gate_mode="global_only", use_prototypes=True),
        "local_only_prototype": dict(loss_weights=ce, gate_mode="local_only", use_prototypes=True),
        "no_preliminary_supervision": dict(loss_weights={**base, "preliminary": 0.0},
                                           gate_mode="learned", use_prototypes=True),
        "no_sibling_loss": dict(loss_weights={**base, "sibling": 0.0}, gate_mode="learned", use_prototypes=True),
        "no_prototype_margin": dict(loss_weights={**base, "prototype": 0.0}, gate_mode="learned", use_prototypes=True),
        "no_structural_aux": dict(loss_weights={**base, "skeleton": 0.0, "dot_count": 0.0, "dot_position": 0.0},
                                  gate_mode="learned", use_prototypes=True),
        "fixed_gate_full": dict(loss_weights=base, gate_mode="fixed_half", use_prototypes=True),
        "full": dict(loss_weights=base, gate_mode="learned", use_prototypes=True),
    }
