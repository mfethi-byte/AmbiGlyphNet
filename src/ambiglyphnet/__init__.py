"""AmbiGlyph-Net: reproducible recognition and evaluation toolkit for isolated
Arabic handwritten characters.

The core package (metadata, data, splits, metrics, statistics, reports, CLI)
depends only on NumPy, pandas, SciPy and scikit-learn.  The recognizer lives in
the optional :mod:`ambiglyphnet.keras` subpackage and requires TensorFlow.
"""
__version__ = "1.1.5"

from .metadata import GlyphMetadata, default_metadata
from .io import PredictionSet
from .report import evaluate_predictions, compare_predictions

__all__ = [
    "__version__", "GlyphMetadata", "default_metadata", "PredictionSet",
    "evaluate_predictions", "compare_predictions",
]
