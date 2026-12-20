# AmbiGlyph-Net

**Reproducible recognition and evaluation toolkit for isolated Arabic handwritten characters.**

AmbiGlyph-Net packages three things that are usually scattered across one-off notebooks:

1. **A model-object-free evaluation core** (NumPy/pandas/SciPy/scikit-learn only): given reference
   labels and class probabilities from *any* recognizer, it produces a standardised report:
   accuracy, macro-F1, balanced accuracy, log loss, Brier score, ECE, entropy, image-bootstrap
   intervals, per-class metrics, ranked confusion pairs labelled with Arabic structural relations
   (skeleton / dot-count / dot-position), and paired McNemar + paired-bootstrap comparisons.
2. **A leakage-controlled data protocol**: strict CSV resolution with SHA-256 provenance,
   explicit 0/1-based label detection, stratified `train / fit_val / diag` splits, exact-duplicate
   removal with priority `test > diag > fit_val > train` (the official test set is never modified),
   independent split reconstruction, and order-independent membership fingerprints.
3. **An optional reference recognizer** (`ambiglyphnet.keras`, TensorFlow ≥ 2.16): a residual CNN
   with an entropy-conditioned global/local gate, cosine class prototypes and structural auxiliary
   heads, trained with fit-validation epoch selection, epoch locking and a single test evaluation,
   plus the 11-variant controlled ablation matrix.

Predictions are exchanged as `.npz` or CSV (`y_true, p_0 … p_27`), so any external tool that reads
label/probability tables can consume them.

## Install

```bash
pip install .            # core: evaluation, splits, statistics, CLI
pip install .[tf]        # + Keras recognizer
pip install .[test] && pytest     # 43 tests; Keras tests are skipped without TensorFlow
```

## Quick start

```python
from ambiglyphnet import PredictionSet, evaluate_predictions, compare_predictions

pred = PredictionSet(y_true, probs)                 # probs: (N, 28) from any model
report = evaluate_predictions(pred, "report/")      # writes summary.json + 7 CSV tables
print(report["summary"]["metrics"]["accuracy"], report["summary"]["structural_shares"])

cmp = compare_predictions(PredictionSet(y_true, probs_a), PredictionSet(y_true, probs_b), "cmp/")
```

```bash
ambiglyphnet evaluate predictions.npz --output-dir report
ambiglyphnet evaluate predictions.csv --proba-prefix p_ --output-dir report
ambiglyphnet compare model_a.npz model_b.npz --output-dir comparison
ambiglyphnet export-csv predictions.npz predictions_probs.csv
ambiglyphnet metadata --output class_metadata.csv
```

See `examples/basic_usage.py` for a runnable example that needs no dataset.

## Report schema (`evaluate_predictions`)

| File | Contents |
|---|---|
| `summary.json` | software version, input provenance, sample/class counts, all metrics, structural counts and shares, bootstrap settings |
| `metrics.csv` | accuracy, macro-F1, balanced accuracy, log loss, Brier, ECE-15, mean normalised entropy, n, errors |
| `bootstrap_ci.csv` | percentile image-bootstrap 95% intervals for the three headline metrics |
| `per_class.csv` | precision, recall, F1, support with family / dot metadata |
| `confusion_pairs.csv` | ranked off-diagonal pairs with structural relation |
| `structural_summary.csv` | error-only shares of skeleton / dot-count / dot-position / same-structure confusions |
| `calibration_bins.csv` | reliability-diagram table |
| `gate_summary.csv` | gate statistics by correctness and entropy quartile (when gate/entropy are supplied) |

## Datasets

| Dataset | Source | Test set | Notes |
|---|---|---|---|
| AHCD | `github.com/mloey/Arabic-Handwritten-Characters-Dataset` (CSV zip) | official 3,360 | CSV rows are column-major → transposed |
| Hijja2 | `github.com/israksu/Hijja2` (`CSV.zip`) | official 9,159 (after removing hamza) | 1-based labels detected; class 29 (hamza) excluded: 1,366 train / 342 test |
| HMBD v1 (supplementary) | `git clone github.com/HossamBalaha/HMBD-v1` (13,533 isolated images, all decodable) | 2,030 = 15 % of a fixed stratified 70/15/15 split (seeds 42/43) | The Kaggle copy holds 4,220 22-byte "429: Too Many Requests" files; they are excluded and logged if that copy is used. Image-level, not writer-disjoint |

Attached Kaggle copies under `/kaggle/input` (any depth) are used first when they contain the
original files; otherwise the loaders download. SHA-256 of every source file (and the HMBD git
commit) is written to `manifest/data_source_manifest.json`.

## Reproducing the experiments on Kaggle

The `notebooks/` folder contains six thin notebooks that call the package. See
[`docs/KAGGLE.md`](docs/KAGGLE.md) for the run order, GPU budget and the resume mechanism.

| Notebook | GPU | Purpose |
|---|---|---|
| 01 Core training & evaluation | yes | data, splits, development runs, epoch locking, locked retraining, test predictions, reports |
| 02 Baselines & ablations | yes | 11 controlled variants on `diag` (test untouched) |
| 03 Robustness & profile | yes | 15 predeclared perturbations; parameters, size, latency |
| 04 Post-hoc integrity | no | re-derives every stored metric, per-class, gate analysis, checklist |
| 05 Paired statistics | no | McNemar + paired bootstrap, Holm adjustment |
| 06 Near-duplicate candidates | no | dHash candidates for manual review |

## Package layout

```
src/ambiglyphnet/
  metadata.py    28-class structural metadata, relation hierarchy, sibling masks
  data.py        strict source resolution, CSV decoding, label-offset detection, provenance
  splits.py      stratified splits, duplicate control, reconstruction, fingerprints, caches
  io.py          PredictionSet (.npz/.csv), validation, seed ensembling
  metrics.py     vectorised metrics, calibration, bootstrap, structural/per-class/gate tables
  stats.py       McNemar, Holm, paired bootstrap, paired seed contrasts
  report.py      evaluate_predictions / compare_predictions report writers
  robustness.py  predeclared perturbations
  neardup.py     exhaustive dHash near-duplicate search
  config.py      ProtocolConfig and the ablation matrix
  paths.py       result discovery and cross-session resume
  cli.py         command-line interface
  keras/         optional recognizer: model.py, training.py
```

## Scope and limitations

* Validated setting: 28 isolated letters, 32×32 grayscale (AHCD, Hijja2; HMBD v1 as supplementary).
  Other label orders are supported through `GlyphMetadata.from_csv`.
* Bootstrap intervals resample images, not writers; no writer-independent claim is made.
* Synthetic perturbations are stress tests, not real-world robustness evidence.
* Internal ablations are not comparisons with independently optimised external architectures.

## License and citation

MIT (see `LICENSE`). Cite via `CITATION.cff`.
