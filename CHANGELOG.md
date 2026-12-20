# Changelog
All notable changes follow [Semantic Versioning](https://semver.org). Patch: defect fixes that
do not change the meaning of outputs. Minor: new reports/adapters, backward compatible. Major:
changes to the protocol, metric definitions or output schema.

## 1.1.5
- Documentation and comments only: references to an external companion tool removed from the
  README, docs, docstrings, CLI help, example and notebooks; example/notebook CSV exports renamed
  `*_probs.csv`. No change to data loading, splits, training, metrics or statistics, so results
  produced with 1.1.4 are unchanged.
- Repository moved to https://github.com/mfethi-byte/AmbiGlyphNet; CITATION.cff author order updated.

## 1.1.4
- Near-duplicate search: pixel-correlation method (`neardup.find_similar`) replaces dHash in notebook 06 (dHash at 9x8 gave millions of false candidates between unrelated 32x32 glyphs).
- Notebook 03 runs on CPU (TTA skipped automatically without GPU).

## 1.1.3
Notebook 02: per-dataset RUN_PLAN, reused "full" runs first, graceful stop at the time budget (no SystemExit; partial summary written), resume across sessions.

## 1.1.2
Notebooks embed the package source in their first cell (no dataset upload, no GitHub install).

## 1.1.1
Notebook 01 shows the dataset downloads explicitly (AHCD, Hijja2 URLs; HMBD git clone).

## 1.1.0
Adds HMBD (third dataset) and deep Kaggle-input discovery; validated on the real AHCD, Hijja2 and HMBD files.

## 1.0.0
First packaged release (replaces the six stand-alone V3 notebooks).

### Fixed (relative to the V3 notebooks)
- Notebooks 01–04 contained a corrupted first cell; notebook 01 had a stray code cell
  (`cell_typemetadatasource`) that raised `NameError` at Run All.
- Notebooks 02 and 03 used the old CSV resolver, which could select macOS `._*.csv` metadata files.
- Notebook 02 de-duplicated *inside the official test set*, so its splits differed from notebook 01.
  All notebooks now load the identical split files written by notebook 01.
- Notebook 06 required variables from another notebook's session (`SPLITS`); it now reads saved splits.
- Notebook 04 imported `scipy.stats.bootstrap` over an existing DataFrame named `bootstrap`, and
  analysed three seeds while training used five.
- Labels: 0- vs 1-based encoding is detected explicitly instead of assumed; CSVs with a pandas
  header/index column are decoded correctly.
- The preliminary classifier that feeds the gate's entropy had no supervision, so its entropy was
  not an uncertainty signal; it now has a cross-entropy term (`loss_weights["preliminary"] = 0.2`)
  and a matching ablation (`no_preliminary_supervision`).
- `local_only_prototype` still added the global vector (alpha = 1 gives g + local); it now fuses
  local evidence only.
- Head sizes (families, dot counts) are derived from metadata instead of hard-coded.
- Losses use logits and dense one-hot targets (stable; deterministic under op determinism on GPU).
- Literal `\\n` strings in printed headings and `paper_tables.txt`.

### Added
- HMBD v1 (supplementary third dataset): GitHub clone
  (13,533 images), decode audit, exact-duplicate/conflict removal, LANCZOS 32×32, dark background,
  fixed stratified 70/15/15 image-level split (seeds 42/43) with the 15 % test held out.
- Source discovery at any depth of Kaggle's `/kaggle/input/datasets/<user>/<slug>/` layout.
- Installable package, CLI, `PredictionSet` file schema, standardised report writer.
- Vectorised bootstrap (identical to scikit-learn metric semantics, verified by tests).
- Resumable runs across Kaggle sessions with fingerprint and locked-epoch consistency checks.
- Smoke-test mode, mixed-precision option, time budget.
- 43 unit tests (core + Keras smoke tests).
