# Mapping the software to a Neurocomputing software paper

The structure follows the Neurocomputing Original Software Publication format. Every number in the
manuscript must be copied from a file listed here, produced by an actual run — never from drafts.

| Manuscript section | What to write | Source in the software / outputs |
|---|---|---|
| 1 Motivation and significance | Evaluation of Arabic HCR is scattered across notebooks: leakage between partitions, unreported label filtering, single-seed numbers, no structural error view, no paired tests. The toolkit standardises these. | README "AmbiGlyph-Net packages three things" |
| 1.1 Gap / Table 1 | Position vs. CNN recognition papers, ensemble studies, generic toolkits (no Arabic structure, no leakage protocol) | — |
| 2 Software description | Design principles (core is model-object-free; recognizer optional); four layers: metadata → data/splits → evaluation/statistics → optional Keras recognizer | `metadata.py`, `data.py`, `splits.py`, `metrics.py`, `stats.py`, `report.py`, `keras/` |
| 2.x Formal definitions | Metrics (macro-F1/balanced accuracy semantics), ECE bins, structural relation hierarchy, duplicate-priority rule, locked-epoch rule (median, half-up), TTA shifts | docstrings of `metrics.py`, `splits.py`, `config.py` |
| 2.x Input contract and report schema | `PredictionSet` validation rules; Table of report files | `io.py`, README report table |
| 2.x CLI and minimal example | `ambiglyphnet evaluate/compare/export-csv` + 6-line Python example | `cli.py`, `examples/basic_usage.py` |
| 3 Validation protocol | Datasets, splits (Table: sizes after de-duplication), duplicate audit, benchmark-history disclosure | `audit/partition_and_duplicate_audit.csv`, `manifest/data_source_manifest.json` |
| 3.x Recognizer fixture | Architecture, loss weights, optimiser, seeds, locked epochs | `run_manifest.json` (`config`, `locked_epochs`), `final_*` run records (parameter count) |
| 4 Software metadata, availability, versioning | Code metadata table; semantic versioning policy | `docs/CODE_METADATA.md`, `CHANGELOG.md` |
| 5 Illustrative evaluation | Primary: raw single-model mean ± SD; secondary: ensembles with bootstrap CI, calibration; structural composition of errors | `paper_tables.md`, `seed_summary_mean_sd.csv`, `ensemble_metrics.csv`, `bootstrap_ci.csv`, `structural_error_summary.csv` |
| 5.x Ablations | Variant table on `diag`, paired seed contrasts (descriptive), image-level paired tests with Holm | 02: `ablation_summary.csv`, `paired_seed_contrasts_descriptive.csv`, `paired_image_level_full_vs_variants_diag.csv` |
| 5.x Paired statistics | TTA vs raw; ensemble vs single seeds | 05: `mcnemar_tta_vs_raw.csv`, `paired_bootstrap_tta_vs_raw.csv`, `ensemble_vs_single_seed.csv` |
| 5.x Stress tests and cost | Perturbation table; parameters, weight size, latency with hardware | 03: `robustness_results.csv`, `computational_profile.csv` |
| 5.x Integrity | All stored metrics re-derived from prediction files (tolerance 1e-9) | 04: `metric_consistency_checks.csv`, `submission_checklist.csv` |
| 6 Impact and reuse | Any recognizer can export `(y_true, probs)` and get the same report; paired comparison of two systems; CSV export for external tools | `io.py`, `export-csv` |
| 7 Reproducibility and QA | Seeds, determinism, split fingerprints, provenance hashes, resume checks, 43 unit tests | `tests/`, `manifest/*.json` |
| 8 Limitations | image-level (not writer-level) intervals; 32×32 isolated letters; internal ablations only; synthetic perturbations; prior test-set inspection if applicable | README "Scope and limitations" |
