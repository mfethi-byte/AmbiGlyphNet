# Running AmbiGlyph-Net on Kaggle

## One-time setup
1. Nothing to install: the first cell of every notebook contains the exact `ambiglyphnet` source
   (embedded) and unpacks it into `/kaggle/working/_ambiglyphnet_pkg`. Just import the notebook.
2. Datasets: turn **Internet on** (Settings → Internet). AHCD and Hijja2 are downloaded with the
   original public URLs; HMBD is cloned from `HossamBalaha/HMBD-v1` (complete).
   With Internet off, attach Kaggle copies instead (for HMBD:
   `hossammbalaha/hmbd-v1-arabic-handwritten-characters-dataset`); they are found at any depth
   under `/kaggle/input`. The Kaggle HMBD copy has 4,220 unreadable placeholder files, which are
   excluded and reported. Set `INCLUDE_HMBD = False` to run AHCD and Hijja2 only.

## Order and accelerator
| Step | Notebook | Accelerator | Input to attach |
|---|---|---|---|
| 0 | 01 with `SMOKE_TEST = True` (≈5–10 min) | GPU | source dataset |
| 1 | 01 Core | GPU T4 ×2 or P100 | source dataset |
| 2 | 02 Ablations | GPU | source dataset + output of 01 |
| 3 | 03 Robustness/profile | GPU | source dataset + output of 01 |
| 4 | 04 Post-hoc integrity | CPU | source dataset + output of 01 |
| 5 | 05 Paired statistics | CPU | source dataset + output of 01 |
| 6 | 06 Near duplicates | CPU | source dataset + output of 01 |

## Sessions longer than 12 hours
Runs are recorded one by one (`runs/*.json`). When `TIME_BUDGET_HOURS` is reached the notebook stops
starting new runs and writes its manifest. Then:
1. *Save Version → Save & Run All* finishes and stores the output.
2. Open the notebook again, *Add input → Your notebooks →* the previous version of the same notebook.
3. Run again: finished runs are copied back and skipped; split fingerprints and locked epochs are
   checked against the previous session and the notebook stops if they differ.

## GPU budget (rough)
Five seeds × two datasets × (development + locked retraining) is the main cost. To reduce it:
`CFG.seeds = (42, 123, 777)`, `RUN_DATASETS = ["AHCD"]` in one session and `["Hijja2"]` in another,
or `CFG.mixed_precision = True` (re-check development accuracy when you change precision).
Notebook 02 uses three seeds by default and reuses notebook 01's development runs for `full`.

## Smoke test for downstream notebooks
Downstream notebooks look for `ambiglyph_net_results`. To test them against a smoke run, set
`CORE_RESULTS_NAME = "ambiglyph_net_results_SMOKE"` in their second cell.
