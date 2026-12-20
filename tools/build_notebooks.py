"""Generate the Kaggle notebooks from cell sources (keeps them consistent)."""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "notebooks")
OUT.mkdir(parents=True, exist_ok=True)


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def save(name, cells):
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
        "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    (OUT / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print("wrote", OUT / name)


import base64, io as _io, zipfile as _zipfile


def _embedded_package_b64():
    buf = _io.BytesIO()
    src = Path(__file__).resolve().parent.parent / "src" / "ambiglyphnet"
    with _zipfile.ZipFile(buf, "w", _zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(src.rglob("*.py")):
            zf.write(f, "ambiglyphnet/" + f.relative_to(src).as_posix())
    return base64.b64encode(buf.getvalue()).decode()


_B64 = _embedded_package_b64()
_LINES = "\n".join(_B64[i:i + 100] for i in range(0, len(_B64), 100))

_HEAD = """# ---- 0. AmbiGlyph-Net package (embedded: nothing to upload, no GitHub needed) ----
# The exact source of ambiglyphnet is stored below and unpacked into /kaggle/working.
import os, sys, io, base64, zipfile, shutil
from pathlib import Path

_PKG_ZIP_B64 = """ + "\x27" * 3 + "\n"
_TAIL = "\n" + "\x27" * 3 + """
_DEST = (Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()) / "_ambiglyphnet_pkg"
if _DEST.exists():
    shutil.rmtree(_DEST)
_DEST.mkdir(parents=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode("".join(_PKG_ZIP_B64.split())))) as _zf:
    _zf.extractall(_DEST)
sys.path.insert(0, str(_DEST))
for _m in [m for m in list(sys.modules) if m == "ambiglyphnet" or m.startswith("ambiglyphnet.")]:
    del sys.modules[_m]
import ambiglyphnet
print("ambiglyphnet", ambiglyphnet.__version__, "from", Path(ambiglyphnet.__file__).parent)
"""
SETUP = _HEAD + _LINES + _TAIL

COMMON_IMPORTS = r'''
import json, time, platform
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from ambiglyphnet import PredictionSet, default_metadata, evaluate_predictions, compare_predictions
from ambiglyphnet.config import ProtocolConfig, ablation_variants
from ambiglyphnet.paths import default_working_dir, locate_results, resume_from_inputs
from ambiglyphnet import splits as S, metrics as M, stats as ST

WORK = default_working_dir()
MD = default_metadata()
INPUT_ROOTS = [Path(p) for p in os.environ.get("AMBIGLYPH_INPUT_ROOTS", "/kaggle/input").split(":")]
# Name of notebook 01's output folder ("ambiglyph_net_results_SMOKE" to test with a smoke run)
CORE_RESULTS_NAME = os.environ.get("AMBIGLYPH_RESULTS_NAME", "ambiglyph_net_results")
'''

# =============================================================== 01 CORE
save("01_Core_Training_Evaluation.ipynb", [
    md(r'''
# AmbiGlyph-Net 01 — Core training and locked evaluation

**Protocol.** Stratified `train / fit_val / diag` split of each official training set → exact-hash
de-duplication of development partitions (priority test > diag > fit_val > train; the official test
set is never modified) → development training with epoch selection on `fit_val` only → `diag`
evaluation after selection → epoch locked per dataset (median of seed-wise best epochs) → locked
retraining on `train + fit_val + diag` → **first and only use of the official test set** → raw and
fixed five-shift TTA predictions → seed ensembles → standardised reports.

**Resumable.** Every (dataset, seed) run is recorded on disk and skipped when already complete.
If a Kaggle session ends, attach this notebook's output as an input of the next session
(*Add input → Your notebooks*) and run again: finished runs are copied back and skipped.
Use *Save Version → Save & Run All* for unattended runs.

**Smoke test.** Set `SMOKE_TEST = True` first: a few minutes on a data subset checks the whole
pipeline before GPU hours are spent. Smoke results go to a separate folder and are never paper results.
'''),
    code(SETUP),
    code(COMMON_IMPORTS + r'''
from ambiglyphnet.data import load_dataset, write_source_manifest

# ---------------- run controls ----------------
SMOKE_TEST = False             # True: tiny subset + 2 epochs, separate output folder
SMOKE_TEST = SMOKE_TEST or os.environ.get("AMBIGLYPH_SMOKE") == "1"
INCLUDE_HMBD = True             # third (supplementary) dataset
RUN_DATASETS = ["AHCD", "Hijja2"] + (["HMBD"] if INCLUDE_HMBD else [])
CFG = ProtocolConfig()          # seeds (42, 123, 777, 2026, 31415); edit here, e.g. seeds=(42,123,777)
CFG.mixed_precision = False     # True ~2-3x faster on T4/P100; re-check dev accuracy if you enable it
TIME_BUDGET_HOURS = 11.0        # stop starting new runs after this (Kaggle limit is 12 h)
ALLOW_DOWNLOAD = True           # Internet ON: AHCD/Hijja2 from their original GitHub
                                # repositories, HMBD by `git clone` of HossamBalaha/HMBD-v1.
                                # False: use attached Kaggle inputs only (the Kaggle HMBD copy has
                                # 4,220 unreadable 22-byte "429" files; they are excluded and logged).

if SMOKE_TEST:
    CFG.seeds = (42, 123); CFG.max_dev_epochs = 2; CFG.early_stop_patience = 1
    CFG.bootstrap_reps = 200
RESULTS = WORK / ("ambiglyph_net_results_SMOKE" if SMOKE_TEST else "ambiglyph_net_results")
for sub in ["models", "predictions", "histories", "runs", "audit", "reports", "figures", "splits", "manifest"]:
    (RESULTS / sub).mkdir(parents=True, exist_ok=True)
copied = resume_from_inputs(RESULTS, roots=INPUT_ROOTS)
print(f"Resumed {len(copied)} files from attached inputs" if copied else "Fresh run (nothing to resume)")
SESSION_START = time.time()
print(json.dumps(CFG.to_dict(), indent=1))
'''),
    code(r'''
import tensorflow as tf
from ambiglyphnet.keras import (RunStore, build_model, count_parameters, fit_development, fit_locked,
                                merge_development, predict, predict_tta, reset)
STORE = RunStore(RESULTS / "runs")
env = {"python": platform.python_version(), "platform": platform.platform(),
       "tensorflow": tf.__version__, "numpy": np.__version__, "pandas": pd.__version__,
       "ambiglyphnet": ambiglyphnet.__version__,
       "gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
       "cpu_count": os.cpu_count()}
try:
    env["gpu_details"] = [tf.config.experimental.get_device_details(d)
                          for d in tf.config.list_physical_devices("GPU")]
except Exception:
    pass
json.dump(env, open(RESULTS / "manifest" / "environment.json", "w"), indent=2, default=str)
print(env)
'''),
    md(r'''
## 1. Dataset download (original public sources)
* **AHCD** — `mloey/Arabic-Handwritten-Characters-Dataset` (CSV zip)
* **Hijja2** — `israksu/Hijja2` (`CSV.zip`)
* **HMBD v1** — `git clone HossamBalaha/HMBD-v1` (complete original; the Kaggle copy contains
  4,220 unreadable 22-byte "429" files)

Requires *Settings → Internet: ON*. If a download fails, copies attached under `/kaggle/input`
are used instead (for HMBD: `hossammbalaha/hmbd-v1-arabic-handwritten-characters-dataset`).
'''),
    code(r'''
import zipfile, shutil, subprocess
from urllib.request import urlretrieve

RAW = WORK / "ambiglyph_raw_data"; RAW.mkdir(parents=True, exist_ok=True)
AHCD_URL = ("https://github.com/mloey/Arabic-Handwritten-Characters-Dataset/"
            "raw/master/Arabic%20Handwritten%20Characters%20Dataset%20CSV.zip")
HIJJA_URL = "https://github.com/israksu/Hijja2/raw/master/CSV.zip"
HMBD_GIT = "https://github.com/HossamBalaha/HMBD-v1.git"

def download_and_extract(url, subdir):
    target = RAW / subdir; target.mkdir(parents=True, exist_ok=True)
    archive = target / "archive.zip"
    if not archive.exists():
        print("Downloading", url)
        try:
            urlretrieve(url, archive)
        except Exception:
            if archive.exists():
                archive.unlink()          # never keep a partial archive
            raise
    marker = target / ".extracted"
    if not marker.exists():
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
        marker.write_text("ok")
    print(subdir, "->", target)
    return target

DOWNLOAD_STATUS = {}
if ALLOW_DOWNLOAD:
    for name, url, sub in [("AHCD", AHCD_URL, "ahcd"), ("Hijja2", HIJJA_URL, "hijja2")]:
        if name not in RUN_DATASETS:
            continue
        try:
            download_and_extract(url, sub); DOWNLOAD_STATUS[name] = "downloaded"
        except Exception as e:
            DOWNLOAD_STATUS[name] = f"download failed ({e}); using /kaggle/input copy if attached"
    if "HMBD" in RUN_DATASETS:
        clone = RAW / "HMBD-v1-github"
        if not (clone / ".git").exists():
            if clone.exists():
                shutil.rmtree(clone)
            print("Cloning", HMBD_GIT, "(about 1-2 min)")
            r = subprocess.run(["git", "clone", "--depth", "1", HMBD_GIT, str(clone)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            DOWNLOAD_STATUS["HMBD"] = "cloned" if r.returncode == 0 else \
                f"git clone failed: {r.stdout[-300:]}; using /kaggle/input copy if attached"
        else:
            DOWNLOAD_STATUS["HMBD"] = "already cloned"
print(json.dumps(DOWNLOAD_STATUS, indent=1))
'''),
    md("### Decoding, provenance and visual sanity check"),
    code(r'''
DATA = {}
for ds in RUN_DATASETS:
    DATA[ds] = load_dataset(ds, RAW, MD.num_classes,
                            search_roots=[RAW, *INPUT_ROOTS], allow_download=ALLOW_DOWNLOAD)
    d = DATA[ds]
    print(f"{ds}: train {d.X_train.shape} test {d.X_test.shape} | label offset "
          f"{d.info['train_labels']['label_offset']} | excluded train/test "
          f"{d.info['train_labels']['excluded_outside_class_space']}/"
          f"{d.info['test_labels']['excluded_outside_class_space']} | source {d.info['source_dir']}")
    if ds == "HMBD":
        print(f"  HMBD source={d.info['source']} candidates={d.info['candidate_files']} "
              f"undecodable={d.info['undecodable_files']} clean={d.info['clean_images']} "
              f"(pool {len(d.y_train)} / held-out test {len(d.y_test)}; image-level, not writer-disjoint)")
write_source_manifest(DATA.values(), RESULTS / "manifest" / "data_source_manifest.json")
MD.to_csv(RESULTS / "manifest" / "class_metadata.csv")

if SMOKE_TEST:   # stratified-ish subset, keeps all classes
    for ds, d in DATA.items():
        rs = np.random.default_rng(0)
        tr = np.concatenate([rs.choice(np.flatnonzero(d.y_train == c), 30, replace=False) for c in range(28)])
        te = np.concatenate([rs.choice(np.flatnonzero(d.y_test == c), 8, replace=False) for c in range(28)])
        d.X_train, d.y_train, d.X_test, d.y_test = d.X_train[tr], d.y_train[tr], d.X_test[te], d.y_test[te]

fig, axes = plt.subplots(len(DATA), 28, figsize=(22, 1.2 * len(DATA) + .6))
axes = np.atleast_2d(axes)
for r, (ds, d) in enumerate(DATA.items()):
    for c in range(28):
        ax = axes[r, c]; ax.axis("off")
        idx = np.flatnonzero(d.y_train == c)
        if len(idx):
            ax.imshow(d.X_train[idx[0], ..., 0], cmap="gray")
        ax.set_title(f"{MD.names[c]}", fontsize=6)
    axes[r, 0].text(-40, 16, ds, fontsize=9, va="center")
plt.suptitle("Orientation / label check: one training image per class (inspect before training)", fontsize=9)
plt.tight_layout(); plt.savefig(RESULTS / "figures" / "label_orientation_check.png", dpi=150); plt.show()
'''),
    md(r'''
## 2. Splits, exact-duplicate control and membership audit
The split recipe is re-run in every session; its SHA-256 membership fingerprints must match the
ones stored by the first session, otherwise the notebook stops.
'''),
    code(r'''
SPLITS, counts, inter, recon, member = {}, [], [], [], []
for ds, d in DATA.items():
    clean, audit = S.prepare_splits(ds, d.X_train, d.y_train, d.X_test, d.y_test, CFG.split_seed,
                                    CFG.fit_val_frac, CFG.diag_frac, MD.num_classes)
    SPLITS[ds] = clean
    counts.append(audit["counts"]); inter.append(audit["intersections"]); recon.append(audit["reconstruction"])
    member.append(S.membership_table(ds, clean))
    S.save_split(RESULTS / "splits" / f"{ds}_split.npz", clean, {"seed": CFG.split_seed})
COUNTS = pd.DataFrame(counts); MEMBER = pd.concat(member, ignore_index=True)
COUNTS.to_csv(RESULTS / "audit" / "partition_and_duplicate_audit.csv", index=False)
pd.concat(inter).to_csv(RESULTS / "audit" / "duplicate_intersections.csv", index=False)
pd.concat(recon).to_csv(RESULTS / "audit" / "independent_split_reconstruction.csv", index=False)
MEMBER.to_csv(RESULTS / "audit" / "split_membership_sha256.csv.gz", index=False)
S.within_partition_duplicates(MEMBER).to_csv(RESULTS / "audit" / "within_partition_duplicates.csv", index=False)
fp = S.split_fingerprints(MEMBER)
fp_path = RESULTS / "manifest" / "split_fingerprints.json"
if fp_path.exists():
    old = json.load(open(fp_path))
    bad = [k for k in fp if k in old and old[k] != fp[k]]
    assert not bad, f"Split membership changed since the previous session: {bad}"
json.dump(fp, open(fp_path, "w"), indent=2)
display(COUNTS)
if (COUNTS.cross_label_hash_conflicts_after > 0).any():
    print("WARNING: identical images with different labels remain (e.g. inside the official test set).",
          "Report them; they are not removed from the test set.")
'''),
    md(r'''
## 3. Development runs (epoch selection on `fit_val`, diagnostics on `diag`)
'''),
    code(r'''
def budget_left(expected_minutes):
    used_h = (time.time() - SESSION_START) / 3600
    return used_h + expected_minutes / 60 < TIME_BUDGET_HOURS

def last_duration(kind):
    df = STORE.load_all(kind)
    return float(df["train_seconds"].max() / 60) if len(df) and "train_seconds" in df else 30.0

STOPPED_EARLY = False
for ds in RUN_DATASETS:
    s = SPLITS[ds]
    for seed in CFG.seeds:
        if STORE.done("dev", ds, seed):
            continue
        if not budget_left(last_duration("dev") * 1.2):
            STOPPED_EARLY = True; print("Time budget reached; re-run with this output attached."); break
        print(f"\n=== DEVELOPMENT {ds} seed={seed} ===")
        reset(seed, CFG)
        model = build_model(MD, seed=seed, img_size=CFG.img_size, loss_weights=CFG.loss_weights,
                            prototype_margin=CFG.prototype_margin)
        hist, best, secs = fit_development(model, s, CFG, seed, verbose=2)
        hist.to_csv(RESULTS / "histories" / f"development_{ds}_seed{seed}.csv", index=False)
        model.save_weights(str(RESULTS / "models" / f"DEV_{ds}_seed{seed}.weights.h5"))
        out = predict(model, s["X_diag"])
        PredictionSet(s["y_diag"], out["letter"], {"gate": out["gate"], "entropy": out["entropy"]},
                      {"dataset": ds, "seed": seed, "partition": "diag", "variant": "full"}
                      ).save_npz(RESULTS / "predictions" / f"diag_{ds}_seed{seed}.npz")
        m = M.metric_bundle(s["y_diag"], out["letter"])
        STORE.save({"dataset": ds, "seed": seed, "best_epoch": best, "epochs_run": len(hist),
                    "best_fit_val_accuracy": float(hist["val_letter_accuracy"].max()),
                    "diag_accuracy": m["accuracy"], "diag_macro_f1": m["macro_f1"],
                    "diag_balanced_accuracy": m["balanced_accuracy"], "train_seconds": secs}, "dev", ds, seed)
        del model
    if STOPPED_EARLY:
        break
DEV = STORE.load_all("dev")
display(DEV)
'''),
    code(r'''
# Lock the epoch count per dataset once all development seeds are complete.
lock_path = RESULTS / "manifest" / "locked_epochs.json"
LOCKED = json.load(open(lock_path)) if lock_path.exists() else {}
for ds in RUN_DATASETS:
    q = DEV[DEV.dataset == ds] if len(DEV) else DEV
    if len(q) == len(CFG.seeds):
        epochs = int(np.floor(np.median(q.best_epoch) + 0.5))
        if ds in LOCKED and LOCKED[ds] != epochs:
            raise AssertionError(f"Locked epochs for {ds} changed: {LOCKED[ds]} -> {epochs}")
        LOCKED[ds] = epochs
json.dump(LOCKED, open(lock_path, "w"), indent=2)
print("Locked epochs:", LOCKED)
'''),
    md(r'''
## 4. Locked retraining and the single use of the official test set
'''),
    code(r'''
for ds in RUN_DATASETS:
    if ds not in LOCKED or STOPPED_EARLY:
        print(f"{ds}: development incomplete; final runs postponed."); continue
    s = SPLITS[ds]; Xfull, yfull = merge_development(s); epochs = LOCKED[ds]
    for seed in CFG.seeds:
        if STORE.done("final", ds, seed):
            continue
        if not budget_left(last_duration("final") * 1.2):
            STOPPED_EARLY = True; print("Time budget reached; re-run with this output attached."); break
        print(f"\n### LOCKED FINAL {ds} seed={seed} epochs={epochs}")
        reset(seed, CFG)
        model = build_model(MD, seed=seed, img_size=CFG.img_size, loss_weights=CFG.loss_weights,
                            prototype_margin=CFG.prototype_margin)
        hist, secs = fit_locked(model, Xfull, yfull, epochs, CFG, seed, verbose=2)
        hist.to_csv(RESULTS / "histories" / f"final_{ds}_seed{seed}.csv", index=False)
        model.save_weights(str(RESULTS / "models" / f"FINAL_{ds}_seed{seed}.weights.h5"))
        raw = predict(model, s["X_test"]); tta = predict_tta(model, s["X_test"], CFG.tta_shifts)
        np.savez_compressed(RESULTS / "predictions" / f"test_{ds}_seed{seed}.npz",
            y_true=s["y_test"], raw_probs=raw["letter"], tta_probs=tta["letter"],
            gate=raw["gate"], learned_gate=raw["learned_gate"], entropy=raw["entropy"],
            tta_gate=tta["gate"], tta_entropy=tta["entropy"])
        STORE.save({"dataset": ds, "seed": seed, "locked_epochs": epochs, "train_seconds": secs,
                    "raw_accuracy": float(np.mean(raw["letter"].argmax(1) == s["y_test"])),
                    "tta_accuracy": float(np.mean(tta["letter"].argmax(1) == s["y_test"])),
                    **count_parameters(model)}, "final", ds, seed)
        del model
    if STOPPED_EARLY:
        break
FINAL = STORE.load_all("final"); display(FINAL)
'''),
    md(r'''
## 5. Seed ensembles and standardised reports
Primary result: mean ± SD of **raw single-model** accuracy over seeds. Seed ensembles (raw and TTA)
are secondary. All metrics are computed from the saved prediction files, so notebook 04 can
re-derive them exactly.
'''),
    code(r'''
def load_seed(ds, seed, mode):
    z = np.load(RESULTS / "predictions" / f"test_{ds}_seed{seed}.npz")
    return PredictionSet(z["y_true"], z[f"{mode}_probs"],
                         {"gate": z["gate" if mode == "raw" else "tta_gate"],
                          "entropy": z["entropy" if mode == "raw" else "tta_entropy"]},
                         {"dataset": ds, "seed": seed, "inference": mode})

complete = [ds for ds in RUN_DATASETS if len(FINAL) and (FINAL.dataset == ds).sum() == len(CFG.seeds)]
per_seed, ens_rows, boot_rows, struct_rows = [], [], [], []
for ds in complete:
    for mode in ["raw", "tta"]:
        sets = [load_seed(ds, sd, mode) for sd in CFG.seeds]
        for sd, ps in zip(CFG.seeds, sets):
            per_seed.append({"dataset": ds, "inference": mode, "seed": sd, **M.metric_bundle(ps.y_true, ps.probs)})
            evaluate_predictions(ps, RESULTS / "reports" / f"{ds}_seed{sd}_{mode}", MD, bootstrap_reps=0)
        ens = PredictionSet(sets[0].y_true, np.mean([p.probs for p in sets], 0), {},
                            {"dataset": ds, "inference": f"seed_ensemble_{mode}", "seeds": list(CFG.seeds)})
        path = RESULTS / "predictions" / f"ensemble_{ds}_seed_ensemble_{mode}.npz"
        ens.save_npz(path); ens = PredictionSet.load_npz(path)          # evaluate exactly what is stored
        ens.save_csv(RESULTS / "predictions" / f"ensemble_{ds}_seed_ensemble_{mode}_probs.csv")
        rep = evaluate_predictions(ens, RESULTS / "reports" / f"{ds}_ensemble_{mode}", MD,
                                   CFG.bootstrap_reps, seed=20261107 + RUN_DATASETS.index(ds))
        ens_rows.append({"dataset": ds, "inference": f"seed_ensemble_{mode}", **rep["summary"]["metrics"]})
        b = rep["bootstrap_ci"].assign(dataset=ds, inference=f"seed_ensemble_{mode}"); boot_rows.append(b)
        st = rep["structural_summary"].assign(dataset=ds, inference=f"seed_ensemble_{mode}"); struct_rows.append(st)

if complete:
    PER_SEED = pd.DataFrame(per_seed); PER_SEED.to_csv(RESULTS / "per_seed_metrics.csv", index=False)
    SEED_SUMMARY = M.seed_summary(PER_SEED, by=("dataset", "inference"))
    SEED_SUMMARY.to_csv(RESULTS / "seed_summary_mean_sd.csv", index=False)
    ENSEMBLE = pd.DataFrame(ens_rows); ENSEMBLE.to_csv(RESULTS / "ensemble_metrics.csv", index=False)
    BOOT = pd.concat(boot_rows); BOOT.to_csv(RESULTS / "bootstrap_ci.csv", index=False)
    STRUCT = pd.concat(struct_rows); STRUCT.to_csv(RESULTS / "structural_error_summary.csv", index=False)
    display(SEED_SUMMARY.round(5)); display(ENSEMBLE.round(5)); display(BOOT.round(5))
    display(STRUCT.pivot_table(index="relation", columns=["dataset", "inference"], values="share_of_errors").round(4))
'''),
    code(r'''
# Pairwise agreement between seed models and gate diagnostics (descriptive).
agree, gates = [], []
for ds in complete:
    for mode in ["raw", "tta"]:
        P = {sd: load_seed(ds, sd, mode) for sd in CFG.seeds}
        for i, a in enumerate(CFG.seeds):
            for b in CFG.seeds[i + 1:]:
                pa, pb, y = P[a].y_pred, P[b].y_pred, P[a].y_true
                agree.append({"dataset": ds, "inference": mode, "seed_a": a, "seed_b": b,
                              "prediction_agreement": float(np.mean(pa == pb)),
                              "both_correct": float(np.mean((pa == y) & (pb == y))),
                              "a_correct_b_wrong": float(np.mean((pa == y) & (pb != y))),
                              "a_wrong_b_correct": float(np.mean((pa != y) & (pb == y)))})
    for sd in CFG.seeds:
        p = load_seed(ds, sd, "raw")
        gates.append(M.gate_summary(p.y_true, p.probs, p.extras["gate"], p.extras["entropy"]
                                    ).assign(dataset=ds, seed=sd))
if complete:
    pd.DataFrame(agree).to_csv(RESULTS / "pairwise_seed_agreement.csv", index=False)
    GATES = pd.concat(gates); GATES.to_csv(RESULTS / "gate_diagnostics.csv", index=False)
    display(GATES[GATES.group.isin(["correct", "incorrect", "low_entropy_q1", "high_entropy_q4"])].round(4))
'''),
    md("## 6. Figures (descriptive; never used for model selection)"),
    code(r'''
if complete:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    q = PER_SEED[PER_SEED.inference == "raw"]
    for ds in complete:
        r = q[q.dataset == ds]; axes[0].plot(r.seed.astype(str), r.accuracy, "o-", label=ds)
    axes[0].set_title("Raw single-model test accuracy per seed"); axes[0].legend(); axes[0].set_xlabel("seed")
    for ds in complete:
        b = pd.read_csv(RESULTS / "reports" / f"{ds}_ensemble_raw" / "calibration_bins.csv").dropna()
        axes[1].plot(b.mean_confidence, b.accuracy, "o-", label=ds)
    axes[1].plot([0, 1], [0, 1], "k--", lw=.8); axes[1].set_title("Reliability (raw ensemble)")
    axes[1].set_xlabel("confidence"); axes[1].set_ylabel("accuracy"); axes[1].legend()
    p = load_seed(complete[0], CFG.seeds[0], "raw")
    axes[2].scatter(p.extras["entropy"], p.extras["gate"], s=4, alpha=.3)
    axes[2].set_title(f"Gate vs preliminary entropy ({complete[0]}, seed {CFG.seeds[0]})")
    axes[2].set_xlabel("normalised entropy"); axes[2].set_ylabel("gate alpha")
    plt.tight_layout()
    for ext in ["pdf", "png"]:
        plt.savefig(RESULTS / "figures" / f"core_summary.{ext}", dpi=200, bbox_inches="tight")
    plt.show()
'''),
    md("## 7. Manifest and manuscript tables"),
    code(r'''
status = {ds: {"dev_done": int((DEV.dataset == ds).sum()) if len(DEV) else 0,
               "final_done": int((FINAL.dataset == ds).sum()) if len(FINAL) else 0,
               "seeds_configured": len(CFG.seeds)} for ds in RUN_DATASETS}
manifest = {
    "project": "AmbiGlyph-Net", "notebook": "01_core_training_evaluation",
    "software_version": ambiglyphnet.__version__, "smoke_test": SMOKE_TEST,
    "complete": all(v["final_done"] == v["seeds_configured"] for v in status.values()),
    "status": status, "config": CFG.to_dict(), "locked_epochs": LOCKED,
    "datasets": RUN_DATASETS, "class_names": MD.names,
    "test_used_for_model_selection": False,
    "protocol": ("stratified development split; exact-image de-duplication of development partitions; "
                 "fit-validation epoch selection; diagnostic-only check; median-epoch locking; "
                 "locked retraining on all development data; single official-test evaluation"),
    "notes": ["Bootstrap intervals resample images, not writers.",
              "Singleton skeleton families are excluded from the sibling-margin term.",
              "Primary result = mean +/- SD of raw single-model accuracy; ensembles are secondary."],
    "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
json.dump(manifest, open(RESULTS / "run_manifest.json", "w"), indent=2, default=str)
print(json.dumps(status, indent=1), "\ncomplete:", manifest["complete"])

if complete:
    lines = ["# AmbiGlyph-Net — tables generated from this run\n"]
    t = SEED_SUMMARY[SEED_SUMMARY.inference == "raw"]
    lines.append("## Primary: raw single-model test accuracy (mean ± SD over seeds)\n")
    lines.append("| Dataset | n seeds | Accuracy (%) | Macro-F1 (%) | Balanced acc. (%) |\n|---|---|---|---|---|")
    for _, r in t.iterrows():
        lines.append(f"| {r.dataset} | {r.n_seeds} | {100*r.accuracy_mean:.2f} ± {100*r.accuracy_sd:.2f} | "
                     f"{100*r.macro_f1_mean:.2f} ± {100*r.macro_f1_sd:.2f} | "
                     f"{100*r.balanced_accuracy_mean:.2f} ± {100*r.balanced_accuracy_sd:.2f} |")
    lines.append("\n## Secondary: seed ensembles (95% image-bootstrap CI for accuracy)\n")
    lines.append("| Dataset | Inference | Accuracy (%) | 95% CI | Log loss | Brier | ECE-15 |\n|---|---|---|---|---|---|---|")
    for _, r in ENSEMBLE.iterrows():
        b = BOOT[(BOOT.dataset == r.dataset) & (BOOT.inference == r.inference) & (BOOT.metric == "accuracy")].iloc[0]
        lines.append(f"| {r.dataset} | {r.inference} | {100*r.accuracy:.2f} | {100*b.ci_low:.2f}–{100*b.ci_high:.2f} | "
                     f"{r.log_loss:.4f} | {r.brier:.4f} | {r.ece_15:.4f} |")
    lines.append("\n## Structural composition of seed-ensemble errors: count (share of errors)\n")
    cols = [(d, i) for d in complete for i in ["seed_ensemble_raw", "seed_ensemble_tta"]]
    lines.append("| Relation | " + " | ".join(f"{d} {i.split('_')[-1]}" for d, i in cols) + " |")
    lines.append("|---" * (len(cols) + 1) + "|")
    for rel in STRUCT.relation.unique():
        cells = []
        for d, i in cols:
            r = STRUCT[(STRUCT.dataset == d) & (STRUCT.inference == i) & (STRUCT.relation == rel)].iloc[0]
            cells.append(f"{int(r['count'])} ({100*r.share_of_errors:.2f}%)" if pd.notna(r.share_of_errors) else f"{int(r['count'])}")
        lines.append(f"| {rel} | " + " | ".join(cells) + " |")
    (RESULTS / "paper_tables.md").write_text("\n".join(lines))
    print("\n".join(lines))
'''),
    md(r'''
## Reporting safeguards
- Report the numbers produced by this run; never carry over draft values.
- Primary = raw single-model mean ± SD; ensembles/TTA are secondary.
- Intervals are image-level, not writer-level. No writer-independent claim without writer IDs.
- Component claims (gate, prototypes, sibling loss, auxiliary heads) require notebook 02.
- If the official test sets were inspected in earlier project iterations, say so in the paper.
'''),
])

# =============================================================== 02 ABLATIONS
save("02_Baselines_Ablations.ipynb", [
    md(r'''
# AmbiGlyph-Net 02 — Controlled internal baselines and ablations (development data only)

All variants use **the exact split files written by notebook 01**, the same encoder, augmentation,
optimiser and seeds. They differ only in the gating / classifier / loss mechanism. Evaluation uses
`diag` only; the official test set is not touched. Runs are resumable exactly as in notebook 01.

**Attach notebook 01's output as an input.** The `full` variant reuses the identical development
runs of notebook 01 (same seeds and configuration), which saves GPU time.

These are internal ablations, not comparisons with independently optimised external architectures.
'''),
    code(SETUP),
    code(COMMON_IMPORTS + r'''
CORE = locate_results(CORE_RESULTS_NAME, roots=[WORK, *INPUT_ROOTS])
core_manifest = json.load(open(CORE / "run_manifest.json"))
CFG = ProtocolConfig.from_dict(core_manifest["config"])
ABLATION_SEEDS = (42, 123, 777)          # >= 5 preferable for inferential claims
VARIANTS = ablation_variants(CFG.loss_weights)
ALL = list(VARIANTS)
# RUN_PLAN: datasets in execution order -> variants to run. Finished runs are skipped
# (attach this notebook's previous output to resume). Hijja2 runs take ~40 min each, so
# only the variants that test the gate/classifier are planned for it by default.
RUN_PLAN = {
    "AHCD": ALL,
    "HMBD": ALL,
    "Hijja2": ["residual_cnn_ce", "global_local_fixed_gate_ce", "global_local_learned_gate_ce",
               "global_only_prototype", "fixed_gate_full", "full"],
}
if core_manifest.get("smoke_test"):      # pipeline check only
    ABLATION_SEEDS = tuple(CFG.seeds)
    RUN_PLAN = {ds: ["residual_cnn_ce", "no_preliminary_supervision", "full"] for ds in core_manifest["datasets"]}
RUN_PLAN = {ds: v for ds, v in RUN_PLAN.items() if ds in core_manifest["datasets"]}
RUN_DATASETS = list(RUN_PLAN)
RUN_VARIANTS = [v for v in ALL if any(v in vs for vs in RUN_PLAN.values())]
TIME_BUDGET_HOURS = 11.0
OUT = WORK / ("ambiglyph_ablation_results" + ("_SMOKE" if core_manifest.get("smoke_test") else ""))
(OUT / "runs").mkdir(parents=True, exist_ok=True); (OUT / "predictions").mkdir(exist_ok=True)
resume_from_inputs(OUT, roots=INPUT_ROOTS)
SPLITS = {ds: S.load_split(CORE / "splits" / f"{ds}_split.npz") for ds in RUN_DATASETS}
print("Core results:", CORE, "| seeds:", ABLATION_SEEDS)
for ds, vs in RUN_PLAN.items():
    print(f"  {ds}: {len(vs)} variants")
SESSION_START = time.time()
'''),
    code(r'''
from ambiglyphnet.keras import RunStore, build_model, fit_development, predict, reset
STORE = RunStore(OUT / "runs")
STOPPED_EARLY = False
already = len(list((OUT / "runs").glob("ablation_*.json")))
print(f"{already} ablation runs already complete (resumed or reused)")

def _minutes(ds):
    q = STORE.load_all("ablation")
    if len(q) and "train_seconds" in q:
        q = q[(q.dataset == ds) & q.train_seconds.notna()]
        if len(q):
            return float(q.train_seconds.max() / 60)
    return {"Hijja2": 55.0}.get(ds, 20.0)

for ds in RUN_DATASETS:
    s = SPLITS[ds]
    for variant in sorted(RUN_PLAN[ds], key=lambda v: v != "full"):   # "full" is reused: free
        for seed in ABLATION_SEEDS:
            if STORE.done("ablation", ds, seed, variant):
                continue
            used_h = (time.time() - SESSION_START) / 3600
            if variant != "full" and used_h + 1.15 * _minutes(ds) / 60 > TIME_BUDGET_HOURS:
                STOPPED_EARLY = True
                break
            core_diag = CORE / "predictions" / f"diag_{ds}_seed{seed}.npz"
            core_rec = CORE / "runs" / f"dev_{ds}_full_seed{seed}.json"
            if variant == "full" and core_diag.exists() and core_rec.exists():
                ps = PredictionSet.load_npz(core_diag); rec = json.load(open(core_rec))
                best, reused = rec["best_epoch"], True
                gate_mean = float(ps.extras["gate"].mean())
            else:
                print(f"\n=== {ds} | {variant} | seed {seed} ===")
                reset(seed, CFG)
                model = build_model(MD, seed=seed, img_size=CFG.img_size,
                                    prototype_margin=CFG.prototype_margin, **VARIANTS[variant])
                hist, best, secs = fit_development(model, s, CFG, seed, verbose=2)
                out = predict(model, s["X_diag"])
                ps = PredictionSet(s["y_diag"], out["letter"], {"gate": out["gate"], "entropy": out["entropy"]})
                ps.save_npz(OUT / "predictions" / f"diag_{ds}_{variant}_seed{seed}.npz")
                reused, gate_mean = False, float(out["gate"].mean()); del model
            m = M.metric_bundle(ps.y_true, ps.probs)
            STORE.save({"dataset": ds, "variant": variant, "seed": seed, "best_epoch": best,
                        "reused_core_dev_run": reused, "mean_gate": gate_mean,
                        "train_seconds": None if reused else secs,
                        **{f"diag_{k}": v for k, v in m.items()}}, "ablation", ds, seed, variant)
        if STOPPED_EARLY:
            break
    if STOPPED_EARLY:
        break
AB = STORE.load_all("ablation"); AB.to_csv(OUT / "ablation_seed_results.csv", index=False)
planned = sum(len(v) for v in RUN_PLAN.values()) * len(ABLATION_SEEDS)
done = sum(STORE.done("ablation", ds, sd, v) for ds, vs in RUN_PLAN.items() for v in vs for sd in ABLATION_SEEDS)
print(f"\nPlanned runs complete: {done}/{planned}")
if STOPPED_EARLY:
    print("Time budget reached: the summary below is PARTIAL. Save this version, attach its output "
          "together with notebook 01's output, and run again to continue.")
'''),
    code(r'''
metrics = ["diag_accuracy", "diag_macro_f1", "diag_balanced_accuracy", "diag_log_loss", "diag_ece_15"]
if not len(AB):
    AB = pd.DataFrame(columns=["dataset", "variant", "seed", "mean_gate", *metrics])
SUMMARY = (AB.groupby(["dataset", "variant"])
             .agg(n_seeds=("seed", "count"), **{f"{m}_mean": (m, "mean") for m in metrics},
                  **{f"{m}_sd": (m, "std") for m in metrics[:3]}, mean_gate=("mean_gate", "mean"))
             .reset_index().sort_values(["dataset", "diag_macro_f1_mean"], ascending=[True, False]))
SUMMARY.to_csv(OUT / "ablation_summary.csv", index=False); display(SUMMARY.round(5))

CONTRASTS = pd.concat([ST.paired_seed_contrasts(AB[AB.dataset == ds], "full", m).assign(dataset=ds)
                       for ds in RUN_DATASETS for m in metrics[:3]], ignore_index=True)
CONTRASTS.to_csv(OUT / "paired_seed_contrasts_descriptive.csv", index=False)
display(CONTRASTS.round(5))

# Image-level paired comparison on diag (seed-ensembled per variant), Holm-adjusted per dataset.
rows = []
for ds in RUN_DATASETS:
    def ens(v):
        files = [(CORE / "predictions" / f"diag_{ds}_seed{sd}.npz") if v == "full" and
                 (CORE / "predictions" / f"diag_{ds}_seed{sd}.npz").exists()
                 else OUT / "predictions" / f"diag_{ds}_{v}_seed{sd}.npz" for sd in ABLATION_SEEDS]
        files = [f for f in files if f.exists()]
        if len(files) != len(ABLATION_SEEDS):
            return None
        sets = [PredictionSet.load_npz(f) for f in files]
        return PredictionSet(sets[0].y_true, np.mean([p.probs for p in sets], 0))
    full = ens("full")
    if full is None:
        continue
    for v in RUN_PLAN[ds]:
        if v == "full" or (e := ens(v)) is None:
            continue
        r = compare_predictions(full, e, None, MD, reps=5000, seed=7, name_a="full", name_b=v)
        acc = r["paired_bootstrap"].query("metric == 'accuracy'").iloc[0]
        rows.append({"dataset": ds, "contrast": f"full_vs_{v}", "delta_accuracy": acc.delta_a_minus_b,
                     "ci_low": acc.ci_low, "ci_high": acc.ci_high, **r["mcnemar"]})
PAIRED = pd.DataFrame(rows)
if len(PAIRED):
    PAIRED["holm_p"] = PAIRED.groupby("dataset").p_value.transform(lambda p: ST.holm(p.to_numpy()))
    PAIRED.to_csv(OUT / "paired_image_level_full_vs_variants_diag.csv", index=False); display(PAIRED.round(5))
json.dump({"notebook": "02_controlled_ablations", "official_test_used": False,
           "complete": not STOPPED_EARLY and done == planned, "runs_done": done, "runs_planned": planned,
           "run_plan": RUN_PLAN,
           "seeds": list(ABLATION_SEEDS), "variants": RUN_VARIANTS, "core_results": str(CORE),
           "selection": "fit_val accuracy; diag used only after epoch selection",
           "warning": "Few seeds: seed-level tests are descriptive. Image-level tests ignore writer clustering."},
          open(OUT / "ablation_manifest.json", "w"), indent=2)
'''),
])

# =============================================================== 03 ROBUSTNESS
save("03_Robustness_Computational_Profile.ipynb", [
    md(r'''
# AmbiGlyph-Net 03 — Synthetic stress tests and computational profile

Uses the locked final models of notebook 01 (attach its output). Perturbations are fixed in
advance (`ambiglyphnet.robustness.PERTURBATIONS`). Results are post-hoc diagnostics and must not
be used to tune the submitted model; synthetic perturbations are not real-world robustness evidence.
'''),
    code(SETUP),
    code(COMMON_IMPORTS + r'''
from ambiglyphnet.robustness import PERTURBATIONS
from ambiglyphnet.keras import count_parameters, load_trained, measure_latency, predict, predict_tta
CORE = locate_results(CORE_RESULTS_NAME, roots=[WORK, *INPUT_ROOTS])
man = json.load(open(CORE / "run_manifest.json"))
assert man["complete"], "Core run incomplete: finish notebook 01 first."
CFG = ProtocolConfig.from_dict(man["config"])
OUT = WORK / "ambiglyph_robustness_results"; OUT.mkdir(parents=True, exist_ok=True)
SPLITS = {ds: S.load_split(CORE / "splits" / f"{ds}_split.npz") for ds in man["datasets"]}
import tensorflow as tf
HAS_GPU = bool(tf.config.list_physical_devices("GPU"))
# Works on CPU (Accelerator: None, no GPU quota). On CPU the 5-shift TTA (5x cost) is skipped
# by default: raw seed-ensemble predictions only (about 2-3 h on Kaggle CPU for 3 datasets).
RUN_TTA = HAS_GPU
print("GPU:", HAS_GPU, "| TTA:", RUN_TTA)
'''),
    code(r'''
rows = []
for ds, s in SPLITS.items():
    models = [load_trained(CORE / "models" / f"FINAL_{ds}_seed{sd}.weights.h5", MD, sd, CFG,
                           loss_weights=CFG.loss_weights) for sd in CFG.seeds]
    for name, fn in PERTURBATIONS.items():
        Xp = fn(s["X_test"]); y = s["y_test"]
        raw = np.mean([predict(m, Xp)["letter"] for m in models], 0)
        modes = [("raw_ensemble", raw)]
        if RUN_TTA:
            modes.append(("tta_ensemble", np.mean([predict_tta(m, Xp, CFG.tta_shifts)["letter"] for m in models], 0)))
        for mode, p in modes:
            b = M.metric_bundle(y, p)
            rows.append({"dataset": ds, "perturbation": name, "inference": mode,
                         **{k: b[k] for k in ["accuracy", "macro_f1", "balanced_accuracy", "log_loss", "ece_15"]},
                         "mean_confidence": float(p.max(1).mean()),
                         "mean_normalized_entropy": b["mean_normalized_entropy"]})
        print(ds, f"{name:26s}", "  ".join(f"{r['inference']} {r['accuracy']:.4f}" for r in rows[-len(modes):]), flush=True)
    del models
ROB = pd.DataFrame(rows)
clean = ROB[ROB.perturbation == "clean"].set_index(["dataset", "inference"]).accuracy
ROB["accuracy_drop_pp"] = 100 * (ROB.set_index(["dataset", "inference"]).index.map(clean) - ROB.accuracy)
ROB.to_csv(OUT / "robustness_results.csv", index=False); display(ROB.round(4))

fig, ax = plt.subplots(figsize=(10, 4))
for ds in SPLITS:
    q = ROB[(ROB.dataset == ds) & (ROB.inference == "raw_ensemble") & (ROB.perturbation != "clean")]
    ax.plot(q.perturbation, q.accuracy_drop_pp, "o-", label=ds)
ax.set_ylabel("accuracy drop vs clean (pp)"); ax.tick_params(axis="x", rotation=70); ax.legend()
plt.tight_layout(); plt.savefig(OUT / "robustness_drop.pdf", bbox_inches="tight"); plt.show()
'''),
    code(r'''
import tensorflow as tf
prof = []
for ds, s in SPLITS.items():
    for sd in CFG.seeds:
        w = CORE / "models" / f"FINAL_{ds}_seed{sd}.weights.h5"
        m = load_trained(w, MD, sd, CFG, loss_weights=CFG.loss_weights)
        for bs in (1, 256):
            X = s["X_test"][:256 if bs == 256 else 64]
            prof.append({"dataset": ds, "seed": sd, **count_parameters(m),
                         "weight_file_mb": w.stat().st_size / 2**20, **measure_latency(m, X, bs, reps=5)})
        del m
PROFILE = pd.DataFrame(prof); PROFILE.to_csv(OUT / "computational_profile.csv", index=False)
display(PROFILE.groupby(["batch_size"]).agg(params=("total_parameters", "first"),
        ms_per_image_median=("median_ms_per_image", "median"), weight_mb=("weight_file_mb", "first")))
json.dump({"tensorflow": tf.__version__, "gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
           "device": "GPU" if HAS_GPU else f"CPU ({os.cpu_count()} cores)", "tta_evaluated": RUN_TTA,
           "notes": ["Latency includes Keras predict overhead and depends on device, batch size and warm-up.",
                     "FLOPs/MACs are not estimated here; do not report them without a profiler."]},
          open(OUT / "profile_environment.json", "w"), indent=2)
'''),
])

# =============================================================== 04 POSTHOC
save("04_Posthoc_Integrity.ipynb", [
    md(r'''
# AmbiGlyph-Net 04 — Post-hoc integrity checks (CPU is enough)

Re-derives every headline number from the saved prediction files and asserts agreement with the
tables written by notebook 01; adds per-class reports, ranked confusions, gate analysis over all
seeds, and an automatically evaluated submission checklist.
'''),
    code(SETUP),
    code(COMMON_IMPORTS + r'''
CORE = locate_results(CORE_RESULTS_NAME, roots=[WORK, *INPUT_ROOTS])
man = json.load(open(CORE / "run_manifest.json"))
SEEDS, DATASETS = man["config"]["seeds"], man["datasets"]
OUT = CORE if os.access(CORE, os.W_OK) else WORK / "ambiglyph_posthoc_results"
OUT = OUT / "posthoc"; OUT.mkdir(parents=True, exist_ok=True)
print("Core:", CORE, "| complete:", man["complete"], "| seeds:", SEEDS)
'''),
    md("## 1. Recompute and assert headline metrics"),
    code(r'''
stored = pd.read_csv(CORE / "ensemble_metrics.csv").set_index(["dataset", "inference"])
rows = []
for ds in DATASETS:
    for mode in ["raw", "tta"]:
        inf = f"seed_ensemble_{mode}"
        ps = PredictionSet.load_npz(CORE / "predictions" / f"ensemble_{ds}_{inf}.npz").validate(MD)
        # the ensemble file must equal the mean of the per-seed files
        z = [np.load(CORE / "predictions" / f"test_{ds}_seed{s}.npz") for s in SEEDS]
        assert all(np.array_equal(zz["y_true"], ps.y_true) for zz in z), "test ordering differs across seeds"
        assert np.allclose(np.mean([zz[f"{mode}_probs"] for zz in z], 0), ps.probs, atol=1e-6)
        got = M.metric_bundle(ps.y_true, ps.probs)
        for k in ["accuracy", "macro_f1", "balanced_accuracy", "log_loss", "brier", "ece_15"]:
            rows.append({"dataset": ds, "inference": inf, "metric": k, "recomputed": got[k],
                         "stored": stored.loc[(ds, inf), k],
                         "abs_diff": abs(got[k] - stored.loc[(ds, inf), k])})
CONS = pd.DataFrame(rows); CONS["pass"] = CONS.abs_diff < 1e-9
CONS.to_csv(OUT / "metric_consistency_checks.csv", index=False); display(CONS)
assert CONS["pass"].all(), "Stored metrics do not match the saved probability arrays."
'''),
    md("## 2. Per-class performance and ranked confusion pairs"),
    code(r'''
for ds in DATASETS:
    ps = PredictionSet.load_npz(CORE / "predictions" / f"ensemble_{ds}_seed_ensemble_raw.npz")
    pc = M.per_class_report(ps.y_true, ps.y_pred, MD); pc.to_csv(OUT / f"{ds}_per_class.csv", index=False)
    cp = M.confusion_pairs(ps.y_true, ps.y_pred, MD); cp.to_csv(OUT / f"{ds}_ranked_confusions.csv", index=False)
    print(ds, "— lowest-F1 classes and top confusion pairs (raw ensemble)")
    display(pc.nsmallest(6, "f1")[["name", "family", "support", "precision", "recall", "f1"]].round(4))
    display(cp.head(12))
    cm = M.confusion(ps.y_true, ps.y_pred, MD.num_classes)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(np.log1p(cm), cmap="Blues")
    ax.set_xticks(range(28), MD.names, rotation=90, fontsize=7); ax.set_yticks(range(28), MD.names, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{ds} confusion (log1p counts)")
    fig.colorbar(im, ax=ax); plt.tight_layout(); plt.savefig(OUT / f"{ds}_confusion.pdf", bbox_inches="tight"); plt.show()
'''),
    md(r'''
## 3. Gate diagnostics (all seeds)
The gate is a learned mixing coefficient, not a calibrated probability of ambiguity. Correlation
with entropy is descriptive and does not show that the gate improves recognition (see notebook 02).
'''),
    code(r'''
G = []
for ds in DATASETS:
    for sd in SEEDS:
        z = np.load(CORE / "predictions" / f"test_{ds}_seed{sd}.npz")
        G.append(M.gate_summary(z["y_true"], z["raw_probs"], z["gate"], z["entropy"]).assign(dataset=ds, seed=sd))
G = pd.concat(G); G.to_csv(OUT / "gate_analysis_all_seeds.csv", index=False)
display(G[G.group == "all"][["dataset", "seed", "mean_gate", "sd_gate", "spearman_entropy_gate", "spearman_p"]].round(4))
display(G[G.group != "all"].groupby(["dataset", "group"])[["mean_gate", "accuracy"]].mean().round(4))
'''),
    md("## 4. Automatically evaluated submission checklist"),
    code(r'''
src = json.load(open(CORE / "manifest" / "data_source_manifest.json"))
audit = pd.read_csv(CORE / "audit" / "partition_and_duplicate_audit.csv")
recon = pd.read_csv(CORE / "audit" / "independent_split_reconstruction.csv")
chk = [
    ("All configured seeds completed", man["complete"]),
    ("Not a smoke-test run", not man.get("smoke_test", False)),
    ("Official test not used for model selection", man["test_used_for_model_selection"] is False),
    ("Stored metrics reproduce from prediction files", bool(CONS["pass"].all())),
    ("Split recipe independently reconstructed", bool(recon.same_membership.all())),
    ("No cross-partition exact duplicates after cleaning",
     bool(pd.read_csv(CORE / "audit" / "duplicate_intersections.csv").query("stage=='after'").exact_hash_intersection.sum() == 0)),
    ("No cross-label identical images remain", bool((audit.cross_label_hash_conflicts_after == 0).all())),
    ("Every official test set contains all 28 classes",
     bool(audit.test_classes_missing.fillna("").astype(str).str.len().eq(0).all())),
]
CHECK = pd.DataFrame(chk, columns=["check", "pass"])
manual = ["Class mapping visually verified (label_orientation_check.png)",
          "Hijja2 excluded counts reported in the paper: " +
          str({k: src.get('Hijja2', {}).get(f'{k}_labels', {}).get('excluded_outside_class_space') for k in ['train', 'test']}),
          "Prior inspection of official test sets disclosed", "Ablation evidence supports every component claim",
          "Writer-level uncertainty discussed (no writer IDs available)"]
CHECK = pd.concat([CHECK, pd.DataFrame({"check": manual, "pass": "MANUAL"})], ignore_index=True)
CHECK.to_csv(OUT / "submission_checklist.csv", index=False); display(CHECK)
'''),
])

# =============================================================== 05 STATS
save("05_Paired_Statistical_Analysis.ipynb", [
    md(r'''
# AmbiGlyph-Net 05 — Paired statistical analysis (CPU is enough)

Paired comparisons on identical test images: McNemar (exact when < 25 discordant pairs) and paired
image bootstrap, Holm-adjusted across datasets. These methods do not model writer clustering; do not
infer writer IDs from row order or labels.
'''),
    code(SETUP),
    code(COMMON_IMPORTS + r'''
CORE = locate_results(CORE_RESULTS_NAME, roots=[WORK, *INPUT_ROOTS])
man = json.load(open(CORE / "run_manifest.json")); SEEDS, DATASETS = man["config"]["seeds"], man["datasets"]
OUT = WORK / "ambiglyph_statistics"; OUT.mkdir(parents=True, exist_ok=True)
REPS = 10000
'''),
    code(r'''
rows, boots = [], []
for i, ds in enumerate(DATASETS):
    tta = PredictionSet.load_npz(CORE / "predictions" / f"ensemble_{ds}_seed_ensemble_tta.npz")
    raw = PredictionSet.load_npz(CORE / "predictions" / f"ensemble_{ds}_seed_ensemble_raw.npz")
    r = compare_predictions(tta, raw, OUT / f"{ds}_tta_vs_raw", MD, REPS, seed=20261109 + i,
                            name_a="tta", name_b="raw")
    rows.append({"dataset": ds, **r["mcnemar"], "prediction_agreement": r["prediction_agreement"]})
    boots.append(r["paired_bootstrap"].assign(dataset=ds))
MC = pd.DataFrame(rows); MC["holm_p"] = ST.holm(MC.p_value.to_numpy())
MC.to_csv(OUT / "mcnemar_tta_vs_raw.csv", index=False)
BOOT = pd.concat(boots); BOOT.to_csv(OUT / "paired_bootstrap_tta_vs_raw.csv", index=False)
display(MC); display(BOOT.round(6))
'''),
    code(r'''
# Ensemble vs each single seed model (raw): how much does seed averaging change predictions?
rows = []
for ds in DATASETS:
    ens = PredictionSet.load_npz(CORE / "predictions" / f"ensemble_{ds}_seed_ensemble_raw.npz")
    for sd in SEEDS:
        z = np.load(CORE / "predictions" / f"test_{ds}_seed{sd}.npz")
        single = PredictionSet(z["y_true"], z["raw_probs"])
        r = compare_predictions(ens, single, None, MD, reps=2000, seed=sd, name_a="ensemble", name_b=f"seed{sd}")
        acc = r["paired_bootstrap"].query("metric=='accuracy'").iloc[0]
        rows.append({"dataset": ds, "seed": sd, "delta_accuracy": acc.delta_a_minus_b,
                     "ci_low": acc.ci_low, "ci_high": acc.ci_high, **r["mcnemar"]})
ES = pd.DataFrame(rows); ES["holm_p"] = ST.holm(ES.p_value.to_numpy())
ES.to_csv(OUT / "ensemble_vs_single_seed.csv", index=False); display(ES.round(5))
status = {"writer_ids_available": False,
          "writer_disjoint_evaluation": "not performed: no verified writer-ID metadata supplied",
          "image_bootstrap_limitation": "does not model within-writer dependence"}
json.dump(status, open(OUT / "writer_evaluation_status.json", "w"), indent=2); print(status)
'''),
    md(r'''
**Reporting.** Give effect sizes with intervals, not p-values alone; an interval that crosses zero is
not evidence of equivalence; adjust for multiplicity; disclose any earlier inspection of the test sets.
'''),
])

# =============================================================== 06 NEAR DUP
save("06_Near_Duplicate_Candidates.ipynb", [
    md(r"""
# AmbiGlyph-Net 06 — Near-duplicate candidates for manual review (optional, CPU)

Exact duplicates are already removed and audited in notebook 01 (SHA-256). This notebook looks for
**near** duplicates (re-scans, rescaled or slightly shifted copies) across the partitions of the
exact split files saved by notebook 01.

**Method.** Each 32×32 image is mean-centred and L2-normalised; every pair of partitions is compared
exhaustively by Pearson correlation of the full pixel grid (1.0 = identical up to brightness and
contrast). Pairs with r ≥ `THRESHOLD` are listed for manual review; nothing is removed.
(Difference hashes were tried first and rejected: at 9×8 pixels small glyphs on a black background
hash almost identically, giving millions of false candidates between unrelated letters.)
"""),
    code(SETUP),
    code(COMMON_IMPORTS + r"""
from ambiglyphnet.neardup import find_similar
CORE = locate_results(CORE_RESULTS_NAME, roots=[WORK, *INPUT_ROOTS])
man = json.load(open(CORE / "run_manifest.json"))
OUT = WORK / "ambiglyph_neardup"; OUT.mkdir(parents=True, exist_ok=True)
THRESHOLD = 0.95          # candidates listed for review; 0.98 / 0.99 are also counted
SPLITS = {ds: S.load_split(CORE / "splits" / f"{ds}_split.npz") for ds in man["datasets"]}
"""),
    code(r"""
allc, summary = [], []
for ds, sp in SPLITS.items():
    for i, a in enumerate(S.PARTS):
        for b in S.PARTS[i + 1:]:
            c, best = find_similar(sp["X_" + a], sp["X_" + b], THRESHOLD)
            c.insert(0, "dataset", ds); c.insert(1, "partition_a", a); c.insert(3, "partition_b", b)
            c["label_a"] = sp["y_" + a][c.index_a.astype(int)] if len(c) else []
            c["label_b"] = sp["y_" + b][c.index_b.astype(int)] if len(c) else []
            c["same_label"] = c.label_a == c.label_b
            allc.append(c)
            summary.append({"dataset": ds, "partition_a": a, "partition_b": b,
                            "n_b": len(sp["y_" + b]), f"pairs_r>={THRESHOLD}": len(c),
                            "pairs_r>=0.98": int((c.correlation >= .98).sum()),
                            "pairs_r>=0.99": int((c.correlation >= .99).sum()),
                            "cross_label_pairs": int((~c.same_label).sum()) if len(c) else 0,
                            "best_match_median": float(np.median(best)),
                            "best_match_p99": float(np.quantile(best, .99)),
                            "best_match_max": float(best.max())})
SUMMARY = pd.DataFrame(summary); SUMMARY.to_csv(OUT / "near_duplicate_summary.csv", index=False)
display(SUMMARY.round(4))
CAND = pd.concat(allc, ignore_index=True).sort_values("correlation", ascending=False, ignore_index=True)
CAND["decision"] = ""       # duplicate_scan | transformed_copy | similar_independent | false_positive
CAND["reviewer_note"] = ""
CAND.to_csv(OUT / "near_duplicate_candidates_manual_review.csv", index=False)
print("Candidates for review:", len(CAND), "| cross-label:", int((~CAND.same_label).sum()))
"""),
    code(r"""
if len(CAND):
    show = CAND.head(24)
    fig, axes = plt.subplots(len(show), 2, figsize=(3.2, 1.5 * len(show)))
    axes = np.atleast_2d(axes)
    for r, (_, c) in enumerate(show.iterrows()):
        sp = SPLITS[c.dataset]
        for j, (part, idx, lab) in enumerate([(c.partition_a, c.index_a, c.label_a),
                                              (c.partition_b, c.index_b, c.label_b)]):
            axes[r, j].imshow(sp["X_" + part][int(idx), ..., 0], cmap="gray"); axes[r, j].axis("off")
            axes[r, j].set_title(f"{c.dataset} {part}#{int(idx)} {MD.names[int(lab)]}"
                                 + (f" r={c.correlation:.3f}" if j else ""), fontsize=5)
    plt.tight_layout(); plt.savefig(OUT / "candidate_montage.png", dpi=200); plt.show()
else:
    print("No pair reaches the threshold.")
"""),
    md(r"""
**Reporting.** Give the counts per threshold and the number of cross-label pairs. High-correlation
same-label pairs are usually repeated writing by the same writer, not copies; without writer IDs
this cannot be resolved, so mention it with the image-level (not writer-disjoint) limitation.
Never remove official test images on the basis of this list.
"""),
])
