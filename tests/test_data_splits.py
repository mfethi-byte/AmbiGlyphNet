import numpy as np
import pandas as pd
import pytest

from ambiglyphnet import data, splits


def _write_ahcd_like(root, n_train=280, n_test=56, rng=None):
    rng = rng or np.random.default_rng(1)
    for part, n in [("Train", n_train), ("Test", n_test)]:
        X = rng.integers(0, 256, (n, 1024))
        y = np.tile(np.arange(1, 29), n // 28)
        pd.DataFrame(X).to_csv(root / f"csv{part}Images {n}x1024.csv", header=False, index=False)
        pd.DataFrame(y).to_csv(root / f"csv{part}Label {n}x1.csv", header=False, index=False)
    mac = root / "__MACOSX"; mac.mkdir()
    (mac / "._csvTrainImages 280x1024.csv").write_bytes(b"\x00\x05junk")
    (root / "._csvTestImages 56x1024.csv").write_bytes(b"\x00\x05junk")


def test_find_csv_ignores_macos_and_detects_ambiguity(tmp_path):
    _write_ahcd_like(tmp_path)
    assert data.find_csv(tmp_path, ["train", "images"]).name.startswith("csvTrainImages")
    (tmp_path / "copy_train_images.csv").write_text("1")
    with pytest.raises(RuntimeError):
        data.find_csv(tmp_path, ["train", "images"])


def test_load_dataset_from_attached_input(tmp_path):
    src = tmp_path / "input" / "ahcd-csv"; src.mkdir(parents=True)
    _write_ahcd_like(src)
    ds = data.load_dataset("AHCD", tmp_path / "raw", search_roots=[tmp_path / "input"],
                           allow_download=False)
    assert ds.X_train.shape == (280, 32, 32, 1) and ds.X_train.dtype == np.uint8
    assert ds.y_train.min() == 0 and ds.y_train.max() == 27
    assert ds.info["train_labels"]["label_offset"] == 1
    raw = pd.read_csv(next(src.glob("csvTrainImages*")), header=None).to_numpy()
    assert np.array_equal(ds.X_train[0, :, :, 0], raw[0].reshape(32, 32).T)  # AHCD transpose


def test_decode_images_index_column_and_unit_range():
    rows = np.random.default_rng(0).random((5, 1024))
    with_idx = np.hstack([np.arange(5)[:, None], rows])
    X = data.decode_images(with_idx, transpose=False)
    assert X.shape == (5, 32, 32, 1) and X.max() <= 255


def test_label_offset_detection_and_hamza_exclusion():
    y, info = data.decode_labels(np.arange(1, 30).reshape(-1, 1), 28, "t")
    assert info["label_offset"] == 1 and info["excluded_outside_class_space"] == 1
    y, info = data.decode_labels(np.arange(0, 29).reshape(-1, 1), 28, "t")
    assert info["label_offset"] == 0 and y[0] == 0


def _toy(rng, n=560):
    X = rng.integers(0, 256, (n, 32, 32, 1), dtype=np.uint8)
    y = np.tile(np.arange(28), n // 28)
    return X, y


def test_prepare_splits_dedup_priority_and_test_untouched(rng):
    X, y = _toy(rng); Xt, yt = _toy(rng, 112)
    X[5] = Xt[3]; y[5] = yt[3]            # train image duplicated in test
    X[6] = X[7]; y[6] = y[7]              # within-train duplicate
    clean, audit = splits.prepare_splits("toy", X, y, Xt, yt)
    assert np.array_equal(clean["X_test"], Xt)
    after = audit["intersections"].query("stage == 'after'")
    assert after["exact_hash_intersection"].sum() == 0
    allh = sum((splits.image_hashes(clean["X_" + p]) for p in ["train", "fit_val", "diag"]), [])
    assert len(allh) == len(set(allh))
    assert audit["reconstruction"]["same_membership"].all()


def test_split_cache_roundtrip(tmp_path, rng):
    X, y = _toy(rng); Xt, yt = _toy(rng, 56)
    clean, _ = splits.prepare_splits("toy", X, y, Xt, yt)
    splits.save_split(tmp_path / "s.npz", clean, {"seed": 42})
    back = splits.load_split(tmp_path / "s.npz")
    for k, v in clean.items():
        assert np.array_equal(v, back[k])


def test_fingerprints_order_independent(rng):
    X, y = _toy(rng); Xt, yt = _toy(rng, 56)
    clean, _ = splits.prepare_splits("toy", X, y, Xt, yt)
    m = splits.membership_table("toy", clean)
    f1 = splits.split_fingerprints(m)
    f2 = splits.split_fingerprints(m.sample(frac=1, random_state=0))
    assert f1 == f2


def test_read_numeric_csv_pandas_header_and_index(tmp_path):
    X = np.random.default_rng(0).integers(0, 256, (7, 1024))
    pd.DataFrame(X).to_csv(tmp_path / "x.csv")                       # header + index column
    pd.DataFrame(X).to_csv(tmp_path / "x2.csv", index=False)         # numeric header 0..1023
    pd.DataFrame({"label": [1, 2]}).to_csv(tmp_path / "y.csv", index=False)
    for f in ["x.csv", "x2.csv"]:
        got = data.decode_images(data.read_numeric_csv(tmp_path / f), transpose=False)
        assert np.array_equal(got.reshape(7, -1), X)
    assert data.read_numeric_csv(tmp_path / "y.csv").ravel().tolist() == [1, 2]


def _fake_hmbd(root, n=12, rng=None):
    from PIL import Image
    rng = rng or np.random.default_rng(3)
    base = root / "datasets" / "user" / "hmbd" / "Dataset"     # Kaggle-style deep mount
    for cid, folder in data.HMBD_FOLDERS.items():
        d = base / folder; d.mkdir(parents=True)
        for i in range(n):
            arr = np.full((40, 36), 255, np.uint8)               # white background
            arr[rng.integers(0, 40, 60), rng.integers(0, 36, 60)] = 0
            Image.fromarray(arr).save(d / f"{i}.png")
        (d / "broken.jpg").write_bytes(b"429: Too Many Requests")   # Kaggle placeholder
    Image.open(base / "Alf_Isolated" / "0.png").save(base / "Alf_Isolated" / "dup.png")  # within-class dup
    return base


def test_load_hmbd_from_attached_input(tmp_path):
    _fake_hmbd(tmp_path / "input")
    ds = data.load_dataset("HMBD", tmp_path / "raw", search_roots=[tmp_path / "input"],
                           allow_download=False)
    assert ds.info["source"] == "kaggle_input"
    assert ds.info["undecodable_files"] == 28
    assert ds.info["within_class_duplicates_removed"] == 1
    assert ds.info["clean_images"] == 28 * 12
    assert ds.X_train.dtype == np.uint8 and ds.X_train.shape[1:] == (32, 32, 1)
    assert len(ds.y_test) + len(ds.y_train) == 28 * 12
    assert set(np.unique(ds.y_test)) == set(range(28))
    assert ds.X_train.mean() < 128                                # inverted to dark background
    clean, audit = splits.prepare_splits("HMBD", ds.X_train, ds.y_train, ds.X_test, ds.y_test)
    assert audit["counts"]["test"] == len(ds.y_test)


def test_csv_source_found_in_deep_kaggle_mount(tmp_path):
    src = tmp_path / "input" / "datasets" / "user" / "ahcd" / "csv"; src.mkdir(parents=True)
    _write_ahcd_like(src)
    ds = data.load_dataset("AHCD", tmp_path / "raw", search_roots=[tmp_path / "input"], allow_download=False)
    assert ds.info["files"]["x_train"]["path"].startswith(str(src))
