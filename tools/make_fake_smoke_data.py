import numpy as np, pandas as pd
from pathlib import Path
root = Path("/tmp/smoke/input"); rng = np.random.default_rng(0)
tmpl = rng.random((29, 32, 32)) > 0.85
def imgs(labels):
    X = (tmpl[labels] * 200 + rng.integers(0, 50, (len(labels), 32, 32))).clip(0, 255)
    return X.reshape(len(labels), -1).astype(int)
a = root / "arabic-handwritten-characters-dataset"; a.mkdir(parents=True, exist_ok=True)
for part, n in [("Train", 40), ("Test", 10)]:
    y = np.repeat(np.arange(28), n); X = imgs(y)
    # AHCD stores transposed images; write transposed so loader's transpose restores template
    Xt = X.reshape(-1, 32, 32).transpose(0, 2, 1).reshape(len(y), -1)
    pd.DataFrame(Xt).to_csv(a / f"csv{part}Images {len(y)}x1024.csv", header=False, index=False)
    pd.DataFrame(y + 1).to_csv(a / f"csv{part}Label {len(y)}x1.csv", header=False, index=False)
(a / "__MACOSX").mkdir(exist_ok=True); (a / "__MACOSX" / "._csvTrainImages 1120x1024.csv").write_bytes(b"\0\5x")
h = root / "hijja2" / "CSV"; h.mkdir(parents=True, exist_ok=True)
for part, n in [("train", 40), ("test", 10)]:
    y = np.repeat(np.arange(29), n); X = imgs(y)
    if part == "train":
        X[5] = imgs(np.array([0]))[0]  # will be overwritten below for duplicate
    pd.DataFrame(X).to_csv(h / f"X_{part}.csv")            # header + index column
    pd.DataFrame({"label": y + 1}).to_csv(h / f"y_{part}.csv", index=False)
print("fake data ready")
