"""
Extract a small sample of test CSI data to bundle with the deployed web app.

The full UT-HAR dataset is too large for GitHub / Streamlit Cloud. This script
picks a handful of examples per class from the test set and saves them to a
single small .npz file (~a few MB) that the app loads instead of the full data.

Run once locally after training:
    python scripts/make_demo_samples.py
"""
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.data_loader import load_ut_har

SAMPLES_PER_CLASS = 5   # keeps the bundle small


def main():
    print("Loading full UT-HAR test set...")
    *_, X_test, y_test = load_ut_har()

    picked_X, picked_y = [], []
    rng = np.random.default_rng(C.SEED)

    for cls in range(C.NUM_CLASSES):
        idx = np.where(y_test == cls)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=min(SAMPLES_PER_CLASS, len(idx)), replace=False)
        for i in chosen:
            picked_X.append(X_test[i, 0])   # shape (250, 90)
            picked_y.append(cls)

    X = np.array(picked_X, dtype=np.float32)
    y = np.array(picked_y, dtype=np.int64)

    out = C.ROOT / "app_data" / "demo_samples.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, X=X, y=y)

    size_mb = out.stat().st_size / 1e6
    print(f"Saved {len(y)} samples ({size_mb:.2f} MB) -> {out}")
    print("Class distribution:")
    for cls in range(C.NUM_CLASSES):
        print(f"  {C.CLASS_NAMES[cls]:9s}: {(y == cls).sum()}")


if __name__ == "__main__":
    main()
