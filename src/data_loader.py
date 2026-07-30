"""
Load the UT-HAR CSI dataset into train / val / test tensors.

The processed UT-HAR files are numpy arrays saved with a .csv extension
(load them with np.load, not a CSV parser). Each data array reshapes to
(N, 1, 250, 90) and is min-max normalised, matching the original benchmark loader.
"""
import glob
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from . import config as C


def _find(ut_dir, kind, split):
    """Locate a UT-HAR file for a given kind ('data'/'label') and split."""
    matches = glob.glob(f"{ut_dir}/{kind}/*{split}*")
    if not matches:
        raise FileNotFoundError(
            f"Could not find a '{split}' file under {ut_dir}/{kind}/. "
            f"Run `python scripts/download_data.py` first, or place the UT_HAR "
            f"folder (with data/ and label/ subfolders) at {ut_dir}."
        )
    return matches[0]


def _load_array(path):
    with open(path, "rb") as f:
        return np.load(f)


def load_ut_har(ut_dir=None):
    """Return (X_train, y_train, X_val, y_val, X_test, y_test) as numpy arrays."""
    ut_dir = str(ut_dir or C.UT_HAR_DIR)

    def prep(X):
        X = X.reshape(len(X), 1, C.TIME_STEPS, C.FEATURES).astype("float32")
        return (X - X.min()) / (X.max() - X.min())

    X_train = prep(_load_array(_find(ut_dir, "data", "train")))
    X_val = prep(_load_array(_find(ut_dir, "data", "val")))
    X_test = prep(_load_array(_find(ut_dir, "data", "test")))
    y_train = _load_array(_find(ut_dir, "label", "train")).astype("int64")
    y_val = _load_array(_find(ut_dir, "label", "val")).astype("int64")
    y_test = _load_array(_find(ut_dir, "label", "test")).astype("int64")
    return X_train, y_train, X_val, y_val, X_test, y_test


def make_dataloaders(batch_size=None):
    """Convenience: load data and wrap in PyTorch DataLoaders."""
    batch_size = batch_size or C.BATCH_SIZE
    Xtr, ytr, Xva, yva, Xte, yte = load_ut_har()

    def dl(X, y, shuffle=False):
        ds = TensorDataset(torch.tensor(X), torch.tensor(y))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    return dl(Xtr, ytr, shuffle=True), dl(Xva, yva), dl(Xte, yte), (Xte, yte)


if __name__ == "__main__":
    Xtr, ytr, *_ = load_ut_har()
    print("train:", Xtr.shape, "| labels:", np.bincount(ytr))
    for i, n in enumerate(C.CLASS_NAMES):
        print(f"  class {i}: {n:9s}  count={ (ytr==i).sum() }")
