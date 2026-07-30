"""
Training with k-fold cross validation (k from config.CV_FOLDS).
Tuned for CPU: fewer folds, larger batch size, fewer epochs, CPU thread tuning.
"""
import os
# Let PyTorch use all CPU cores — helps a lot on Intel Macs
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))
os.environ.setdefault("MKL_NUM_THREADS", str(os.cpu_count() or 4))

import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import TensorDataset, DataLoader

from . import config as C
from . import models
from .data_loader import load_ut_har
from .utils import get_device


def set_seed(seed=C.SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)


def train_model(model_name="cnnlstm", epochs=C.EPOCHS, lr=C.LR, save=True):
    set_seed()
    device = get_device()
    torch.set_num_threads(os.cpu_count() or 4)
    print(f"Device: {device}  (CPU threads: {torch.get_num_threads()})")

    Xtr, ytr, Xva, yva, Xte, yte = load_ut_har()
    X_all = np.concatenate([Xtr, Xva], axis=0)
    y_all = np.concatenate([ytr, yva], axis=0)

    print(f"Model: {model_name}  "
          f"({models.count_params(models.build(model_name)):,} params)")
    print(f"LR={lr}  batch={C.BATCH_SIZE}  epochs={epochs}  "
          f"{C.CV_FOLDS}-fold CV on {len(X_all)} samples")
    print(f"Test set: {len(Xte)} samples (held out)")

    skf      = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    X_tensor = torch.tensor(X_all)
    y_tensor = torch.tensor(y_all)

    history = {"train_loss": [], "val_acc": [], "val_std": [], "lr": []}
    best_acc, best_state = 0.0, None
    lossf = nn.CrossEntropyLoss()

    model = models.build(model_name).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=5, verbose=False)

    total_start = time.time()

    for ep in range(epochs):
        ep_start = time.time()
        fold_val_accs, fold_train_loss = [], []

        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_all, y_all)):
            tr_ds = TensorDataset(X_tensor[tr_idx], y_tensor[tr_idx])
            va_ds = TensorDataset(X_tensor[va_idx], y_tensor[va_idx])
            tr_dl = DataLoader(tr_ds, batch_size=C.BATCH_SIZE, shuffle=True)
            va_dl = DataLoader(va_ds, batch_size=C.BATCH_SIZE)

            model.train()
            running = 0.0
            for xb, yb in tr_dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = lossf(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                running += loss.item() * len(xb)
            fold_train_loss.append(running / len(tr_dl.dataset))

            model.eval()
            correct = total = 0
            with torch.no_grad():
                for xb, yb in va_dl:
                    xb, yb = xb.to(device), yb.to(device)
                    correct += (model(xb).argmax(1) == yb).sum().item()
                    total   += len(yb)
            fold_val_accs.append(correct / total)

        mean_acc  = float(np.mean(fold_val_accs))
        std_acc   = float(np.std(fold_val_accs))
        mean_loss = float(np.mean(fold_train_loss))
        ep_time   = time.time() - ep_start

        history["train_loss"].append(mean_loss)
        history["val_acc"].append(mean_acc)
        history["val_std"].append(std_acc)
        history["lr"].append(opt.param_groups[0]["lr"])
        scheduler.step(mean_acc)

        if mean_acc > best_acc:
            best_acc   = mean_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # Print every epoch now so you can see progress on CPU
        eta = (epochs - ep - 1) * ep_time
        print(f"  ep {ep+1:2d}/{epochs}: loss={mean_loss:.3f}"
              f"  val_acc={mean_acc:.3f} ±{std_acc:.3f}"
              f"  lr={opt.param_groups[0]['lr']:.5f}"
              f"  [{ep_time:.0f}s/ep, ETA {eta/60:.1f}min]")

    if best_state:
        model.load_state_dict(best_state)
    total_time = time.time() - total_start
    print(f"\nTotal training time: {total_time/60:.1f} min")
    print(f"Best cross-val accuracy: {best_acc:.3f}")

    # Held-out test
    test_dl = DataLoader(TensorDataset(torch.tensor(Xte), torch.tensor(yte)),
                          batch_size=C.BATCH_SIZE)
    model.eval(); correct = total = 0
    with torch.no_grad():
        for xb, yb in test_dl:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model(xb).argmax(1) == yb).sum().item()
            total   += len(yb)
    print(f"Final TEST accuracy (held-out): {correct/total:.3f}")

    if save:
        path = C.OUTPUT_DIR / f"{model_name}.pt"
        torch.save(model.state_dict(), path)
        print(f"Saved weights -> {path}")

    return model, history


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnnlstm", choices=["cnn1d", "cnnlstm"])
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    args = ap.parse_args()
    train_model(args.model, epochs=args.epochs)
