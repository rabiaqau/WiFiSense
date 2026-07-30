"""
Diagnostic script to identify the spike cause between epochs 10-15.
Run this BEFORE retraining to understand the data and training dynamics.
"""
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src.data_loader import load_ut_har
from src.models import CNNLSTM
from src.train import get_device, set_seed


def run_diagnostics():
    set_seed()
    device = get_device()

    Xtr, ytr, Xva, yva, Xte, yte = load_ut_har()

    # ── 1. Class distribution ──────────────────────────────────────────────────
    print("=" * 55)
    print("1. CLASS DISTRIBUTION")
    print("=" * 55)
    for split, y in [("train", ytr), ("val", yva), ("test", yte)]:
        counts = np.bincount(y, minlength=C.NUM_CLASSES)
        total  = len(y)
        print(f"\n  {split} ({total} samples):")
        for i, (n, c) in enumerate(zip(C.CLASS_NAMES, counts)):
            bar = "█" * int(30 * c / total)
            print(f"    {i} {n:9s}: {c:4d}  {100*c/total:5.1f}%  {bar}")

    # ── 2. Data statistics ─────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("2. DATA STATISTICS")
    print("=" * 55)
    print(f"  X_train: min={Xtr.min():.4f}  max={Xtr.max():.4f}"
          f"  mean={Xtr.mean():.4f}  std={Xtr.std():.4f}")
    print(f"  X_val:   min={Xva.min():.4f}  max={Xva.max():.4f}"
          f"  mean={Xva.mean():.4f}  std={Xva.std():.4f}")

    # Check if val distribution matches train
    print(f"\n  Train class balance (std): {np.std(np.bincount(ytr)/len(ytr)):.4f}")
    print(f"  Val class balance (std):   {np.std(np.bincount(yva)/len(yva)):.4f}")
    print("  (higher std = more imbalanced — if very different from train, val is unreliable)")

    # ── 3. Retrain with per-epoch diagnosis ────────────────────────────────────
    print("\n" + "=" * 55)
    print("3. EPOCH-BY-EPOCH DIAGNOSIS (watching epoch 8-16 closely)")
    print("=" * 55)

    train_ds = TensorDataset(torch.tensor(Xtr), torch.tensor(ytr))
    val_ds   = TensorDataset(torch.tensor(Xva), torch.tensor(yva))
    train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=64)

    model = CNNLSTM().to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=5)
    lossf = nn.CrossEntropyLoss()

    hist = {"loss": [], "val_acc": [], "lr": [], "per_class_acc": []}

    for ep in range(25):
        model.train(); running = 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward(); opt.step()
            running += loss.item() * len(xb)

        model.eval()
        all_pred, all_true = [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                all_pred += model(xb.to(device)).argmax(1).cpu().tolist()
                all_true += yb.tolist()
        all_pred = np.array(all_pred); all_true = np.array(all_true)
        acc = (all_pred == all_true).mean()

        # per-class val accuracy this epoch
        per_class = []
        for c in range(C.NUM_CLASSES):
            mask = (all_true == c)
            per_class.append((all_pred[mask] == c).mean() if mask.sum() > 0 else 0)

        lr_now = opt.param_groups[0]["lr"]
        hist["loss"].append(running / len(train_dl.dataset))
        hist["val_acc"].append(acc)
        hist["lr"].append(lr_now)
        hist["per_class_acc"].append(per_class)

        sched.step(acc)

        # Print detailed info around the spike zone
        marker = " ◄ WATCH" if 8 <= ep <= 16 else ""
        print(f"  ep {ep+1:2d}: loss={hist['loss'][-1]:.3f}  "
              f"val_acc={acc:.3f}  lr={lr_now:.5f}{marker}")
        if 8 <= ep <= 16:
            for c, (n, pa) in enumerate(zip(C.CLASS_NAMES, per_class)):
                flag = " ← struggling" if pa < 0.5 else ""
                print(f"         {n:9s}: {pa:.2f}{flag}")

    # ── 4. Plot diagnosis ──────────────────────────────────────────────────────
    per_class_arr = np.array(hist["per_class_acc"])   # (25, 7)
    epochs = range(1, 26)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Panel 1: overall curves
    ax = axes[0]
    ax.plot(epochs, hist["val_acc"], "b-o", markersize=3, label="val acc")
    ax.plot(epochs, hist["loss"],    "r--",  alpha=0.6,   label="train loss")
    ax2 = ax.twinx()
    ax2.plot(epochs, hist["lr"], "g:", alpha=0.5, label="LR")
    ax2.set_ylabel("Learning rate", color="green", fontsize=8)
    ax.set_title("Overall training curve"); ax.set_xlabel("Epoch")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    ax.axvspan(9, 15, alpha=0.1, color="red", label="spike zone")

    # Panel 2: per-class val accuracy over epochs
    ax = axes[1]
    colors = plt.cm.tab10(np.linspace(0, 1, C.NUM_CLASSES))
    for c in range(C.NUM_CLASSES):
        lw = 2.5 if c == C.FALL_IDX else 1
        ax.plot(epochs, per_class_arr[:, c],
                label=C.CLASS_NAMES[c], color=colors[c], lw=lw)
    ax.set_title("Per-class val accuracy (spike diagnosis)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)
    ax.axvspan(9, 15, alpha=0.1, color="red")

    # Panel 3: class distribution comparison
    ax = axes[2]
    train_dist = np.bincount(ytr, minlength=C.NUM_CLASSES) / len(ytr)
    val_dist   = np.bincount(yva, minlength=C.NUM_CLASSES) / len(yva)
    x = np.arange(C.NUM_CLASSES)
    ax.bar(x - 0.2, train_dist, 0.4, label="train", color="#14507d", alpha=0.8)
    ax.bar(x + 0.2, val_dist,   0.4, label="val",   color="#e07b39", alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(C.CLASS_NAMES, rotation=30, ha="right", fontsize=8)
    ax.set_title("Train vs Val class distribution")
    ax.set_ylabel("Fraction"); ax.legend(); ax.grid(alpha=0.3, axis="y")

    plt.suptitle("Spike diagnosis — WiFiSense CNN-LSTM", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = C.OUTPUT_DIR / "spike_diagnosis.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\nDiagnosis plot saved -> {out}")
    print("\nOpen outputs/spike_diagnosis.png to see the root cause.")


if __name__ == "__main__":
    run_diagnostics()
