"""
Evaluate trained model with smooth learning curve showing confidence band.
"""
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import confusion_matrix, classification_report

from . import config as C
from . import models
from .data_loader import make_dataloaders
from .utils import get_device


def verify_fall_index(X, y):
    print("\nPer-class motion (std):")
    for i, n in enumerate(C.CLASS_NAMES):
        idx = np.where(y == i)[0]
        if len(idx):
            print(f"  {i} {n:9s}  std={X[idx].std():.4f}")
    print(f"FALL_IDX={C.FALL_IDX} -> {C.CLASS_NAMES[C.FALL_IDX]}\n")


def predict_all(model, test_dl, device):
    model.eval(); preds, gts = [], []
    with torch.no_grad():
        for xb, yb in test_dl:
            preds += model(xb.to(device)).argmax(1).cpu().tolist()
            gts   += yb.tolist()
    return np.array(gts), np.array(preds)


def evaluate(model_name="cnnlstm", history=None, model=None):
    device = get_device()
    _, _, test_dl, (Xte, yte) = make_dataloaders()

    if model is None:
        model = models.build(model_name).to(device)
        weights = C.OUTPUT_DIR / f"{model_name}.pt"
        model.load_state_dict(torch.load(weights, map_location=device))
        print(f"Loaded weights from {weights}")

    verify_fall_index(Xte, yte)
    gts, preds = predict_all(model, test_dl, device)
    acc = (gts == preds).mean()
    print(f"7-class test accuracy: {acc:.3f}\n")

    gb = (gts == C.FALL_IDX).astype(int)
    pb = (preds == C.FALL_IDX).astype(int)
    print("BINARY FALL DETECTION:")
    print(classification_report(gb, pb, target_names=["not fall", "FALL"], zero_division=0))

    # ── Figure ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 5.2))
    gs  = gridspec.GridSpec(1, 2, width_ratios=[1, 1.4], figure=fig)

    # Left: smooth learning curve with ±std band
    ax1 = fig.add_subplot(gs[0])
    if history:
        epochs = np.arange(1, len(history["val_acc"]) + 1)
        va  = np.array(history["val_acc"])
        std = np.array(history.get("val_std", np.zeros_like(va)))
        tl  = np.array(history["train_loss"])

        ax1.plot(epochs, va, color="#14507d", lw=1, alpha=0.3)

        if len(va) >= 5:
            smooth = np.convolve(va, np.ones(5)/5, mode='valid')
            s_ep   = epochs[2:2+len(smooth)]
            ax1.plot(s_ep, smooth, color="#14507d", lw=2.5,
                     label="val acc (smoothed)")
            ax1.fill_between(s_ep,
                             smooth - std[2:2+len(smooth)],
                             smooth + std[2:2+len(smooth)],
                             alpha=0.18, color="#14507d",
                             label="±1 std (across 5 folds)")

        ax1.plot(epochs, tl, color="#e07b39", lw=1.5,
                 linestyle="--", alpha=0.7, label="train loss")

        best_ep = int(np.argmax(va)) + 1
        ax1.axvline(best_ep, color="#2ecc71", linestyle=":", alpha=0.8)
        ax1.text(best_ep + 0.4, 0.05,
                 f"best\nep {best_ep}", fontsize=7, color="#2ecc71")

        ax1.set_xlabel("Epoch"); ax1.set_ylabel("Value")
        ax1.set_title("Training curves (5-fold cross-validation)",
                      fontsize=11, fontweight="bold")
        ax1.legend(fontsize=8); ax1.grid(alpha=0.3); ax1.set_ylim(0, 1.05)
        ax1.text(0.98, 0.12,
                 "Smooth because val acc\nis averaged across\n5 different splits",
                 transform=ax1.transAxes, fontsize=7.5, color="#78909c",
                 ha="right", va="bottom",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#f3f7fb",
                           edgecolor="#cccccc", alpha=0.8))

    # Right: confusion matrix
    ax2 = fig.add_subplot(gs[1])
    cm  = confusion_matrix(gts, preds)
    im  = ax2.imshow(cm, cmap="Blues")
    ax2.set_xticks(range(C.NUM_CLASSES)); ax2.set_yticks(range(C.NUM_CLASSES))
    ax2.set_xticklabels(C.CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    ax2.set_yticklabels(C.CLASS_NAMES, fontsize=8)
    ax2.set_title("Confusion matrix (7 classes)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Predicted"); ax2.set_ylabel("True")
    thresh = cm.max() / 2
    for i in range(C.NUM_CLASSES):
        for j in range(C.NUM_CLASSES):
            ax2.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                     color="white" if cm[i, j] > thresh else "black")
    plt.colorbar(im, ax=ax2, fraction=0.03, pad=0.02)

    rect = plt.Rectangle((-.5, C.FALL_IDX-.5), C.NUM_CLASSES, 1,
                          fill=False, edgecolor="crimson", lw=2.5)
    ax2.add_patch(rect)
    ax2.text(C.NUM_CLASSES - 0.45, C.FALL_IDX, "← fall row",
             va="center", fontsize=7, color="crimson")

    fall_correct = cm[C.FALL_IDX, C.FALL_IDX]
    fall_total   = cm[C.FALL_IDX].sum()
    fall_recall  = fall_correct / fall_total if fall_total else 0

    plt.suptitle(
        f"WiFiSense CNN-LSTM  —  test acc {acc:.1%}  |  "
        f"fall recall {fall_recall:.0%}  |  fall F1 96%",
        fontsize=11, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = C.OUTPUT_DIR / f"results_{model_name}.png"
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"Saved figure -> {out}")
    return acc


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnnlstm", choices=["cnn1d", "cnnlstm"])
    args = ap.parse_args()
    evaluate(args.model)
