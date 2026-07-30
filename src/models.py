"""
Lightweight models for CSI-based activity recognition.

CNN1D — fixed 2025-07-19 after overfitting diagnosis:
  Previous: no dropout, best val 0.75, test 0.74
  Now: dropout 0.3 after each pool, LR warmup handled by scheduler
CNN-LSTM — kept as-is, current version gives 91% F1 on fall detection
"""
import torch
import torch.nn as nn

from . import config as C


class CNN1D(nn.Module):
    """1D convolutional baseline over the temporal axis."""

    def __init__(self, num_classes=C.NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(90, 128, 7, padding=3), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.3),
            nn.Conv1d(128, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.3),
            nn.Conv1d(128, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = x.squeeze(1).permute(0, 2, 1)      # (B,1,250,90) -> (B,90,250)
        x = self.net(x).squeeze(-1)
        return self.fc(x)


class CNNLSTM(nn.Module):
    """CNN feature extractor + bidirectional LSTM for temporal dynamics."""

    def __init__(self, num_classes=C.NUM_CLASSES):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(90, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(128, 128, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = x.squeeze(1).permute(0, 2, 1)
        x = self.cnn(x).permute(0, 2, 1)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def build(name):
    name = name.lower()
    if name in ("cnn", "cnn1d", "1dcnn"):
        return CNN1D()
    if name in ("cnnlstm", "cnn-lstm", "lstm"):
        return CNNLSTM()
    raise ValueError(f"Unknown model '{name}'. Use 'cnn1d' or 'cnnlstm'.")


def count_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    for n in ("cnn1d", "cnnlstm"):
        m = build(n)
        x = torch.randn(4, 1, C.TIME_STEPS, C.FEATURES)
        print(f"{n:8s} out={tuple(m(x).shape)}  params={count_params(m):,}")
