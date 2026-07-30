"""
Central configuration for the WiFiSense fall-detection project.
"""
from pathlib import Path

# ---- Paths ----
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
UT_HAR_DIR = DATA_DIR / "UT_HAR"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ---- Dataset ----
GDRIVE_FOLDER = "https://drive.google.com/drive/folders/1R0R8SlVbLI1iUFQCzh_mH90H_4CW2iwt"
TIME_STEPS  = 250
FEATURES    = 90
NUM_CLASSES = 7
CLASS_NAMES = ["lie down", "fall", "walk", "run", "sit down", "stand up", "empty"]
FALL_IDX    = 1

# ---- Training ----
# Tuned iteratively:
#   20 epochs + dropout 0.3 -> overfit (fall precision 0.74)
#   15 epochs + too much dropout + 2-layer LSTM -> underfit (fall F1 0.34)
#   18 epochs + dropout 0.5 (single change) -> the sweet spot
BATCH_SIZE = 128
EPOCHS     = 18
LR         = 5e-4
SEED       = 0
CV_FOLDS   = 3

# ---- Alert ----
ALERT_THRESHOLD = 0.5
