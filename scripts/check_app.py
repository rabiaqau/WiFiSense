"""
Diagnostic: check whether the app's sample data and model predictions are correct.
Run:  python scripts/check_app.py
"""
import sys
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src import models
from src.data_loader import load_ut_har

print("=" * 55)
print("1. CHECK THE BUNDLED SAMPLE DATA")
print("=" * 55)
npz_path = C.ROOT / "app_data" / "demo_samples.npz"
if not npz_path.exists():
    print(f"  ✗ {npz_path} does not exist. Run make_demo_samples.py first.")
    sys.exit(1)

data = np.load(npz_path)
X, y = data["X"], data["y"]
print(f"  Samples: {X.shape}, labels: {y.shape}")
print(f"  X range: min={X.min():.4f} max={X.max():.4f} mean={X.mean():.4f}")
print(f"  Label distribution:")
for cls in range(C.NUM_CLASSES):
    print(f"    {cls} {C.CLASS_NAMES[cls]:9s}: {(y==cls).sum()}")

print("\n" + "=" * 55)
print("2. RUN THE MODEL ON EACH BUNDLED SAMPLE")
print("=" * 55)
model = models.build("cnnlstm")
model.load_state_dict(torch.load(C.OUTPUT_DIR / "cnnlstm.pt", map_location="cpu"))
model.eval()

correct = 0
fall_predictions = 0
for i in range(len(X)):
    xt = torch.tensor(X[i], dtype=torch.float32).reshape(1, 1, C.TIME_STEPS, C.FEATURES)
    with torch.no_grad():
        probs = torch.softmax(model(xt), 1)[0].numpy()
    pred = int(probs.argmax())
    if pred == C.FALL_IDX:
        fall_predictions += 1
    if pred == y[i]:
        correct += 1
    flag = "✓" if pred == y[i] else "✗"
    print(f"  {flag} sample {i:2d}: true={C.CLASS_NAMES[y[i]]:9s} "
          f"pred={C.CLASS_NAMES[pred]:9s} conf={probs.max():.2f}")

print(f"\n  Accuracy on bundled samples: {correct}/{len(X)} = {correct/len(X):.1%}")
print(f"  Predicted 'fall' {fall_predictions}/{len(X)} times")
if fall_predictions == len(X):
    print("  ✗ BUG CONFIRMED: model predicts fall for everything!")
elif fall_predictions <= len(X) * 0.3:
    print("  ✓ Model predictions look normal.")

print("\n" + "=" * 55)
print("3. COMPARE: RUN SAME MODEL ON FRESH DATA FROM SOURCE")
print("=" * 55)
try:
    *_, X_test, y_test = load_ut_har()
    # test first 20 test samples directly
    correct2 = 0
    for i in range(min(20, len(X_test))):
        xt = torch.tensor(X_test[i], dtype=torch.float32).reshape(1, 1, C.TIME_STEPS, C.FEATURES)
        with torch.no_grad():
            pred = int(model(xt).argmax(1))
        if pred == y_test[i]:
            correct2 += 1
    print(f"  Accuracy on fresh source data (first 20): {correct2}/20 = {correct2/20:.1%}")
    print("  If this is high but bundled-sample accuracy is low,")
    print("  the bug is in how samples were extracted/normalized.")
except Exception as e:
    print(f"  Could not load source data: {e}")
