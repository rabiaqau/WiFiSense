"""
Check what compute device is available on this machine.
Run:  python scripts/check_device.py
"""
import sys, platform
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

print("=" * 55)
print(f"  System: {platform.system()} {platform.machine()}")
print(f"  PyTorch: {torch.__version__}")
print("=" * 55)

print("\nAvailable compute backends:")
print(f"  CUDA (NVIDIA GPU):    {torch.cuda.is_available()}")
print(f"  MPS (Apple Silicon):  {torch.backends.mps.is_available()}")

if torch.backends.mps.is_available():
    print("\n  ✓ Apple GPU detected! MPS backend is ready.")
    x = torch.randn(1000, 1000, device="mps")
    y = x @ x
    print(f"  ✓ Test matrix multiplication on MPS: OK ({y.shape})")
    device = "mps"
elif torch.cuda.is_available():
    print(f"\n  ✓ NVIDIA GPU detected: {torch.cuda.get_device_name(0)}")
    device = "cuda"
else:
    print("\n  ⚠ No GPU detected. Running on CPU only.")
    device = "cpu"

# Speed benchmark: compare CPU vs GPU on a small MatMul
import time
print(f"\nSpeed benchmark (matrix ops):")
size = 2000
for dev in ["cpu"] + ([device] if device != "cpu" else []):
    torch.manual_seed(0)
    a = torch.randn(size, size, device=dev)
    b = torch.randn(size, size, device=dev)
    # Warmup
    _ = a @ b
    if dev == "mps": torch.mps.synchronize()
    if dev == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        c = a @ b
    if dev == "mps": torch.mps.synchronize()
    if dev == "cuda": torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / 5
    print(f"  {dev.upper():5s}: {dt*1000:.1f} ms per {size}×{size} matmul")

print(f"\nRecommended device for this project: {device}")
