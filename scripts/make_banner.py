"""
Generate the WiFiSense header banner from a hospital photo.

Place your photo at:  assets/hospital.png
Then run:             python scripts/make_banner.py
Creates:              assets/header_banner.png

The script crops the photo to a banner shape, darkens it tastefully for text
legibility, overlays cyan WiFi signal waves, and adds the project title.
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

SRC = ASSETS / "hospital.png"
if not SRC.exists():
    print(f"ERROR: place your hospital photo at {SRC} first.")
    print("(Drag the image into the assets/ folder and name it hospital.png)")
    sys.exit(1)

img = Image.open(SRC).convert("RGB")
W, H = img.size

# ── Crop to a wide banner ratio ──────────────────────────────────────────────
target_ratio = 2.6
new_h = int(W / target_ratio)
if new_h < H:
    top = int((H - new_h) * 0.30)
    img = img.crop((0, top, W, top + new_h))
W, H = img.size

# ── Dark gradient overlay (top for WiFi, left for title) ─────────────────────
overlay = Image.new("RGB", (W, H), (10, 25, 50))
top_mask = Image.new("L", (W, H), 0)
tdraw = ImageDraw.Draw(top_mask)
for yy in range(H):
    tdraw.line([(0, yy), (W, yy)], fill=int(150 * max(0, 1 - yy / (H * 0.5))))
left_mask = Image.new("L", (W, H), 0)
ldraw = ImageDraw.Draw(left_mask)
for xx in range(W):
    ldraw.line([(xx, 0), (xx, H)], fill=int(120 * max(0, 1 - xx / (W * 0.55))))
mask = Image.fromarray(np.maximum(np.array(top_mask), np.array(left_mask)).astype("uint8"))
img = Image.composite(overlay, img, mask)

draw = ImageDraw.Draw(img, "RGBA")

# ── WiFi signal waves (top-left) ─────────────────────────────────────────────
cx, cy = int(W * 0.09), int(H * 0.30)
draw.ellipse([cx-7, cy-7, cx+7, cy+7], fill=(94, 234, 255, 255))
for i, radius in enumerate([24, 44, 64, 86]):
    bbox = [cx - radius, cy - radius, cx + radius, cy + radius]
    alpha = int(255 * (1 - i * 0.16))
    draw.arc(bbox, start=215, end=325, fill=(120, 220, 255, alpha), width=7)

# ── Title text ───────────────────────────────────────────────────────────────
def load_font(size, bold=True):
    candidates = [
        f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf",
        f"/System/Library/Fonts/Supplemental/Arial{' Bold' if bold else ''}.ttf",
        "/System/Library/Fonts/SFNS.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()

title_font = load_font(int(H * 0.13), bold=True)
sub_font   = load_font(int(H * 0.06), bold=False)

tx = int(W * 0.03)
ty = int(H * 0.52)
draw.text((tx, ty), "WiFiSense", font=title_font, fill=(255, 255, 255, 255))
draw.text((tx + 2, ty + int(H * 0.16)),
          "Privacy-Preserving Fall Detection for Healthcare",
          font=sub_font, fill=(200, 225, 255, 255))

out = ASSETS / "header_banner.png"
img.save(out, quality=95)
print(f"Saved banner -> {out}  ({img.size[0]}x{img.size[1]})")
