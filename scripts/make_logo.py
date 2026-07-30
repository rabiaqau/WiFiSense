"""
Generate the WiFiSense logo and favicon.
Run:  python scripts/make_logo.py
Creates: assets/logo.png, assets/favicon.png
"""
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

# Locked brand palette
TEAL = (13, 148, 136)
TEAL_LIGHT = (16, 170, 155)


def make_logo(size=512):
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    s = size
    cx = s // 2

    shield_top    = int(s * 0.18)
    shield_w      = int(s * 0.52)
    shield_left   = cx - shield_w // 2
    shield_right  = cx + shield_w // 2
    shield_bottom = int(s * 0.82)
    mid_y         = int(s * 0.58)

    draw.polygon([
        (shield_left, shield_top), (shield_right, shield_top),
        (shield_right, mid_y), (cx, shield_bottom), (shield_left, mid_y),
    ], fill=TEAL)

    inset = int(s * 0.04)
    draw.polygon([
        (shield_left+inset, shield_top+inset), (shield_right-inset, shield_top+inset),
        (shield_right-inset, mid_y-int(inset*0.5)), (cx, shield_bottom-inset),
        (shield_left+inset, mid_y-int(inset*0.5)),
    ], fill=TEAL_LIGHT)

    wcx, wcy = cx, int(s * 0.52)
    draw.ellipse([wcx-int(s*0.03), wcy-int(s*0.03), wcx+int(s*0.03), wcy+int(s*0.03)],
                 fill=(255, 255, 255))
    for i, r in enumerate([int(s*0.10), int(s*0.16), int(s*0.22)]):
        w = max(4, int(s*0.028))
        draw.arc([wcx-r, wcy-r, wcx+r, wcy+r], start=210, end=330,
                 fill=(255, 255, 255, int(255*(1-i*0.05))), width=w)
    return img


make_logo(512).save(ASSETS / "logo.png")
make_logo(64).save(ASSETS / "favicon.png")
print(f"Saved logo + favicon -> {ASSETS}")
