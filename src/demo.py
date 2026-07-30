"""
Visual demo: replays a real fall CSI sample time-step by time-step while a
fancy human figure animates from standing → falling, with live predictions.
Saves a GIF + MP4.
"""
import numpy as np
import torch
import math
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import animation
from matplotlib.patches import FancyBboxPatch

from . import config as C
from . import models
from .data_loader import load_ut_har
from .utils import get_device


# ── Drawing helpers ────────────────────────────────────────────────────────────

def _circle(ax, cx, cy, r, color, zorder=3, alpha=1.0):
    ax.add_patch(plt.Circle((cx, cy), r, color=color,
                             zorder=zorder, alpha=alpha))

def _capsule(ax, x1, y1, x2, y2, r, color, shadow):
    ax.plot([x1, x2], [y1, y2], color=color, lw=r * 200,
            solid_capstyle="round", zorder=2,
            path_effects=[pe.withStroke(linewidth=r * 240,
                                        foreground=shadow)])

def _torso(ax, cx, cy, w, h, angle_deg, color, shadow):
    import matplotlib.transforms as transforms
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.025",
        facecolor=color, edgecolor=shadow,
        linewidth=2, zorder=2
    )
    t = (transforms.Affine2D()
         .rotate_deg_around(cx, cy, angle_deg) + ax.transData)
    box.set_transform(t)
    ax.add_patch(box)


def draw_human(ax, phase, alert=False):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_facecolor("#0a1929")
    p      = float(np.clip(phase, 0, 1))
    color  = "#e74c3c" if alert else "#4fc3f7"
    shadow = "#b71c1c" if alert else "#0d47a1"
    glow   = "#ff8a80" if alert else "#81d4fa"

    if p < 0.45:
        t = p / 0.45; cx, cy = 0.50, 0.52
        _circle(ax, cx, cy + 0.29, 0.13, glow, zorder=1, alpha=0.15)
        _circle(ax, cx, cy + 0.29, 0.092, color, zorder=4)
        _circle(ax, cx + 0.028, cy + 0.31, 0.028, "white", zorder=5, alpha=0.22)
        _capsule(ax, cx, cy+0.20, cx, cy+0.22, 0.030, color, shadow)
        _torso(ax, cx, cy+0.06, 0.20, 0.22, angle_deg=t*3, color=color, shadow=shadow)
        _circle(ax, cx-0.10, cy+0.14, 0.030, shadow, zorder=3)
        _circle(ax, cx+0.10, cy+0.14, 0.030, shadow, zorder=3)
        swing = t * 15
        _capsule(ax, cx-0.10, cy+0.14,
                 cx-0.20-0.03*math.sin(math.radians(swing)),
                 cy-0.05+0.03*math.cos(math.radians(swing)), 0.028, color, shadow)
        _capsule(ax, cx+0.10, cy+0.14,
                 cx+0.20+0.03*math.sin(math.radians(swing)),
                 cy-0.05-0.03*math.cos(math.radians(swing)), 0.028, color, shadow)
        _circle(ax, cx-0.06, cy-0.06, 0.028, shadow, zorder=3)
        _circle(ax, cx+0.06, cy-0.06, 0.028, shadow, zorder=3)
        step = t * 20
        llx2 = cx-0.08-0.05*math.sin(math.radians(step)); lly2 = cy-0.26
        rlx2 = cx+0.08+0.05*math.sin(math.radians(step)); rly2 = cy-0.26
        _capsule(ax, cx-0.06, cy-0.06, llx2, lly2, 0.034, color, shadow)
        _capsule(ax, cx+0.06, cy-0.06, rlx2, rly2, 0.034, color, shadow)
        _circle(ax, llx2, lly2-0.03, 0.032, shadow, zorder=3)
        _circle(ax, rlx2, rly2-0.03, 0.032, shadow, zorder=3)

    elif p < 0.75:
        t = (p-0.45)/0.30; tilt = t*65
        cx = 0.50+t*0.10; cy = 0.52-t*0.12
        rad = math.radians(tilt)
        hx = cx+math.sin(rad)*0.29; hy = cy+math.cos(rad)*0.29
        _circle(ax, hx, hy, 0.092, color, zorder=4)
        _circle(ax, hx+0.028*math.cos(rad), hy+0.028*math.sin(rad), 0.028,
                "white", zorder=5, alpha=0.22)
        _capsule(ax, cx+math.sin(rad)*0.20, cy+math.cos(rad)*0.20,
                 cx+math.sin(rad)*0.22, cy+math.cos(rad)*0.22, 0.030, color, shadow)
        _torso(ax, cx+math.sin(rad)*0.06, cy+math.cos(rad)*0.06,
               0.20, 0.22, angle_deg=-tilt, color=color, shadow=shadow)
        _capsule(ax, cx-math.cos(rad)*0.10, cy+math.sin(rad)*0.10,
                 cx-math.cos(rad)*0.26+math.sin(rad)*0.10,
                 cy+math.sin(rad)*0.26+math.cos(rad)*0.10, 0.028, color, shadow)
        _capsule(ax, cx+math.cos(rad)*0.10, cy-math.sin(rad)*0.10,
                 cx+math.cos(rad)*0.22-math.sin(rad)*0.14,
                 cy-math.sin(rad)*0.22-math.cos(rad)*0.14, 0.028, color, shadow)
        bx = cx-math.sin(rad)*0.14; by = cy-math.cos(rad)*0.14
        _capsule(ax, bx, by, bx-math.sin(rad+0.5)*0.24,
                 by-math.cos(rad+0.5)*0.24, 0.034, color, shadow)
        _capsule(ax, bx, by, bx-math.sin(rad-0.5)*0.22,
                 by-math.cos(rad-0.5)*0.22, 0.034, color, shadow)

    else:
        t = (p-0.75)/0.25; gnd = 0.24
        ax.axhline(gnd, color="#263238", lw=3, alpha=0.8, zorder=1)
        _circle(ax, 0.50, gnd, 0.26+t*0.04, "#000000", zorder=1, alpha=0.18)
        bx = 0.18; by = gnd+0.05
        _torso(ax, bx+0.22, by, 0.44, 0.10, angle_deg=0, color=color, shadow=shadow)
        _circle(ax, bx+0.46, by+0.01, 0.092, color, zorder=4)
        _circle(ax, bx+0.485, by+0.03, 0.028, "white", zorder=5, alpha=0.22)
        _capsule(ax, bx+0.30, by+0.06, bx+0.22, by+0.22, 0.028, color, shadow)
        _capsule(ax, bx+0.14, by+0.06, bx+0.06, by+0.20, 0.028, color, shadow)
        _capsule(ax, bx+0.00, by-0.01, bx-0.16, by+0.08, 0.034, color, shadow)
        _capsule(ax, bx+0.00, by-0.03, bx-0.14, by-0.12, 0.034, color, shadow)
        if t > 0.4:
            for mx, my in [(0.26,0.33),(0.40,0.35),(0.33,0.29)]:
                ax.plot(mx, my, "*", color=glow,
                        markersize=10*t, alpha=t*0.9, zorder=6)
        if alert:
            for ri, al in [(0.30,0.12),(0.38,0.07),(0.46,0.04)]:
                _circle(ax, 0.50, gnd+0.05, ri, color, zorder=1, alpha=al*(1-t*0.3))

    if alert:
        ax.text(0.5, 0.02, "⚠  FALL DETECTED", ha="center", va="bottom",
                fontsize=11, fontweight="bold", color="#e74c3c",
                transform=ax.transAxes,
                path_effects=[pe.withStroke(linewidth=3, foreground="#000000")])
    else:
        ax.text(0.5, 0.02, f"● {C.CLASS_NAMES[0].upper()}", ha="center",
                va="bottom", fontsize=9, color="#4fc3f7",
                transform=ax.transAxes, alpha=0.8)


def rolling_predict(model, sample, upto, device):
    x = sample.copy()
    if upto < C.TIME_STEPS: x[upto:] = 0
    xt = (torch.tensor(x, dtype=torch.float32)
          .reshape(1, 1, C.TIME_STEPS, C.FEATURES).to(device))
    with torch.no_grad():
        p = torch.softmax(model(xt), 1)[0].cpu()
    return int(p.argmax()), float(p.max()), p.numpy()


def make_demo(model_name="cnnlstm", out_name="fall_demo.gif"):
    device = get_device()
    model  = models.build(model_name).to(device)
    model.load_state_dict(
        torch.load(C.OUTPUT_DIR / f"{model_name}.pt", map_location=device))
    model.eval()

    _, _, _, _, X_test, y_test = load_ut_har()
    fall_ids = np.where(y_test == C.FALL_IDX)[0]
    if len(fall_ids) == 0:
        raise RuntimeError("No fall samples in test set — check FALL_IDX.")
    sample = X_test[fall_ids[0], 0]

    frames = list(range(10, C.TIME_STEPS + 1, 8))
    cache  = [rolling_predict(model, sample, u, device) for u in frames]

    fig    = plt.figure(figsize=(13, 5.5), facecolor="#0a1929")
    ax_csi = fig.add_axes([0.03, 0.13, 0.42, 0.74])
    ax_fig = fig.add_axes([0.48, 0.08, 0.24, 0.84])
    ax_bar = fig.add_axes([0.75, 0.13, 0.22, 0.74])
    CLASS_COLORS = ["#5c9bd6","#e74c3c","#2ecc71","#f39c12",
                    "#9b59b6","#1abc9c","#95a5a6"]

    def draw(i):
        ax_csi.clear(); ax_fig.clear(); ax_bar.clear()
        # Remove stale progress axes
        for ax in fig.axes[3:]: fig.delaxes(ax)

        u = frames[i]; cls, conf, probs = cache[i]
        is_fall = (cls == C.FALL_IDX) and conf >= C.ALERT_THRESHOLD
        phase   = u / C.TIME_STEPS

        # CSI heatmap
        disp = sample.copy(); disp[u:] = 0
        ax_csi.imshow(disp.T, aspect="auto", cmap="viridis", origin="upper")
        ax_csi.axvline(u-1, color="#e07b39", lw=2, alpha=0.85)
        ax_csi.set_title(f"WiFi CSI signal stream   (t = {u} / {C.TIME_STEPS})",
                         color="white", fontsize=10, pad=5, fontweight="bold")
        ax_csi.set_xlabel("time step →", color="#78909c", fontsize=8)
        ax_csi.set_ylabel("subcarrier",  color="#78909c", fontsize=8)
        ax_csi.tick_params(colors="#78909c", labelsize=7)
        for sp in ax_csi.spines.values(): sp.set_edgecolor("#1e3a5f")
        ax_csi.set_facecolor("#0a1929")

        # Progress bar
        prog = fig.add_axes([0.03, 0.08, 0.42, 0.03])
        prog.set_xlim(0, C.TIME_STEPS); prog.set_ylim(0, 1)
        prog.barh(0.5, u, height=1,
                  color="#e74c3c" if is_fall else "#4fc3f7", alpha=0.7)
        prog.axis("off"); prog.set_facecolor("#0a1929")
        prog.text(C.TIME_STEPS/2, 0.5, f"{100*u//C.TIME_STEPS}%",
                  ha="center", va="center", fontsize=7, color="white")

        # Human figure
        draw_human(ax_fig, phase, alert=is_fall)
        ax_fig.set_title("Live prediction", color="white",
                         fontsize=10, pad=5, fontweight="bold")
        ax_fig.text(0.5, -0.04,
                    f"{C.CLASS_NAMES[cls].upper()}  {conf*100:.0f}%",
                    ha="center", va="top", fontsize=9,
                    color="#e74c3c" if is_fall else "#4fc3f7",
                    transform=ax_fig.transAxes, fontweight="bold")

        # Probability bars
        colors = [("#e74c3c" if j == C.FALL_IDX else c)
                  for j, c in enumerate(CLASS_COLORS)]
        bars = ax_bar.barh(C.CLASS_NAMES, probs,
                           color=colors, edgecolor="none", height=0.65)
        if cls < len(bars):
            bars[cls].set_edgecolor("white"); bars[cls].set_linewidth(2.5)
        ax_bar.set_xlim(0, 1.05)
        ax_bar.set_title("Class probabilities", color="white",
                         fontsize=10, pad=5, fontweight="bold")
        ax_bar.tick_params(colors="#78909c", labelsize=8)
        ax_bar.set_facecolor("#0a1929")
        for sp in ax_bar.spines.values(): sp.set_visible(False)
        ax_bar.set_xlabel("probability", color="#78909c", fontsize=8)
        ax_bar.tick_params(axis='y', colors="#b0bec5")
        for bar, p_val in zip(bars, probs):
            if p_val > 0.04:
                ax_bar.text(p_val+0.01, bar.get_y()+bar.get_height()/2,
                            f"{p_val:.2f}", va="center",
                            color="white", fontsize=7, fontweight="bold")
        fig.patch.set_facecolor("#0a1929")

    anim = animation.FuncAnimation(fig, draw, frames=len(frames), interval=110)
    out  = C.OUTPUT_DIR / out_name
    anim.save(out, writer="pillow", fps=9, dpi=120)
    plt.close()
    print(f"Saved demo GIF -> {out}")
    return out


if __name__ == "__main__":
    make_demo()
