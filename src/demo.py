"""
Visual demo: replays a real fall CSI sample time-step by time-step while an
anatomically-proportioned human figure animates from standing through
stumbling to fallen, with the model's live prediction beside it.

The figure is skeleton-based: joint positions are defined in a local body
frame, interpolated between keyframe poses with smoothstep easing, then
rotated and translated as a rigid body. This keeps proportions correct
throughout the fall instead of distorting the limbs.

Saves a GIF (and an MP4 if ffmpeg is available).
"""
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import animation
from matplotlib.patches import Circle, Polygon

from . import config as C
from . import models
from .data_loader import load_ut_har
from .utils import get_device

# ── Palette (matches the web app) ────────────────────────────────────────────
BG      = "#f8fafc"
INK     = "#0f172a"
SLATE   = "#64748b"
LINE    = "#e2e8f0"
TEAL    = "#0d9488"
RED     = "#dc2626"

BODY_OK   = "#4a90d9"   # calm blue while monitoring
EDGE_OK   = "#1b4f8a"
DARK_OK   = "#2f6fb0"
BODY_HIT  = "#e05252"   # red once a fall is detected
EDGE_HIT  = "#8f2020"
DARK_HIT  = "#b03a3a"


# ═════════════════════════════════════════════════════════════════════════════
# Skeleton poses — local body frame, origin at hip centre, +y is up.
# Roughly a 7.5-head figure so proportions read as human.
# ═════════════════════════════════════════════════════════════════════════════
JOINTS = ["head", "neck", "shL", "shR", "elL", "elR", "haL", "haR",
          "hipL", "hipR", "knL", "knR", "ftL", "ftR"]

STAND = {
    "head": (0.00, 0.575), "neck": (0.00, 0.430),
    "shL": (-0.130, 0.405), "shR": (0.130, 0.405),
    "elL": (-0.175, 0.215), "elR": (0.175, 0.215),
    "haL": (-0.190, 0.030), "haR": (0.190, 0.030),
    "hipL": (-0.080, 0.000), "hipR": (0.080, 0.000),
    "knL": (-0.090, -0.250), "knR": (0.090, -0.250),
    "ftL": (-0.095, -0.490), "ftR": (0.095, -0.490),
}

# Balance lost: arms come up, one leg steps out to catch the weight.
STUMBLE = {
    "head": (0.02, 0.560), "neck": (0.01, 0.415),
    "shL": (-0.135, 0.395), "shR": (0.125, 0.400),
    "elL": (-0.245, 0.290), "elR": (0.230, 0.300),
    "haL": (-0.310, 0.400), "haR": (0.300, 0.410),
    "hipL": (-0.080, 0.000), "hipR": (0.080, 0.000),
    "knL": (-0.150, -0.230), "knR": (0.130, -0.245),
    "ftL": (-0.230, -0.440), "ftR": (0.180, -0.480),
}

# Mid-fall: arms thrown forward to break the impact, legs trailing.
FALLING = {
    "head": (0.05, 0.545), "neck": (0.03, 0.405),
    "shL": (-0.130, 0.390), "shR": (0.130, 0.395),
    "elL": (-0.290, 0.330), "elR": (0.285, 0.340),
    "haL": (-0.410, 0.230), "haR": (0.400, 0.245),
    "hipL": (-0.080, 0.000), "hipR": (0.080, 0.000),
    "knL": (-0.120, -0.240), "knR": (0.100, -0.250),
    "ftL": (-0.190, -0.455), "ftR": (0.140, -0.470),
}

# On the ground: knees drawn up, arms bent near the head.
FALLEN = {
    "head": (0.02, 0.540), "neck": (0.01, 0.400),
    "shL": (-0.125, 0.385), "shR": (0.125, 0.390),
    "elL": (-0.250, 0.300), "elR": (0.250, 0.310),
    "haL": (-0.330, 0.430), "haR": (0.330, 0.440),
    "hipL": (-0.080, 0.000), "hipR": (0.080, 0.000),
    "knL": (-0.180, -0.185), "knR": (0.160, -0.205),
    "ftL": (-0.130, -0.400), "ftR": (0.115, -0.415),
}

# (phase, pose, whole-body rotation in degrees, translation)
KEYFRAMES = [
    (0.00, STAND,     0.0, (0.00,  0.00)),
    (0.42, STAND,    -4.0, (0.02,  0.00)),
    (0.60, STUMBLE, -26.0, (0.06, -0.03)),
    (0.80, FALLING, -62.0, (0.13, -0.14)),
    (1.00, FALLEN,  -90.0, (0.20, -0.26)),
]


def _lerp(a, b, t):
    return a + (b - a) * t


def _pose_at(phase):
    """Interpolate pose, rotation and translation for a phase in [0, 1]."""
    phase = float(np.clip(phase, 0.0, 1.0))
    for i in range(len(KEYFRAMES) - 1):
        p0, pose0, rot0, tr0 = KEYFRAMES[i]
        p1, pose1, rot1, tr1 = KEYFRAMES[i + 1]
        if p0 <= phase <= p1:
            u = 0.0 if p1 == p0 else (phase - p0) / (p1 - p0)
            u = u * u * (3 - 2 * u)                      # smoothstep easing
            pose = {k: (_lerp(pose0[k][0], pose1[k][0], u),
                        _lerp(pose0[k][1], pose1[k][1], u)) for k in JOINTS}
            return (pose,
                    _lerp(rot0, rot1, u),
                    (_lerp(tr0[0], tr1[0], u), _lerp(tr0[1], tr1[1], u)))
    return FALLEN, -90.0, KEYFRAMES[-1][3]


def _to_world(pose, rot_deg, trans, origin, scale):
    """Rotate + translate the local skeleton into axes coordinates."""
    th = np.radians(rot_deg)
    c, s = np.cos(th), np.sin(th)
    out = {}
    for k, (x, y) in pose.items():
        xr = x * c - y * s
        yr = x * s + y * c
        out[k] = (origin[0] + (xr + trans[0]) * scale,
                  origin[1] + (yr + trans[1]) * scale)
    return out


def _limb(ax, p, q, width, fill, edge):
    """A rounded capsule limb with an outline."""
    ax.plot([p[0], q[0]], [p[1], q[1]], color=fill, lw=width,
            solid_capstyle="round", zorder=3,
            path_effects=[pe.withStroke(linewidth=width + 2.6, foreground=edge)])


def draw_person(ax, phase, alert=False, origin=(0.5, 0.44), scale=0.60):
    """Draw the figure at a given phase of the fall (0 = standing, 1 = fallen)."""
    pose, rot, trans = _pose_at(phase)
    J = _to_world(pose, rot, trans, origin, scale)

    fill = BODY_HIT if alert else BODY_OK
    edge = EDGE_HIT if alert else EDGE_OK
    dark = DARK_HIT if alert else DARK_OK
    k = scale / 0.60

    # ground line + contact shadow that spreads as the body goes down
    ground_y = 0.14
    ax.plot([0.06, 0.94], [ground_y, ground_y], color="#cfd8e3", lw=2, zorder=1)
    spread = 0.10 + 0.20 * min(1.0, max(0.0, (phase - 0.5) / 0.5))
    ax.add_patch(Circle(((J["hipL"][0] + J["hipR"][0]) / 2, ground_y),
                        spread, color="#000000", alpha=0.10, zorder=1))

    # legs
    _limb(ax, J["hipL"], J["knL"], 10.0, fill, edge)
    _limb(ax, J["knL"],  J["ftL"],  8.5, fill, edge)
    _limb(ax, J["hipR"], J["knR"], 10.0, fill, edge)
    _limb(ax, J["knR"],  J["ftR"],  8.5, fill, edge)
    for f in ("ftL", "ftR"):
        ax.add_patch(Circle(J[f], 0.020 * k, color=dark, zorder=4))

    # torso — tapered polygon, shoulders wider than hips
    ax.add_patch(Polygon([J["shL"], J["shR"], J["hipR"], J["hipL"]],
                         closed=True, facecolor=fill, edgecolor=edge,
                         linewidth=2.2, joinstyle="round", zorder=3))

    # arms
    _limb(ax, J["shL"], J["elL"], 8.5, fill, edge)
    _limb(ax, J["elL"], J["haL"], 7.0, fill, edge)
    _limb(ax, J["shR"], J["elR"], 8.5, fill, edge)
    _limb(ax, J["elR"], J["haR"], 7.0, fill, edge)
    for h in ("haL", "haR"):
        ax.add_patch(Circle(J[h], 0.018 * k, color=dark, zorder=4))

    # neck + head
    _limb(ax, J["neck"], J["head"], 8.0, fill, edge)
    hr = 0.052 * k
    ax.add_patch(Circle(J["head"], hr, facecolor=fill, edgecolor=edge,
                        linewidth=2.2, zorder=5))
    ax.add_patch(Circle((J["head"][0] - hr * 0.28, J["head"][1] + hr * 0.28),
                        hr * 0.30, color="white", alpha=0.30, zorder=6))

    # impact marks once the body has landed
    if alert and phase > 0.90:
        t = (phase - 0.90) / 0.10
        cx = (J["hipL"][0] + J["hipR"][0]) / 2
        for dx, dy in [(-0.16, 0.10), (0.15, 0.13), (-0.02, 0.17)]:
            ax.plot(cx + dx, ground_y + dy, "*", color=RED,
                    markersize=9 * t, alpha=0.85 * t, zorder=6)


# ═════════════════════════════════════════════════════════════════════════════
# Inference over a growing window
# ═════════════════════════════════════════════════════════════════════════════
def rolling_predict(model, sample, upto, device):
    x = sample.copy()
    if upto < C.TIME_STEPS:
        x[upto:] = 0
    xt = (torch.tensor(x, dtype=torch.float32)
          .reshape(1, 1, C.TIME_STEPS, C.FEATURES).to(device))
    with torch.no_grad():
        p = torch.softmax(model(xt), 1)[0].cpu()
    return int(p.argmax()), float(p.max()), p.numpy()


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════
def make_demo(model_name="cnnlstm", out_name="fall_demo.gif"):
    device = get_device()
    model = models.build(model_name).to(device)
    model.load_state_dict(
        torch.load(C.OUTPUT_DIR / f"{model_name}.pt", map_location=device))
    model.eval()

    _, _, _, _, X_test, y_test = load_ut_har()
    fall_ids = np.where(y_test == C.FALL_IDX)[0]
    if len(fall_ids) == 0:
        raise RuntimeError("No fall samples in test set — check FALL_IDX.")
    sample = X_test[fall_ids[0], 0]                       # (250, 90)

    frames = list(range(10, C.TIME_STEPS + 1, 8))
    cache = [rolling_predict(model, sample, u, device) for u in frames]

    CLASS_COLORS = ["#7aa7d6", RED, "#3fae7a", "#e2a03f",
                    "#9b7bc4", "#3fb3ad", "#9aa6b4"]

    # ── Figure layout (created once) ────────────────────────────────────────
    fig = plt.figure(figsize=(13, 5.4), facecolor=BG)
    ax_csi  = fig.add_axes([0.035, 0.16, 0.40, 0.71])
    ax_prog = fig.add_axes([0.035, 0.075, 0.40, 0.035])
    ax_fig  = fig.add_axes([0.475, 0.08, 0.245, 0.82])
    ax_bar  = fig.add_axes([0.755, 0.16, 0.215, 0.71])

    def draw(i):
        for a in (ax_csi, ax_prog, ax_fig, ax_bar):
            a.clear()

        u = frames[i]
        cls, conf, probs = cache[i]
        is_fall = (cls == C.FALL_IDX) and conf >= C.ALERT_THRESHOLD
        phase = u / C.TIME_STEPS

        # ── CSI heatmap ─────────────────────────────────────────────────────
        disp = sample.copy()
        disp[u:] = 0
        ax_csi.imshow(disp.T, aspect="auto", cmap="viridis", origin="upper")
        ax_csi.axvline(u - 1, color="#e07b39", lw=2, alpha=0.9)
        ax_csi.set_title(f"WiFi CSI signal stream   (t = {u} / {C.TIME_STEPS})",
                         color=INK, fontsize=10.5, pad=6, fontweight="bold")
        ax_csi.set_xlabel("time step \u2192", color=SLATE, fontsize=8.5)
        ax_csi.set_ylabel("subcarrier", color=SLATE, fontsize=8.5)
        ax_csi.tick_params(colors=SLATE, labelsize=7.5)
        for sp in ax_csi.spines.values():
            sp.set_edgecolor(LINE)

        # ── Progress bar ────────────────────────────────────────────────────
        ax_prog.set_xlim(0, C.TIME_STEPS)
        ax_prog.set_ylim(0, 1)
        ax_prog.barh(0.5, C.TIME_STEPS, height=1.0, color="#e8edf3")
        ax_prog.barh(0.5, u, height=1.0, color=RED if is_fall else TEAL)
        ax_prog.text(C.TIME_STEPS / 2, 0.5, f"{100 * u // C.TIME_STEPS}%",
                     ha="center", va="center", fontsize=7.5,
                     color=INK, fontweight="bold")
        ax_prog.axis("off")

        # ── Human figure ────────────────────────────────────────────────────
        ax_fig.set_xlim(0, 1)
        ax_fig.set_ylim(0, 1)
        ax_fig.axis("off")
        draw_person(ax_fig, phase, alert=is_fall)
        ax_fig.set_title("Live prediction", color=INK,
                         fontsize=10.5, pad=6, fontweight="bold")

        if is_fall:
            ax_fig.text(0.5, 0.045, "\u26a0  FALL DETECTED", ha="center",
                        va="bottom", fontsize=12.5, fontweight="bold",
                        color=RED, transform=ax_fig.transAxes)
        else:
            ax_fig.text(0.5, 0.045, C.CLASS_NAMES[cls].upper(), ha="center",
                        va="bottom", fontsize=11.5, fontweight="bold",
                        color=TEAL, transform=ax_fig.transAxes)
        ax_fig.text(0.5, -0.005, f"confidence {conf * 100:.0f}%", ha="center",
                    va="top", fontsize=9, color=SLATE,
                    transform=ax_fig.transAxes)

        # ── Probability bars ────────────────────────────────────────────────
        bars = ax_bar.barh(C.CLASS_NAMES, probs, color=CLASS_COLORS, height=0.62)
        if cls < len(bars):
            bars[cls].set_edgecolor(INK)
            bars[cls].set_linewidth(1.8)
        ax_bar.set_xlim(0, 1.05)
        ax_bar.set_title("Class probabilities", color=INK,
                         fontsize=10.5, pad=6, fontweight="bold")
        ax_bar.set_xlabel("probability", color=SLATE, fontsize=8.5)
        ax_bar.tick_params(colors=SLATE, labelsize=8.5)
        ax_bar.grid(axis="x", color=LINE, zorder=0)
        ax_bar.set_axisbelow(True)
        for sp in ax_bar.spines.values():
            sp.set_visible(False)
        for bar, p_val in zip(bars, probs):
            if p_val > 0.04:
                ax_bar.text(p_val + 0.015, bar.get_y() + bar.get_height() / 2,
                            f"{p_val:.2f}", va="center", color=INK,
                            fontsize=7.5, fontweight="bold")

        fig.patch.set_facecolor(BG)

    anim = animation.FuncAnimation(fig, draw, frames=len(frames), interval=110)
    out = C.OUTPUT_DIR / out_name
    anim.save(out, writer="pillow", fps=9, dpi=110,
              savefig_kwargs={"facecolor": BG})
    print(f"Saved demo GIF -> {out}")

    try:
        mp4_out = C.OUTPUT_DIR / out_name.replace(".gif", ".mp4")
        anim2 = animation.FuncAnimation(fig, draw, frames=len(frames), interval=110)
        anim2.save(mp4_out, writer=animation.FFMpegWriter(fps=9, bitrate=1800),
                   dpi=110, savefig_kwargs={"facecolor": BG})
        print(f"Saved demo MP4 -> {mp4_out}")
    except Exception:
        print("MP4 skipped (ffmpeg not installed) — GIF is ready.")

    plt.close(fig)
    return out


if __name__ == "__main__":
    make_demo()
