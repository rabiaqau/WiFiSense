"""
WiFiSense — Streamlit web app for privacy-preserving fall detection.

Professional product layout with tabbed sections (Demo / How it Works /
Results / About). Logo, hero, feature cards, credibility strip, footer.
Light theme, single locked teal/cyan palette.

Run locally:   streamlit run app.py
Deployed on:   Streamlit Community Cloud (free)
"""
import os
import base64
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Config + locked brand palette
# ─────────────────────────────────────────────────────────────────────────────
TIME_STEPS, FEATURES, NUM_CLASSES = 250, 90, 7
CLASS_NAMES = ["lie down", "fall", "walk", "run", "sit down", "stand up", "empty"]
CLASS_ICONS = ["🛏️", "🚨", "🚶", "🏃", "🪑", "🧍", "⬜"]
FALL_IDX, ALERT_THRESHOLD = 1, 0.5

TEAL, TEAL_DARK, CYAN = "#0d9488", "#0f766e", "#06b6d4"
INK, SLATE, MIST, LINE, BG, RED = "#0f172a", "#64748b", "#94a3b8", "#e2e8f0", "#f8fafc", "#dc2626"

def _b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

favicon = "assets/favicon.png" if os.path.exists("assets/favicon.png") else "📡"
st.set_page_config(page_title="WiFiSense — Fall Detection", page_icon=favicon,
                   layout="wide", initial_sidebar_state="expanded")

# ─────────────────────────────────────────────────────────────────────────────
# Styles
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@600&display=swap');
    html, body, [class*="css"] {{ font-family: 'Inter', -apple-system, sans-serif; }}
    .stApp {{ background: {BG}; }}
    .block-container {{ padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1160px; }}

    .brand {{ display: flex; align-items: center; gap: 12px; margin-bottom: 4px; }}
    .brand img {{ width: 40px; height: 40px; }}
    .brand .name {{ font-size: 1.35rem; font-weight: 800; color: {INK}; letter-spacing: -0.3px; }}
    .brand .name span {{ color: {TEAL}; }}

    .hero-title {{ font-size: 2.4rem; font-weight: 800; color: {INK}; letter-spacing: -0.8px; line-height: 1.1; margin: 6px 0 10px 0; }}
    .hero-title .accent {{ color: {TEAL}; }}
    .hero-sub {{ font-size: 1.05rem; color: {SLATE}; line-height: 1.6; max-width: 640px; margin-bottom: 6px; }}

    .feat-card {{ background: white; border: 1px solid {LINE}; border-radius: 14px; padding: 20px; height: 100%; box-shadow: 0 1px 3px rgba(0,0,0,0.04); transition: all 0.2s ease; }}
    .feat-card:hover {{ box-shadow: 0 6px 20px rgba(13,148,136,0.10); transform: translateY(-2px); }}
    .feat-icon {{ width: 44px; height: 44px; border-radius: 11px; background: #ccfbf1; display: flex; align-items: center; justify-content: center; font-size: 1.4rem; margin-bottom: 12px; }}
    .feat-card h4 {{ font-size: 1rem; font-weight: 700; color: {INK}; margin: 0 0 6px 0; }}
    .feat-card p {{ font-size: 0.86rem; color: {SLATE}; line-height: 1.5; margin: 0; }}

    .sec-label {{ font-size: 0.76rem; font-weight: 700; text-transform: uppercase; letter-spacing: 1.1px; color: {TEAL}; margin: 4px 0 8px 0; }}
    .card-title {{ font-size: 0.76rem; font-weight: 700; text-transform: uppercase; letter-spacing: 1.1px; color: {SLATE}; margin: 6px 0 10px 0; }}

    .result-fall {{ background: linear-gradient(135deg, {RED} 0%, #b91c1c 100%); color: white; padding: 24px 18px; border-radius: 14px; text-align: center; font-size: 1.5rem; font-weight: 800; box-shadow: 0 8px 24px rgba(220,38,38,0.28); animation: pulse 1.6s ease-in-out infinite; }}
    @keyframes pulse {{ 0%,100%{{box-shadow:0 8px 24px rgba(220,38,38,0.28);}} 50%{{box-shadow:0 8px 36px rgba(220,38,38,0.5);}} }}
    .result-safe {{ background: linear-gradient(135deg, {TEAL} 0%, {TEAL_DARK} 100%); color: white; padding: 24px 18px; border-radius: 14px; text-align: center; font-size: 1.4rem; font-weight: 800; box-shadow: 0 8px 24px rgba(13,148,136,0.25); }}
    .result-idle {{ background: white; border: 1px dashed #cbd5e1; color: {MIST}; padding: 24px 18px; border-radius: 14px; text-align: center; font-weight: 500; }}

    [data-testid="stMetricValue"] {{ font-size: 1.7rem; font-weight: 800; color: {TEAL}; }}
    [data-testid="stSidebar"] {{ background: white; border-right: 1px solid {LINE}; }}

    .stButton > button {{ background: linear-gradient(135deg, {TEAL} 0%, {CYAN} 100%); color: white; font-weight: 700; font-size: 1rem; border: none; border-radius: 10px; padding: 12px; box-shadow: 0 4px 14px rgba(13,148,136,0.3); transition: all 0.2s ease; }}
    .stButton > button:hover {{ transform: translateY(-1px); box-shadow: 0 6px 20px rgba(13,148,136,0.45); }}

    .cred {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; background: #f0fdfa; border: 1px solid #99f6e4; border-radius: 12px; padding: 12px 18px; margin: 6px 0; }}
    .cred span {{ color: {TEAL_DARK}; font-size: 0.85rem; font-weight: 600; }}
    .cred .dot {{ color: #5eead4; }}

    .stat-row {{ display: flex; gap: 12px; margin-top: 6px; flex-wrap: wrap; }}
    .stat-pill {{ flex: 1; min-width: 110px; background: white; border: 1px solid {LINE}; border-radius: 12px; padding: 14px 10px; text-align: center; }}
    .stat-pill .num {{ font-size: 1.5rem; font-weight: 800; color: {TEAL}; font-family: 'JetBrains Mono', monospace; }}
    .stat-pill .lbl {{ font-size: 0.66rem; color: {MIST}; text-transform: uppercase; letter-spacing: 0.7px; margin-top: 2px; }}

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {LINE}; }}
    .stTabs [data-baseweb="tab"] {{ font-weight: 600; color: {SLATE}; padding: 10px 18px; }}
    .stTabs [aria-selected="true"] {{ color: {TEAL} !important; }}

    /* Methodology pipeline steps */
    .pipe {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: stretch; margin: 10px 0; }}
    .pipe-step {{ flex: 1; min-width: 140px; background: white; border: 1px solid {LINE}; border-radius: 12px; padding: 14px; text-align: center; }}
    .pipe-step .n {{ display:inline-block; width:24px; height:24px; line-height:24px; border-radius:50%; background:{TEAL}; color:white; font-weight:700; font-size:0.8rem; margin-bottom:8px; }}
    .pipe-step h5 {{ margin: 0 0 4px 0; font-size: 0.9rem; color: {INK}; font-weight: 700; }}
    .pipe-step p {{ margin: 0; font-size: 0.76rem; color: {SLATE}; }}
    .pipe-arrow {{ display:flex; align-items:center; color:{MIST}; font-size:1.2rem; }}

    /* Results table */
    .rtable {{ width:100%; border-collapse:collapse; margin:10px 0; font-size:0.9rem; }}
    .rtable th {{ background:{TEAL}; color:white; padding:10px; text-align:left; font-weight:600; }}
    .rtable th:first-child {{ border-radius:8px 0 0 0; }}
    .rtable th:last-child {{ border-radius:0 8px 0 0; }}
    .rtable td {{ padding:10px; border-bottom:1px solid {LINE}; color:{INK}; }}
    .rtable tr:last-child td {{ border-bottom:none; }}
    .rtable .best {{ background:#f0fdfa; font-weight:700; }}

    .footer {{ border-top: 1px solid {LINE}; margin-top: 32px; padding-top: 18px; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 10px; color: {MIST}; font-size: 0.82rem; }}
    .footer a {{ color: {TEAL}; text-decoration: none; font-weight: 600; }}

    #MainMenu, footer {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────────────
class CNN1D(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(90, 128, 7, padding=3), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.3),
            nn.Conv1d(128, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.3),
            nn.Conv1d(128, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(64, num_classes))
    def forward(self, x):
        x = x.squeeze(1).permute(0, 2, 1)
        return self.fc(self.net(x).squeeze(-1))


class CNNLSTM(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(90, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(128, 128, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, num_classes))
    def forward(self, x):
        x = x.squeeze(1).permute(0, 2, 1)
        x = self.cnn(x).permute(0, 2, 1)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


@st.cache_resource
def load_model(name):
    model = CNNLSTM() if name == "CNN-LSTM" else CNN1D()
    w = "outputs/cnnlstm.pt" if name == "CNN-LSTM" else "outputs/cnn1d.pt"
    model.load_state_dict(torch.load(w, map_location="cpu")); model.eval()
    return model


@st.cache_data
def load_samples():
    d = np.load("app_data/demo_samples.npz")
    return d["X"], d["y"]


def predict(model, sample):
    xt = torch.tensor(sample, dtype=torch.float32).reshape(1, 1, TIME_STEPS, FEATURES)
    with torch.no_grad():
        p = torch.softmax(model(xt), 1)[0].numpy()
    return int(p.argmax()), float(p.max()), p


CSI_CMAP = LinearSegmentedColormap.from_list(
    "csi", ["#0f172a", "#155e63", TEAL, CYAN, "#67e8f9", "#ecfeff"])


# ═════════════════════════════════════════════════════════════════════════════
# HEADER
# ═════════════════════════════════════════════════════════════════════════════
if os.path.exists("assets/logo.png"):
    st.markdown(
        f'<div class="brand"><img src="data:image/png;base64,{_b64("assets/logo.png")}"/>'
        f'<span class="name">WiFi<span>Sense</span></span></div>', unsafe_allow_html=True)

if os.path.exists("assets/header_banner.png"):
    st.image("assets/header_banner.png", use_container_width=True)

st.markdown('<div class="hero-title">Fall detection that respects <span class="accent">privacy</span>.</div>',
            unsafe_allow_html=True)
st.markdown('<div class="hero-sub">WiFiSense detects when a person falls using only ordinary '
            'WiFi signals — no camera, no wearable. Ideal for elderly care, where safety and '
            'dignity both matter.</div>', unsafe_allow_html=True)

f1, f2, f3 = st.columns(3, gap="medium")
with f1:
    st.markdown('<div class="feat-card"><div class="feat-icon">🔒</div><h4>Privacy-First</h4>'
                '<p>Reads only signal disturbance — never an image, video, or face. '
                'Works in the dark and through walls.</p></div>', unsafe_allow_html=True)
with f2:
    st.markdown('<div class="feat-card"><div class="feat-icon">⚡</div><h4>Real-Time</h4>'
                '<p>Detects a fall the moment it happens and raises an alert to a '
                'caregiver — no button, nothing to wear.</p></div>', unsafe_allow_html=True)
with f3:
    st.markdown('<div class="feat-card"><div class="feat-icon">🪶</div><h4>Lightweight</h4>'
                '<p>Compact neural networks under 400K parameters that run on '
                'ordinary hardware — no GPU or cloud required.</p></div>', unsafe_allow_html=True)

st.markdown('<div class="cred"><span>✓ Trained on the UT-HAR benchmark</span>'
            '<span class="dot">•</span><span>94.4% test accuracy</span>'
            '<span class="dot">•</span><span>100% fall recall</span>'
            '<span class="dot">•</span><span>Validated against published research (SenseFi, 2023)</span></div>',
            unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# TABS — Demo / How it Works / Results / About
# ═════════════════════════════════════════════════════════════════════════════
tab_demo, tab_how, tab_results, tab_about = st.tabs(
    ["🔮  Live Demo", "🧠  How It Works", "📊  Results", "📄  About"])

# ── Load resources ───────────────────────────────────────────────────────────
try:
    X, y = load_samples()
    data_ok = True
except FileNotFoundError as e:
    data_ok = False
    load_err = str(e)

options = list(range(len(y))) if data_ok else []
def fmt(i): return f"{CLASS_ICONS[y[i]]}  Sample {i}  ·  {CLASS_NAMES[y[i]]}"

# Sidebar controls (shared)
with st.sidebar:
    if os.path.exists("assets/logo.png"):
        st.markdown(f'<div style="text-align:center;margin-bottom:8px;">'
                    f'<img src="data:image/png;base64,{_b64("assets/logo.png")}" width="64"/></div>',
                    unsafe_allow_html=True)
    st.markdown("## ⚙️ Control Panel")
    st.markdown("**1. Choose model**")
    model_name = st.selectbox("Model", ["CNN-LSTM", "1D-CNN"], label_visibility="collapsed")
    st.caption({"CNN-LSTM": "389K params · 91% F1 · temporal patterns",
                "1D-CNN": "189K params · 93% F1 · fast & lightweight"}[model_name])
    if data_ok:
        st.markdown("**2. Choose a CSI sample**")
        picked = st.selectbox("Sample", options, format_func=fmt, key="sample_idx",
                              label_visibility="collapsed")
        st.markdown("<br>", unsafe_allow_html=True)
        predict_clicked = st.button("🔮  PREDICT ACTIVITY", type="primary", use_container_width=True)
    else:
        predict_clicked = False
        picked = 0
    st.markdown("---")
    st.caption("Samples are real WiFi CSI recordings from the UT-HAR held-out test set.")

# ── TAB 1: DEMO ──────────────────────────────────────────────────────────────
with tab_demo:
    if not data_ok:
        st.error("Demo data not found. Run `python scripts/make_demo_samples.py` and commit "
                 "`app_data/demo_samples.npz`.\n\n" + load_err)
    else:
        model = load_model(model_name)
        sample = X[picked]
        true_label = CLASS_NAMES[y[picked]]

        st.caption("Pick a sample in the sidebar, then press **Predict Activity**.")
        col1, col2 = st.columns([1.35, 1], gap="large")
        with col1:
            st.markdown('<div class="card-title">📶 WiFi CSI Signal</div>', unsafe_allow_html=True)
            st.caption(f"Selected: **Sample {picked}** · true activity: "
                       f"**{CLASS_ICONS[y[picked]]} {true_label}**")
            fig, ax = plt.subplots(figsize=(7, 3.6))
            im = ax.imshow(sample.T, aspect="auto", cmap=CSI_CMAP, origin="upper")
            ax.set_xlabel("time step"); ax.set_ylabel("subcarrier")
            ax.set_title("Channel State Information heatmap")
            fig.colorbar(im, ax=ax, fraction=0.03)
            st.pyplot(fig); plt.close(fig)
        with col2:
            st.markdown('<div class="card-title">🎯 Model Prediction</div>', unsafe_allow_html=True)
            if not predict_clicked:
                st.markdown('<div class="result-idle">👈 Select a sample and press '
                            '<strong>Predict Activity</strong><br>to run the neural network.</div>',
                            unsafe_allow_html=True)
            else:
                with st.spinner("Analyzing CSI signal…"):
                    pred_idx, confidence, probs = predict(model, sample)
                pred_label = CLASS_NAMES[pred_idx]
                is_fall = (pred_idx == FALL_IDX) and confidence >= ALERT_THRESHOLD
                correct = (pred_idx == y[picked])
                if is_fall:
                    st.markdown('<div class="result-fall">⚠️ FALL DETECTED</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="result-safe">{CLASS_ICONS[pred_idx]} {pred_label.upper()}</div>',
                                unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                m1, m2 = st.columns(2)
                m1.metric("Confidence", f"{confidence*100:.1f}%")
                m2.metric("Model", model_name)
                if correct:
                    st.success(f"✓ Correct — true label was **{true_label}**")
                else:
                    st.warning(f"✗ Predicted **{pred_label}** · actual was **{true_label}**")

        if predict_clicked:
            st.markdown('<div class="card-title">📊 Class Probability Distribution</div>',
                        unsafe_allow_html=True)
            fig2, ax2 = plt.subplots(figsize=(10, 2.9))
            colors = [RED if i == FALL_IDX else TEAL for i in range(NUM_CLASSES)]
            labels = [f"{CLASS_ICONS[i]} {CLASS_NAMES[i]}" for i in range(NUM_CLASSES)]
            bars = ax2.barh(labels, probs, color=colors, height=0.62)
            bars[pred_idx].set_edgecolor("black"); bars[pred_idx].set_linewidth(2)
            ax2.set_xlim(0, 1); ax2.set_xlabel("probability")
            for bar, p in zip(bars, probs):
                if p > 0.03:
                    ax2.text(p + 0.015, bar.get_y() + bar.get_height()/2, f"{p:.2f}",
                             va="center", fontsize=9, fontweight="bold")
            st.pyplot(fig2); plt.close(fig2)

# ── TAB 2: HOW IT WORKS ──────────────────────────────────────────────────────
with tab_how:
    st.markdown('<div class="sec-label">Methodology</div>', unsafe_allow_html=True)
    st.markdown("#### From WiFi signal to fall alert")
    st.markdown("""
    As a person moves through a room, their body disturbs the WiFi signals travelling
    through it — like ripples in a pond. A fall produces a sharp, distinctive
    disturbance. WiFiSense reads the fine-grained **Channel State Information (CSI)**
    and a neural network classifies the activity, without ever capturing an image.
    """)
    st.markdown("""
    <div class="pipe">
      <div class="pipe-step"><span class="n">1</span><h5>Capture</h5><p>WiFi router / ESP32 records CSI</p></div>
      <div class="pipe-arrow">→</div>
      <div class="pipe-step"><span class="n">2</span><h5>Signal</h5><p>250 × 90 CSI matrix</p></div>
      <div class="pipe-arrow">→</div>
      <div class="pipe-step"><span class="n">3</span><h5>CNN</h5><p>Spots local patterns</p></div>
      <div class="pipe-arrow">→</div>
      <div class="pipe-step"><span class="n">4</span><h5>LSTM</h5><p>Reads them over time</p></div>
      <div class="pipe-arrow">→</div>
      <div class="pipe-step"><span class="n">5</span><h5>Alert</h5><p>Fall → notify caregiver</p></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("##### The signal")
    st.markdown("""
    Each CSI sample is a **250 × 90 matrix** — 250 time steps by 90 features
    (30 subcarriers × 3 antennas). This is literally what the model "sees": not a
    picture of a person, but the disturbance their movement caused in the WiFi.
    """)
    st.markdown("##### The two models")
    st.markdown("""
    - **1D-CNN** — convolutions slide along the time axis to detect local signal shapes. Fast and lightweight.
    - **CNN-LSTM** — a CNN feature extractor feeds a bidirectional LSTM that reads the
      patterns *in sequence*, capturing the temporal story of a fall (standing → tipping → impact → stillness).
    """)
    if os.path.exists("outputs/fall_demo.gif"):
        st.markdown("##### Live inference demo")
        st.image("outputs/fall_demo.gif", use_container_width=True)

# ── TAB 3: RESULTS ───────────────────────────────────────────────────────────
with tab_results:
    st.markdown('<div class="sec-label">Evaluation</div>', unsafe_allow_html=True)
    st.markdown("#### Performance on the UT-HAR test set")
    st.markdown("""
    Evaluated with 3-fold cross-validation and a held-out test set never seen during
    training. **Both models catch 100% of falls** — the metric that matters most for a
    safety system, where a missed fall is far costlier than a false alarm.
    """)
    st.markdown("""
    <table class="rtable">
      <tr><th>Model</th><th>Parameters</th><th>Test Accuracy</th><th>Fall Recall</th><th>Fall Precision</th><th>Fall F1</th></tr>
      <tr class="best"><td>1D-CNN</td><td>189K</td><td>94.4%</td><td>100%</td><td>87%</td><td>93%</td></tr>
      <tr><td>CNN-LSTM</td><td>389K</td><td>91.0%</td><td>100%</td><td>83%</td><td>91%</td></tr>
    </table>
    """, unsafe_allow_html=True)
    st.caption("Interesting finding: on this small dataset the simpler 1D-CNN "
               "generalises slightly better than the higher-capacity CNN-LSTM.")

    r1, r2 = st.columns(2, gap="large")
    with r1:
        if os.path.exists("outputs/results_cnnlstm.png"):
            st.markdown("##### CNN-LSTM — curves & confusion matrix")
            st.image("outputs/results_cnnlstm.png", use_container_width=True)
    with r2:
        if os.path.exists("outputs/results_cnn1d.png"):
            st.markdown("##### 1D-CNN — curves & confusion matrix")
            st.image("outputs/results_cnn1d.png", use_container_width=True)

# ── TAB 4: ABOUT ─────────────────────────────────────────────────────────────
with tab_about:
    st.markdown('<div class="sec-label">Project</div>', unsafe_allow_html=True)
    st.markdown("#### About WiFiSense")
    st.markdown("""
    WiFiSense is a privacy-preserving fall-detection system that uses only ordinary
    WiFi signals — no camera, no wearable. It targets elderly care and assisted living,
    where falls are a leading cause of injury and where cameras are unacceptably
    intrusive in private spaces like bedrooms and bathrooms.

    **Dataset.** UT-HAR — WiFi CSI collected with an Intel 5300 NIC using the Linux
    802.11n CSI Tool. Seven activity classes including *fall*, ~3,977 samples.

    **Tech stack.** PyTorch (models) · scikit-learn (metrics) · NumPy · Streamlit (web app) ·
    Matplotlib (visualisation). Deployed on Streamlit Community Cloud.

    **Limitations (stated honestly).** Single-occupant only; WiFi sensing is
    environment-sensitive and may need retraining across rooms; UT-HAR is a small dataset.

    **Future work.** Cross-dataset generalisation (NTU-Fi HAR), additional architectures
    (2D-CNN, CNN-GRU), edge deployment via quantisation, and explainability analysis.
    """)
    st.markdown("##### References")
    st.markdown("""
    1. Yang et al., *SenseFi: A Library and Benchmark on Deep-Learning-Empowered WiFi Human Sensing*, Patterns (Cell Press), 2023.
    2. Yousefi et al., *A Survey on Behaviour Recognition Using WiFi CSI*, IEEE Communications Magazine, 2017.
    3. Halperin et al., *Tool Release: Gathering 802.11n Traces with CSI*, ACM SIGCOMM CCR, 2011.
    4. Wakili et al., *Evaluating BiLSTM and CNN+GRU for HAR Using WiFi CSI*, arXiv:2506.11165, 2025.
    """)

# ═════════════════════════════════════════════════════════════════════════════
# Stat strip + footer (always visible)
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<div class="stat-row">
    <div class="stat-pill"><div class="num">94.4%</div><div class="lbl">Test Accuracy</div></div>
    <div class="stat-pill"><div class="num">100%</div><div class="lbl">Fall Recall</div></div>
    <div class="stat-pill"><div class="num">93%</div><div class="lbl">Fall F1 Score</div></div>
    <div class="stat-pill"><div class="num">189K</div><div class="lbl">Parameters</div></div>
    <div class="stat-pill"><div class="num">7</div><div class="lbl">Activity Classes</div></div>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="footer">
    <div>© 2025 WiFiSense · Built with PyTorch &amp; Streamlit</div>
    <div>Dataset: UT-HAR · Ref: SenseFi (Patterns, 2023) · Yousefi et al. (IEEE, 2017)</div>
</div>
""", unsafe_allow_html=True)
