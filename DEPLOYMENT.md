# 🚀 Deployment Guide — WiFiSense

This guide walks through deploying the WiFiSense fall-detection app to the
internet using **Streamlit Community Cloud** (free).

---

## Deliverables

| # | Deliverable | Location |
|---|-------------|----------|
| 1 | Trained models (CNN-LSTM, 1D-CNN) | `outputs/cnnlstm.pt`, `outputs/cnn1d.pt` |
| 2 | Training + evaluation pipeline | `src/`, `main.py` |
| 3 | Results (confusion matrix, metrics, curves) | `outputs/results_*.png` |
| 4 | Animated demo | `outputs/fall_demo.gif` / `.mp4` |
| 5 | **Deployed web app (live URL)** | Streamlit Cloud — see below |
| 6 | GitHub repository | `README.md` + full code |
| 7 | Proposal + final report | `WiFiSense_Proposal.pdf`, `REPORT.md` |

---

## Tech stack

| Layer | Technology |
|-------|-----------|
| Machine learning | PyTorch (models), scikit-learn (metrics), NumPy |
| Model architecture | 1D-CNN and CNN-LSTM (bidirectional) |
| Data | UT-HAR WiFi CSI dataset (Intel 5300 NIC) |
| Web application | Streamlit (pure Python) |
| Visualization | Matplotlib |
| Hosting | Streamlit Community Cloud (free tier) |
| Version control / CI-CD | GitHub (Streamlit auto-redeploys on push) |

---

## Deployment steps

### Step 1 — Generate the app's sample data (run once, locally)

The full dataset is too large to host. This creates a small bundled sample set:

```bash
conda activate wifisense
cd ~/Desktop/Final_project_CV
python scripts/make_demo_samples.py
```

This creates `app_data/demo_samples.npz` (a few MB).

### Step 2 — Test the app locally

```bash
pip install streamlit
streamlit run app.py
```

Your browser opens at `http://localhost:8501`. Confirm you can pick samples and
see predictions. Press Ctrl+C to stop.

### Step 3 — Push everything to GitHub

```bash
cd ~/Desktop/Final_project_CV
git init
git add .
git commit -m "WiFiSense: fall detection with deployed Streamlit app"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/WiFiSense.git
git push -u origin main
```

**Important:** make sure these files are committed (they are NOT ignored):
- `outputs/cnnlstm.pt` and `outputs/cnn1d.pt` (model weights)
- `app_data/demo_samples.npz` (sample data)
- `app.py`, `requirements.txt`

Check with `git status` before pushing — if the `.pt` files show as ignored,
run `git add -f outputs/cnnlstm.pt outputs/cnn1d.pt`.

### Step 4 — Deploy to Streamlit Community Cloud

1. Go to **https://share.streamlit.io** and sign in with your GitHub account
2. Click **"New app"**
3. Select your repository, branch `main`, and main file `app.py`
4. Click **"Deploy"**
5. Wait 2-5 minutes while it installs dependencies and starts the app
6. You'll get a public URL like `https://your-app-name.streamlit.app`

### Step 5 — Verify and submit

- Open the public URL in an incognito window to confirm it works for anyone
- This URL is your deployment deliverable — submit it for grading

---

## Troubleshooting

**"Model weights not found"** — the `.pt` files weren't committed. Run
`git add -f outputs/cnnlstm.pt outputs/cnn1d.pt`, commit, and push.

**"Demo data not found"** — you skipped Step 1, or `app_data/demo_samples.npz`
wasn't committed. Generate it and `git add -f app_data/demo_samples.npz`.

**Deployment is slow / times out** — PyTorch is a large dependency. First deploy
can take 5-10 minutes. Streamlit Cloud installs the CPU version automatically
(no GPU on their free tier), which is what this app uses.

**App sleeps after inactivity** — the free tier sleeps apps after a period of no
use. It wakes automatically when someone visits (takes ~30 seconds). This is
normal and fine for grading.

---

## Local development

To run the full training pipeline (not needed for deployment, but for
reproducibility):

```bash
python main.py --all        # train both models, evaluate, build demo
python main.py --model cnnlstm
```
