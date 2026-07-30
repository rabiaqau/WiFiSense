# 📡 WiFiSense — Privacy-Preserving Fall Detection from WiFi Signals

> Detect when a person falls using **only ordinary WiFi signals** — no camera, no wearable device.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🎯 What it does

As a person moves through a room, their body disturbs the WiFi signals travelling through it — like ripples in a pond. A fall produces a sharp, distinctive disturbance. **WiFiSense** reads the fine-grained **Channel State Information (CSI)** from these signals and uses lightweight neural networks to detect falls in real time, then raises an alert.

The system never captures an image or video — it only sees a signal disturbance pattern. This makes it ideal for **privacy-sensitive environments** like bedrooms and bathrooms, where most falls happen and where cameras are unacceptable.

## ✨ Key features

- **Privacy by design** — sees signal patterns, never a face or body
- **No wearable required** — nothing to charge, wear, or remember
- **Works in the dark and through walls** — WiFi doesn't need light
- **Lightweight** — models under 400K parameters, run on a plain CPU
- **Two model architectures** compared: 1D-CNN and CNN-LSTM

## 📊 Results

Trained and evaluated on the public **UT-HAR** dataset (7 activities including *fall*), using 3-fold cross-validation with a held-out test set:

| Model | Parameters | Test Accuracy | Fall Recall | Fall Precision | Fall F1 |
|-------|-----------:|:-------------:|:-----------:|:--------------:|:-------:|
| **1D-CNN** | 189K | **94.4%** | **100%** | 87% | **93%** |
| **CNN-LSTM** | 389K | 91.0% | **100%** | 83% | 91% |

**Both models catch 100% of falls** (zero missed falls out of 45 test cases) — the critical metric for a safety system. The 1D-CNN achieves this with fewer parameters, showing that on a small dataset, a simpler architecture can generalize better than a more complex one.

![Results](outputs/results_cnnlstm.png)

## 🎬 Live demo

The model replays a real fall sample time-step by time-step, showing the CSI signal streaming in, a human figure animating from standing to falling, and the live prediction updating — flipping to a red **FALL DETECTED** when the fall signature arrives.

![Demo](outputs/fall_demo.gif)

## 🏗️ How it works

```
📡 WiFi CSI  →  🔍 CNN  →  🧵 LSTM  →  🎯 Classifier  →  🚨 Alert
  (250×90)      (patterns)  (memory)    (7 classes)      (if fall)
```

1. **Input** — CSI is a 250×90 matrix (250 time steps × 90 features from 30 subcarriers × 3 antennas)
2. **CNN** — convolutional layers spot local patterns in the signal
3. **LSTM** (main model) — reads the patterns over time to understand the sequence
4. **Classifier** — outputs one of 7 activities; if "fall" wins with high confidence, an alert fires

## 📁 Project structure

```
Final_project_CV/
├── main.py                 # end-to-end runner (train → evaluate → demo)
├── requirements.txt
├── data/                   # UT-HAR data
├── outputs/                # trained weights, figures, demo GIF
├── scripts/
│   └── download_data.py    # fetch dataset from Google Drive
├── src/
│   ├── config.py           # all settings
│   ├── data_loader.py      # load UT-HAR into train/val/test
│   ├── models.py           # CNN1D + CNN-LSTM
│   ├── train.py            # training with cross-validation
│   ├── evaluate.py         # metrics, confusion matrix
│   ├── demo.py             # animated demo generator
│   └── utils.py            # shared helpers
└── scratch/                # diagnostic scripts (not part of main pipeline)
```

## 🚀 Setup & run

```bash
# 1. Create environment (conda recommended)
conda create -n wifisense python=3.11 -y
conda activate wifisense

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the dataset
python scripts/download_data.py

# 4. Run everything: train both models, evaluate, build demo
python main.py --all
```

Or run individual pieces:

```bash
python main.py --model cnn1d     # train + evaluate the 1D-CNN
python main.py --model cnnlstm   # train + evaluate the CNN-LSTM
python main.py --demo            # build the animated demo
```

## 📦 Dataset

**UT-HAR** — CSI collected with an Intel 5300 NIC using the Linux 802.11n CSI Tool. 7 activity classes (lie down, fall, walk, run, sit down, stand up, empty), ~3,977 segmented samples of shape 1×250×90. Publicly available via the [SenseFi benchmark](https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark).

## 🔮 Future work

- **Cross-dataset generalization** — test on NTU-Fi HAR to measure how well the model transfers between environments
- **Architecture comparison** — benchmark 2D-CNN, CNN-GRU, and Vision Transformer variants
- **Edge deployment** — quantize the model to run on a Raspberry Pi or ESP32
- **Explainability** — visualize which subcarriers and time steps drive the fall decision

## 📚 References

1. Yang et al., "SenseFi: A Library and Benchmark on Deep-Learning-Empowered WiFi Human Sensing," *Patterns (Cell Press)*, 2023.
2. Yousefi et al., "A Survey on Behaviour Recognition Using WiFi Channel State Information," *IEEE Communications Magazine*, 2017. (UT-HAR dataset origin)
3. Halperin et al., "Tool Release: Gathering 802.11n Traces with Channel State Information," *ACM SIGCOMM CCR*, 2011.
4. Wakili et al., "Evaluating BiLSTM and CNN+GRU for HAR Using WiFi CSI," *arXiv:2506.11165*, 2025.

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
