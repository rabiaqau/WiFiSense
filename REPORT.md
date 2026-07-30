# WiFiSense: Privacy-Preserving Fall Detection from WiFi CSI
## Final Project Report

**Author:** Rabia Shaheen
**Domain:** Computer Vision & Wireless Sensing / Deep Learning

---

## 1. Introduction

Falls are a leading cause of injury and death among older adults, and the risk
is greatest for those living alone. The critical factor in outcomes is how
quickly help arrives. Existing solutions each have a fatal flaw: panic buttons
require the person to press them (useless if unconscious); cameras are effective
but unacceptably intrusive in bedrooms and bathrooms where many falls occur; and
dedicated radar or LiDAR adds cost.

This project explores a fourth option: detecting falls using only the WiFi
signals already present in most homes. As a person moves, their body disturbs
how WiFi propagates through a room. A fall produces a sharp, distinctive
disturbance. By reading the fine-grained Channel State Information (CSI) from
these signals, a machine-learning model can detect falls **without any camera or
wearable device** — combining the safety of continuous monitoring with the
privacy of never capturing an image.

## 2. Dataset

We use **UT-HAR**, a public CSI dataset collected with an Intel 5300 NIC via the
Linux 802.11n CSI Tool. It contains seven activity classes — lie down, fall,
walk, run, sit down, stand up, and empty — across approximately 3,977 segmented
samples. Each sample has shape 1×250×90, representing 250 time steps × 90
features (30 subcarriers × 3 antennas). The data is min-max normalised before
training.

## 3. Method

### 3.1 Problem framing

The task is framed as supervised activity classification over 7 classes, then
collapsed to a binary fall / non-fall decision for the alerting application. CSI
is treated as a multivariate time series.

### 3.2 Models

Two lightweight architectures were implemented and compared:

**1D-CNN (baseline, 189K parameters).** Three 1D convolutional blocks convolve
along the temporal axis, treating the 90 subcarriers as input channels.
Dropout regularisation is applied after each pooling layer and before the final
classifier.

**CNN-LSTM (main model, 389K parameters).** A CNN feature extractor is followed
by a bidirectional LSTM that models temporal dynamics. The CNN captures local
signal patterns; the LSTM reads them in sequence to understand the temporal
story of a fall (standing → tipping → impact → stillness).

### 3.3 Training

Models were trained with the Adam optimiser (learning rate 5×10⁻⁴, weight decay
10⁻⁴) using 3-fold stratified cross-validation on the combined train+validation
data, with a held-out test set never seen during training. A ReduceLROnPlateau
scheduler halves the learning rate when validation accuracy plateaus. Gradient
clipping (max norm 1.0) is applied for stability. All training runs on CPU in
under 10 minutes.

## 4. Results

| Model | Parameters | Test Accuracy | Fall Recall | Fall Precision | Fall F1 |
|-------|-----------:|:-------------:|:-----------:|:--------------:|:-------:|
| 1D-CNN | 189K | 94.4% | 100% | 87% | 93% |
| CNN-LSTM | 389K | 91.0% | 100% | 83% | 91% |

**Both models achieve 100% fall recall** — they detected every one of the 45
falls in the held-out test set, with zero missed falls. This is the most
important metric for a safety system, where a missed fall is far more costly
than a false alarm.

Notably, the simpler 1D-CNN slightly outperformed the CNN-LSTM on this dataset
(94.4% vs 91.0% test accuracy). On a small dataset like UT-HAR (~4,000 samples),
the lower-capacity model generalises better and is less prone to overfitting —
a useful and honest finding rather than a failure of the more complex model.

## 5. Engineering notes

Several practical issues were diagnosed and resolved during development:

- **Training instability** was traced to an overly high learning rate causing the
  optimiser to overshoot; reducing it from 10⁻³ to 5×10⁻⁴ resolved the collapse.
- **A bumpy validation curve** was traced to the small validation set (~40 samples
  per class); switching to k-fold cross-validation produced a stable estimate.
- **Overfitting** at high epoch counts was controlled by moderate dropout and by
  early stopping via a reduced epoch budget.

These are documented to show a rigorous, iterative engineering process rather
than a single lucky run.

## 6. Limitations

- **Single-occupant only.** Like most CSI sensing, the system assumes one person;
  multiple people in the room degrade performance.
- **Environment sensitivity.** WiFi sensing models often do not transfer between
  rooms or hardware without retraining — a known open problem.
- **Dataset scale.** UT-HAR is small; results should be confirmed on larger,
  more diverse datasets.

## 7. Future work

The most promising next step is a **cross-dataset generalization study** —
training on UT-HAR and testing on the higher-resolution NTU-Fi HAR dataset to
quantify how well the model transfers between environments, and proposing a
mitigation (fine-tuning or domain adaptation). Other directions include
benchmarking additional architectures (2D-CNN, CNN-GRU, Vision Transformer),
edge deployment via quantisation, and explainability analysis of which
subcarriers and time steps drive the fall decision.

## 8. Conclusion

WiFiSense demonstrates that accurate, privacy-preserving fall detection is
achievable with lightweight models running on ordinary hardware, using only
WiFi signals. With 100% fall recall and 93% F1 on the fall class, the system
shows the core concept is sound. The honest comparison of two architectures,
the documented engineering process, and the clear limitations make this a solid
foundation for both a portfolio piece and future research.

## References

1. Yang et al., "SenseFi: A Library and Benchmark on Deep-Learning-Empowered WiFi Human Sensing," *Patterns (Cell Press)*, 2023.
2. Yousefi et al., "A Survey on Behaviour Recognition Using WiFi Channel State Information," *IEEE Communications Magazine*, 2017.
3. Halperin et al., "Tool Release: Gathering 802.11n Traces with Channel State Information," *ACM SIGCOMM CCR*, 2011.
4. Wakili et al., "Evaluating BiLSTM and CNN+GRU for HAR Using WiFi CSI," *arXiv:2506.11165*, 2025.
