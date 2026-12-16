# 🫀 ECG Analysis for Myocardial Infarction Detection using Deep Learning

<p align="center">
  <strong>ECG Analysis • 1D Temporal Modelling • Attention • Explainable AI • Medical Deep Learning</strong>
</p>

<p align="center">
  <strong>
    A patient-independent deep learning study that detects Myocardial Infarction from 12-lead ECG signals
    in PTB-XL, comparing 1D CNN, Multi-Scale Attention, DenseNet + SE and EfficientNet-B0 models, with Grad-CAM.
  </strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Dataset-PTB--XL%201.0.3-8B5CF6?style=for-the-badge" alt="PTB-XL">
  <img src="https://img.shields.io/badge/XAI-Grad--CAM-F59E0B?style=for-the-badge" alt="Explainable AI">
  <img src="https://img.shields.io/badge/Status-Research%20Prototype-22C55E?style=for-the-badge" alt="Status">
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#dataset">Dataset</a> •
  <a href="#results">Results</a> •
  <a href="#explainable-ai">XAI</a> •
  <a href="#installation">Installation</a> •
  <a href="#roadmap">Roadmap</a>
</p>

---

## Overview

Electrocardiography (ECG) is one of the most widely used non-invasive tools for evaluating cardiac activity. Automated interpretation remains challenging because clinically relevant patterns occur across different time scales and may be subtle.

This project performs **binary classification** of 10-second, 12-lead ECG recordings:

| Class | Description |
|---|---|
| 🫀 **Myocardial Infarction (MI)** | Records with at least one SCP code in the MI diagnostic class |
| ❤️ **Normal / Other** | All remaining records, including other cardiac abnormalities |

Four models are trained and compared on the same patient-independent split.

> **Important:** This is an academic research prototype and is **not a clinically validated diagnostic system**. Predictions must not be used for diagnosis or treatment decisions.

---

## Key Features

### Raw Signal Modelling
The 1D models learn directly from voltage time series rather than pictures of ECGs.

### Multi-Scale Attention
Features from three convolutional depths (32, 64 and 128 channels) are pooled, then weighted by a learned softmax attention over the three scales.

### DenseNet with Squeeze-and-Excitation
Dense connections reuse earlier features, and an SE block re-weights feature channels (440,193 trainable parameters).

### Explainable AI with Grad-CAM
A 1D Grad-CAM highlights the time segments that contribute to the MI score.

### Imbalanced Data Handling
Inverse-frequency class weights in Cross-Entropy loss (Non-MI: 0.6679, MI: 1.9888).

### Comprehensive Evaluation
AUROC, AUPRC, accuracy, precision, sensitivity, specificity, F1, confusion matrices, and ROC / PR curves.

---

## Architecture

```text
                      PTB-XL 12-lead ECG (100 Hz, 10 s)
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼                                       ▼
        Band-pass 0.5–40 Hz                      Per-lead z-score
        Per-lead z-score                         STFT spectrograms
        800-sample crop                          3 × 224 × 224
                 │                                       │
     ┌───────────┼─────────────┐                         ▼
     ▼           ▼             ▼                  EfficientNet-B0
 Baseline    Multi-Scale    DenseNet                (ImageNet
  1D CNN      Attention       + SE                  pretrained)
     │           │             │                         │
     └───────────┴─────────────┴────────────┬────────────┘
                                            ▼
                               MI  vs  Normal / Other
```

---

## Methodology

### 1. Signal Preprocessing (1D models)

```text
WFDB record (12 × 1000)
      ↓
NaN handling
      ↓
3rd-order Butterworth band-pass (0.5–40 Hz)
      ↓
Per-lead z-score normalization
      ↓
Crop to 800 samples (random in training, centre in validation/test)
      ↓
Model input [Batch, 12, 800]
```

Training augmentation: random crop, lead-wise amplitude scaling (0.85–1.15), Gaussian noise (p = 0.5) and lead dropout (p = 0.2).

### 2. Spectrogram Preprocessing (EfficientNet-B0)

The full 1000-sample signal is z-scored per lead and converted with an STFT (`n_fft=64`, `hop_length=8`). Leads are stacked in groups of four to form three channels, resized to 224 × 224 and ImageNet-normalized. Training uses amplitude scaling, noise, and time/frequency masking. No band-pass filter is applied in this branch.

### 3. Models

| Model | Summary |
|---|---|
| **1D Baseline CNN** | Three Conv1d blocks (32 → 64 → 128) and a fully connected head |
| **1D Multi-Scale Attention** | Three scales fused through learned attention weights |
| **1D DenseNet + SE** | Three dense blocks (4 layers each, growth rate 32) with channel attention |
| **2D EfficientNet-B0** | Head warm-up, then fine-tuning of `features[4:]` |

---

## Loss Function

```text
L = - Σ wᵧ log(pᵧ)
```

where `wᵧ` is the inverse-frequency weight of the true class and `pᵧ` its predicted probability.

| Model | Optimizer | Schedule | Epochs |
|---|---|---|---|
| Baseline CNN | Adam, lr 1e-3 | None | 50 |
| Multi-Scale Attention | Adam, lr 1e-3 | ReduceLROnPlateau | 50 |
| DenseNet + SE | AdamW, lr 1e-3 | ReduceLROnPlateau | 50 |
| EfficientNet-B0 | AdamW, differential lr | ReduceLROnPlateau, early stopping | 3 + up to 12 |

The checkpoint with the lowest validation loss is kept for each model.

---

## Dataset

**[PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)** from PhysioNet, using the 100 Hz records.

| Split | PTB-XL folds | Records | MI records |
|---|---|---:|---:|
| Train | 1–8 | 17,418 | 4,379 |
| Validation | 9 | 2,183 | 540 |
| Test | 10 | 2,198 | 550 |

The official stratified folds keep patients separate. The notebook verifies **zero patient overlap** across all three splits.

---

## Explainable AI

### Grad-CAM

```text
ECG Signal → Prediction → MI score gradients → Activation weighting → 1D heatmap → Overlay on Lead II
```

The notebook applies it to the DenseNet + SE model, plotting the waveform with shaded relevance and a separate importance curve.

**Visual correspondence alone does not establish clinical validity.** Grad-CAM is used here for interpretation and debugging.

---

## Results

Test set (fold 10). Each decision threshold was tuned on validation fold 9 to maximize F1.

| Model | Threshold | AUROC | AUPRC | Accuracy | Precision | Sensitivity | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1D Baseline CNN | 0.641 | 0.9277 | 0.8240 | **0.8717** | 0.7359 | **0.7600** | 0.9090 | **0.7478** |
| 1D Multi-Scale Attention | 0.688 | 0.9263 | **0.8300** | 0.8699 | 0.7357 | 0.7491 | 0.9102 | 0.7423 |
| 1D DenseNet + SE | 0.751 | **0.9279** | 0.8228 | 0.8676 | **0.7524** | 0.7018 | **0.9229** | 0.7262 |
| 2D EfficientNet-B0 (STFT) | 0.514 | 0.8371 | 0.6453 | 0.7721 | 0.5329 | 0.7218 | 0.7888 | 0.6131 |

### Key Observations

- The three 1D models perform very similarly. The attention and DenseNet variants show no clear gain over the baseline.
- The 1D models clearly outperform the spectrogram model in this setup. The two branches also differ in preprocessing and training, so this is not a pure 1D vs 2D comparison.
- At the default threshold, the baseline and MSA models reach higher MI sensitivity (0.84 and 0.86) with lower precision (0.68 and 0.65).

---

## Limitations

1. **Single dataset:** no external validation across hospitals, devices or populations.
2. **Single run:** no repeated seeds or confidence intervals, so small differences between models may be noise.
3. **Missed cases:** at the tuned thresholds, about 24–30% of MI records are missed.
4. **Broad negative class:** "Normal / Other" includes many non-MI abnormalities.
5. **Labels:** any MI code counts as positive, regardless of its annotated likelihood.
6. **No clinical validation:** no prospective study or comparison with clinicians.

---

## Project Structure

```text
myocardial-infarction-detection/
│
├── myocardial_infarction_PTB_XL.ipynb
└── README.md
```

Checkpoints are saved to Google Drive under `PTB_XL_Project/`.

---

## Installation

### Prerequisites
- Google Colab with a GPU runtime (recommended)
- Google Drive with space for the PTB-XL ZIP (about 1.7 GB)

### Local Dependencies

```bash
pip install wfdb numpy pandas scipy torch torchvision scikit-learn matplotlib seaborn
```

Running locally also requires replacing the Google Drive mount and `/content/...` paths.

---

## Usage

1. Open `myocardial_infarction_PTB_XL.ipynb` in Google Colab.
2. Select a GPU runtime.
3. Run the cells from top to bottom. The dataset is downloaded to Drive on the first run.

```text
Download PTB-XL → Patient split → MI labels → Datasets → Train → Evaluate → Grad-CAM → Compare
```

---

## Hardware

| Component | Recommendation |
|---|---|
| Runtime | Google Colab |
| GPU | CUDA-compatible |
| RAM | 8 GB+ |
| Storage | About 5 GB free |

---

## Roadmap

### Phase 1 — Model Comparison ✅
- [x] Patient-independent split
- [x] 1D signal pipeline
- [x] Baseline CNN, Multi-Scale Attention and DenseNet + SE
- [x] EfficientNet-B0 on spectrograms
- [x] Validation-tuned thresholds
- [x] Grad-CAM

### Phase 2 — CardioFusion-XAI 🚧

```text
   ECG Image / Spectrogram        Raw ECG Signal
             │                          │
        2D Encoder              1D Temporal Encoder
             └────────────┬─────────────┘
              Lead-Aware Cross Attention
                          ▼
                    Gated Fusion → Classifier → XAI
```

---

## Full-Stack Deployment (Proposed)

| Layer | Technology |
|---|---|
| Frontend | React, Tailwind CSS, Chart.js |
| Backend | FastAPI, PyTorch |
| Infrastructure | PostgreSQL / MongoDB, Docker |

---

## Future Research Directions

- External dataset validation
- Ablation studies and multiple random seeds
- Calibration and uncertainty estimation
- Transformer and self-supervised ECG models
- Clinical expert evaluation of Grad-CAM outputs

---

## Technology Stack

| Category | Technology |
|---|---|
| Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Signal Processing | WFDB, SciPy |
| Data | NumPy, Pandas |
| Evaluation | Scikit-learn |
| Visualization | Matplotlib, Seaborn |

---

## Academic Context

This project is being developed as part of an **MCA research/capstone initiative at Cotton University**.

---

## Medical Disclaimer

This project is intended **strictly for educational and research purposes**. It has not been approved or clinically validated. If you have symptoms of a cardiac emergency, seek immediate medical attention.

---

## Contributing

```bash
git checkout -b feature/your-feature
git commit -m "Add: your feature"
git push origin feature/your-feature
# then open a Pull Request
```

---

## License

For academic and research use. Add a license file before public distribution, and cite PTB-XL and PhysioNet as their terms require.

---

## Author

<p align="center">
<strong>Dimpal Baishya</strong>
<br>
AI Developer • Full-Stack Software Engineer • MCA Student
<br><br>
<a href="https://github.com/CornHaki"><img src="https://img.shields.io/badge/GitHub-CornHaki-181717?style=for-the-badge&logo=github&logoColor=white"></a>
<a href="https://linkedin.com/in/dimpalbaishya"><img src="https://img.shields.io/badge/LinkedIn-Dimpal%20Baishya-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white"></a>
</p>

---

<p align="center">
  <strong>ECG Analysis • Deep Learning • Explainable AI</strong>
  <br>
  <sub>Built for research, experimentation, and responsible medical AI development.</sub>
</p>
