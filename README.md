# 🫀 ECG Analysis for Myocardial Infarction Detection using Deep Learning

<p align="center">
  <strong>
    ECG Analysis • Multi-Scale Attention • Explainable AI • Medical Deep Learning
  </strong>
</p>

<p align="center">
  <strong>
    An explainable deep learning framework for classifying cardiac conditions
    from ECG images using EfficientNet-B0, Multi-Scale Attention, and Grad-CAM.
  </strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Computer%20Vision-Deep%20Learning-8B5CF6?style=for-the-badge" alt="Computer Vision">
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

Electrocardiography (ECG) is one of the most widely used non-invasive tools for evaluating cardiac activity. However, automated interpretation of ECG recordings remains challenging because clinically relevant patterns can occur across different spatial scales and may be subtle or difficult to distinguish visually.

This project explores a **computer vision-based deep learning approach** for classifying ECG images into four cardiac-condition categories:

| Class | Description |
|---|---|
| 🫀 **Myocardial Infarction (MI)** | ECG patterns associated with acute myocardial infarction |
| ⚡ **Abnormal Heartbeat** | ECGs exhibiting abnormal cardiac rhythm patterns |
| 🩺 **History of MI** | ECGs associated with previous myocardial infarction |
| ❤️ **Normal** | ECGs without the target abnormalities |

The proposed model combines an **EfficientNet-B0 backbone** with a custom **Multi-Scale Attention (MSA)** mechanism to capture ECG morphology at multiple levels of abstraction.

To improve interpretability, the system integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)**, enabling visualization of image regions that contribute most strongly to a prediction.

> **Important:** This repository represents an academic/research prototype and is **not a clinically validated diagnostic system**. Model predictions should not be used for medical diagnosis or treatment decisions.

---

## Key Features

### Multi-Scale Attention

The model extends EfficientNet-B0 by extracting feature representations from multiple intermediate stages of the backbone.

Features from **Blocks 3, 4, and 6** are combined to provide complementary representations of ECG morphology.

This allows the network to learn:

- Fine-grained waveform structures
- QRS complex characteristics
- ST-segment morphology
- Broader lead-level spatial patterns
- Global ECG layout information

---

### Explainable AI with Grad-CAM

Deep learning models can achieve strong classification performance while remaining difficult to interpret.

This project integrates **Grad-CAM** to visualize the spatial regions that influence the model's prediction.

The resulting heatmaps can be used to investigate whether the model focuses on:

- ECG waveform regions
- QRS complexes
- ST segments
- T-wave regions
- Lead-specific areas

rather than irrelevant image artifacts such as:

- Grid lines
- Borders
- Printed headers
- Background regions

This provides an additional layer of model inspection beyond conventional classification metrics.

---

### Imbalanced Dataset Handling

Medical datasets often contain unequal numbers of samples across diagnostic categories.

To reduce the effect of class imbalance, the training pipeline uses **inverse-frequency class weighting** within the Cross-Entropy loss function.

Conceptually:

```text
Class Weight ∝ 1 / Class Frequency
```

This increases the penalty associated with misclassifying underrepresented classes.

---

### Comprehensive Evaluation

The evaluation pipeline tracks multiple classification metrics rather than relying solely on accuracy.

Current evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Grad-CAM visualizations

---

## Architecture

The current system follows the pipeline:

```text
                  ECG Image
                      │
                      ▼
          ┌─────────────────────┐
          │ Image Preprocessing │
          │  Resize → Tensor    │
          │  ImageNet Normalize │
          └──────────┬──────────┘
                     │
                     ▼
          ┌─────────────────────┐
          │   EfficientNet-B0   │
          │      Backbone       │
          └──────────┬──────────┘
                     │
          ┌──────────┼──────────┐
          │          │          │
          ▼          ▼          ▼
       Block 3    Block 4    Block 6
          │          │          │
          └──────────┼──────────┘
                     │
                     ▼
          ┌─────────────────────┐
          │ Multi-Scale Feature │
          │       Fusion        │
          └──────────┬──────────┘
                     │
                     ▼
          ┌─────────────────────┐
          │  Attention Module   │
          │ Dynamic Scale       │
          │ Weighting            │
          └──────────┬──────────┘
                     │
                     ▼
          ┌─────────────────────┐
          │ Classification Head │
          └──────────┬──────────┘
                     │
                     ▼
          ┌─────────────────────┐
          │     4 Classes       │
          ├─────────────────────┤
          │ Myocardial Infarct. │
          │ Abnormal Heartbeat  │
          │ History of MI       │
          │ Normal              │
          └─────────────────────┘
```

---

## Methodology

### 1. Image Preprocessing

Input ECG images are transformed into a format suitable for the convolutional neural network.

#### Preprocessing Pipeline

```text
Raw ECG Image
      ↓
Resize to 224 × 224
      ↓
Convert to RGB
      ↓
Convert to Tensor
      ↓
ImageNet Normalization
      ↓
Model Input
```

The final input tensor has the shape:

```text
[Batch Size, 3, 224, 224]
```

where:

- `3` represents RGB channels
- `224 × 224` represents the spatial resolution

---

### 2. EfficientNet-B0 Backbone

The primary feature extractor is **EfficientNet-B0**.

EfficientNet provides a strong balance between:

- Accuracy
- Computational efficiency
- Parameter count
- Feature extraction capability

The backbone uses **Mobile Inverted Bottleneck Convolution (MBConv)** blocks to progressively transform the input image into increasingly abstract representations.

Early layers learn lower-level visual structures, while deeper layers capture more semantic patterns.

---

### 3. Multi-Scale Feature Extraction

Instead of relying only on the final feature representation, the proposed architecture extracts intermediate feature maps from selected EfficientNet stages.

The current implementation uses:

```text
Block 3
Block 4
Block 6
```

These representations provide different levels of spatial and semantic information.

#### Feature Hierarchy

```text
Early Features
    │
    ├── Fine waveform edges
    ├── Local morphology
    │
    ▼
Intermediate Features
    │
    ├── QRS structures
    ├── ST/T-wave patterns
    │
    ▼
Deep Features
    │
    ├── Global ECG structure
    └── High-level semantic representation
```

---

## Multi-Scale Attention

The extracted feature representations are fused and passed through a lightweight attention mechanism.

The attention module learns which feature scale is most informative for a particular ECG image.

Conceptually:

```text
Feature Scale 1 ──┐
                  │
Feature Scale 2 ──┼──► Feature Fusion ──► Attention
                  │                              │
Feature Scale 3 ──┘                              ▼
                                         Weighted Representation
                                                  │
                                                  ▼
                                         Classification Head
```

The objective is to allow the network to dynamically emphasize the feature representation most useful for the current input rather than treating all scales equally.

---

## Loss Function

To address class imbalance, the model uses weighted Cross-Entropy Loss.

The general formulation is:

```text
L = - Σ wᵧ log(pᵧ)
```

where:

- `L` = classification loss
- `wᵧ` = weight assigned to the target class
- `pᵧ` = predicted probability of the target class

Class weights are derived using inverse class frequency.

---

## Dataset

The model is designed to classify ECG images into four cardiac-condition categories:

| Class | Description |
|---|---|
| **Myocardial Infarction (MI)** | ECGs associated with myocardial infarction |
| **Abnormal Heartbeat** | ECGs exhibiting abnormal cardiac rhythm patterns |
| **History of MI** | ECGs associated with previous myocardial infarction |
| **Normal** | ECGs without the target abnormalities |

### Dataset Organization

A typical directory structure is:

```text
dataset/
├── train/
│   ├── MI/
│   ├── Abnormal_Heartbeat/
│   ├── History_of_MI/
│   └── Normal/
│
├── validation/
│   ├── MI/
│   ├── Abnormal_Heartbeat/
│   ├── History_of_MI/
│   └── Normal/
│
└── test/
    ├── MI/
    ├── Abnormal_Heartbeat/
    ├── History_of_MI/
    └── Normal/
```

> **Note:** Dataset source, patient count, class distribution, and exact train/validation/test split should be documented here based on the actual dataset used in the experiments.

### Data Preprocessing

ECG images are:

1. Resized to `224 × 224`
2. Converted to RGB
3. Converted into PyTorch tensors
4. Normalized using ImageNet normalization parameters

### Class Imbalance

The training process incorporates inverse-frequency class weighting to reduce the influence of class imbalance.

This is particularly important when some diagnostic categories contain significantly fewer training samples than others.

---

## Explainable AI

### Grad-CAM

**Gradient-weighted Class Activation Mapping (Grad-CAM)** is used to generate visual explanations for model predictions.

The technique uses gradients flowing into a target convolutional layer to determine which spatial regions contributed most strongly to the predicted class.

### Grad-CAM Workflow

```text
ECG Image
    │
    ▼
Model Prediction
    │
    ▼
Target Class
    │
    ▼
Gradient Computation
    │
    ▼
Activation Weighting
    │
    ▼
Grad-CAM Heatmap
    │
    ▼
Overlay on Original ECG
```

The heatmap provides a visual representation of the model's activation for the selected prediction.

### Interpretation

For an MI prediction, the model may place greater activation around regions containing clinically meaningful waveform morphology such as:

- ST-segment changes
- QRS complexes
- T-wave morphology
- Lead-specific waveform regions

However, **visual correspondence alone does not establish clinical validity**. Grad-CAM is used here primarily as a model interpretability and debugging mechanism.

---

## Results

The current evaluation split produced the following results:

| Metric | Result |
|---|---:|
| **Test Accuracy** | **100.00%** |
| **Macro Precision** | **1.00** |
| **Macro Recall** | **1.00** |
| **Macro F1-Score** | **1.00** |
| **False Positives** | **0** |
| **False Negatives** | **0** |

### Confusion Matrix

The current test evaluation produced a confusion matrix with no observed misclassifications.

```text
                         Predicted
                 MI   AB   HMI  Normal
              ┌────────────────────────
Actual   MI   │ ✓    0     0      0
         AB   │ 0    ✓     0      0
         HMI  │ 0    0     ✓      0
       Normal │ 0    0     0      ✓
              └────────────────────────
```

> **Research Note:** A perfect score on a single-source dataset should not be interpreted as evidence of clinical-level generalization. Such performance can result from dataset characteristics, limited sample diversity, preprocessing artifacts, or patient-level leakage.

---

## Limitations

The current implementation has several important limitations.

### 1. Patient-Level Leakage Risk

If multiple ECG images from the same patient appear across training and evaluation partitions, the model may indirectly encounter patient-specific characteristics during training.

This can artificially inflate evaluation performance.

### 2. Single-Source Dataset

The current evaluation does not establish robustness across different hospitals, devices, acquisition protocols, or patient populations.

### 3. ECG Image Representation

The model currently operates on **2D ECG images** rather than directly processing the original time-series voltage measurements.

This can result in loss of information present in the original signal.

### 4. Clinical Validation

The model has not undergone prospective clinical validation, regulatory evaluation, or comparison against clinical experts.

Therefore, it should be considered a **research prototype rather than a diagnostic device**.

---

## Project Structure

A recommended project structure is:

```text
myocardial-infarction-detection/
│
├── data/
│   ├── train/
│   ├── validation/
│   └── test/
│
├── models/
│   └── best_model.pth
│
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── gradcam.py
│   └── utils.py
│
├── notebooks/
│   └── experimentation.ipynb
│
├── results/
│   ├── confusion_matrix.png
│   ├── classification_report.txt
│   └── gradcam/
│
├── sample_ecg.jpg
├── requirements.txt
├── README.md
└── LICENSE
```

> The exact structure may differ depending on the current repository implementation.

---

## Installation

### Prerequisites

Make sure the following are installed:

- Python 3.8+
- pip
- Git
- PyTorch 2.0+
- CUDA-capable GPU *(recommended but optional)*

---

### 1. Clone the Repository

```bash
git clone https://github.com/CornHaki/myocardial-infarction-detection.git
cd myocardial-infarction-detection
```

---

### 2. Create a Virtual Environment

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

#### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

---

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

If you need a CUDA-enabled PyTorch installation, install the appropriate PyTorch build for your CUDA version.

---

## Usage

### Model Evaluation

Place the trained model weights inside the `models/` directory.

Example:

```text
models/
└── best_model.pth
```

Then run:

```bash
python evaluate.py --image_path ./sample_ecg.jpg
```

The evaluation pipeline can generate:

- Predicted class
- Prediction confidence
- Classification metrics
- Confusion matrix
- Grad-CAM visualization

---

## Training

A typical training workflow is:

```bash
python train.py
```

The training pipeline consists of:

```text
Dataset
   ↓
Data Loading
   ↓
Image Preprocessing
   ↓
Class Weight Calculation
   ↓
EfficientNet-B0
   ↓
Multi-Scale Feature Extraction
   ↓
Attention Fusion
   ↓
Classification
   ↓
Weighted Cross-Entropy
   ↓
Backpropagation
   ↓
Model Checkpoint
```

---

## Hardware

The project can run on CPU for experimentation, but GPU acceleration is strongly recommended for training.

### Recommended Environment

| Component | Recommendation |
|---|---|
| CPU | Modern multi-core processor |
| RAM | 8 GB+ |
| GPU | NVIDIA CUDA-compatible GPU |
| VRAM | 4 GB+ recommended |
| Storage | SSD recommended |
| OS | Windows / Linux / macOS |

---

## Roadmap

The long-term goal is to evolve this image-based research prototype into a **multimodal ECG analysis platform**.

### Phase 1 — 2D ECG Vision Model ✅

- [x] ECG image preprocessing
- [x] EfficientNet-B0 backbone
- [x] Multi-scale feature extraction
- [x] Attention-based feature fusion
- [x] Class-weighted loss
- [x] Four-class classification
- [x] Model evaluation
- [x] Grad-CAM integration

---

### Phase 2 — CardioFusion-XAI 🚧

The next generation of the architecture will combine ECG images with raw ECG signals.

#### Proposed Architecture

```text
                 ECG Input
                    │
          ┌─────────┴─────────┐
          │                   │
          ▼                   ▼
     ECG Image            Raw ECG Signal
          │                   │
          ▼                   ▼
  EfficientNet          1D Temporal Encoder
          │                   │
          └─────────┬─────────┘
                    ▼
          Lead-Aware Cross
          Attention Fusion
                    │
                    ▼
              Gated Fusion
                    │
                    ▼
           Classification Head
                    │
                    ▼
              Final Prediction
                    │
                    ▼
                 XAI Layer
```

### Planned Components

- PTB-XL ECG dataset
- WFDB signal processing
- 1D temporal encoder
- Multi-lead ECG representation
- Lead-aware attention
- Cross-modal feature fusion
- Gated multimodal learning
- Improved XAI

---

## Full-Stack Deployment

The final system is intended to evolve into an interactive web platform.

### Proposed Technology Stack

#### Frontend

```text
React
Tailwind CSS
Framer Motion
Chart.js
```

#### Backend

```text
Python
FastAPI
PyTorch
```

#### Data / Infrastructure

```text
PostgreSQL / MongoDB
Docker
Cloud GPU Infrastructure
```

### Proposed Application Flow

```text
              User
                │
                ▼
        React Web Dashboard
                │
                ▼
          FastAPI Backend
                │
        ┌───────┴───────┐
        ▼               ▼
    ECG Image       Raw ECG Signal
        │               │
        └───────┬───────┘
                ▼
        CardioFusion-XAI
                │
        ┌───────┴────────┐
        ▼                ▼
   Prediction        Explanation
        │                │
        └───────┬────────┘
                ▼
          Dashboard
```

---

## Future Research Directions

Potential future improvements include:

- Patient-independent train/test splitting
- External dataset validation
- Cross-dataset evaluation
- Multi-lead signal modeling
- Data augmentation
- Calibration and uncertainty estimation
- Robustness testing
- Ablation studies
- Attention visualization
- SHAP-based analysis
- Model comparison against CNN and Transformer architectures
- Vision Transformer experimentation
- Self-supervised ECG representation learning
- Federated learning for privacy-preserving training
- Clinical expert evaluation

---

## Recommended Evaluation Strategy

For stronger research validity, future experiments should evaluate the model using:

### Patient-Level Split

```text
Patient A ───────► Train
Patient B ───────► Train
Patient C ───────► Validation
Patient D ───────► Test
```

rather than allowing ECGs from the same patient to appear across multiple partitions.

### External Validation

```text
Dataset A
    ↓
Training
    ↓
Dataset B
    ↓
External Validation
```

### Ablation Studies

Compare:

```text
EfficientNet-B0
      vs
EfficientNet-B0 + Multi-Scale Fusion
      vs
EfficientNet-B0 + MSA
      vs
Full Proposed Model
```

This helps determine whether the proposed components genuinely contribute to performance.

---

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Backbone | EfficientNet-B0 |
| Computer Vision | Torchvision / PIL |
| Explainability | Grad-CAM |
| Data Processing | NumPy / Pandas |
| Evaluation | Scikit-learn |
| Visualization | Matplotlib |
| Future API | FastAPI |
| Future Frontend | React + Tailwind CSS |
| Future Signal Processing | WFDB |
| Deployment | Docker |

---

## Research Concepts

This project brings together several important areas of modern AI research:

- Deep Learning
- Computer Vision
- Medical AI
- ECG Signal Analysis
- Transfer Learning
- Efficient CNN Architectures
- Attention Mechanisms
- Multi-Scale Feature Learning
- Explainable AI
- Model Interpretability
- Imbalanced Classification
- Multimodal Learning

---

## Academic Context

This project is being developed as part of an **MCA research/capstone initiative at Cotton University**.

The primary research objective is to investigate whether combining:

> **Multi-scale visual feature extraction + attention mechanisms + explainable AI**

can improve the robustness and interpretability of automated ECG image classification.

The planned multimodal extension further investigates whether combining **ECG images and raw physiological signals** can provide richer representations than either modality alone.

---

## Medical Disclaimer

This project is intended **strictly for educational and research purposes**.

It has not been approved, certified, or clinically validated for diagnosis, screening, treatment, or medical decision-making.

Predictions generated by this system should **not** be used as a substitute for evaluation by a qualified healthcare professional.

If you are experiencing symptoms that could indicate a cardiac emergency, seek immediate medical attention.

---

## Contributing

Contributions, research ideas, experiments, and technical improvements are welcome.

### Contribution Workflow

```bash
# Fork the repository

# Create a feature branch
git checkout -b feature/your-feature

# Make your changes

# Commit
git commit -m "Add: your feature"

# Push
git push origin feature/your-feature

# Open a Pull Request
```

When contributing, please consider:

- Keeping experiments reproducible
- Documenting architectural changes
- Including evaluation results
- Avoiding patient-identifiable data
- Clearly separating experimental results from validated findings

---

## License

This project is intended for academic and research use.

Add the appropriate license file to the repository before distributing the project publicly.

For example:

```text
MIT License
```

or another license appropriate for the dataset, source code, and research objectives.

---

## Author

<p align="center">

<strong>Dimpal Baishya</strong>

<br>

AI Developer • Full-Stack Software Engineer • MCA Student

<br><br>

<a href="https://github.com/CornHaki">
  <img src="https://img.shields.io/badge/GitHub-CornHaki-181717?style=for-the-badge&logo=github&logoColor=white">
</a>

<a href="https://linkedin.com/in/dimpalbaishya">
  <img src="https://img.shields.io/badge/LinkedIn-Dimpal%20Baishya-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white">
</a>

</p>

---

## Acknowledgements

This project builds upon research and open-source work in:

- Efficient convolutional neural networks
- ECG classification
- Explainable artificial intelligence
- Grad-CAM
- Medical image analysis
- PyTorch deep learning

Appropriate citations should be added for the datasets, pretrained architectures, and external research implementations used by the project.

---

<p align="center">
  <strong>ECG Analysis • Deep Learning • Explainable AI</strong>
  <br>
  <sub>Built for research, experimentation, and responsible medical AI development.</sub>
</p>
