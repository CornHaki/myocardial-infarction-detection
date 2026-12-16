# Myocardial Infarction Detection from 12-Lead ECG (PTB-XL)

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/PhysioNet-PTB--XL%201.0.3-005A9C)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

A comparative deep learning study for binary myocardial infarction (MI) classification on the [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) dataset. Three 1D networks operating on raw waveforms are compared with a 2D EfficientNet-B0 operating on STFT spectrograms, with 1D Grad-CAM for temporal interpretability.

> [!WARNING]
> This is an academic research prototype. It is not clinically validated and must not be used for diagnosis, screening, treatment, or any medical decision.

## Contents

- [Results](#results)
- [Quick start](#quick-start)
- [Dataset](#dataset)
- [Method](#method)
- [Explainability](#explainability)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Citation](#citation)

## Results

Held-out test set (PTB-XL fold 10, 2,198 records, 550 MI). Decision thresholds were selected on the validation set (fold 9) by maximizing F1.

| Model | Threshold | AUROC | AUPRC | Accuracy | Precision | Sensitivity | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1D Baseline CNN | 0.641 | 0.9277 | 0.8240 | **0.8717** | 0.7359 | **0.7600** | 0.9090 | **0.7478** |
| 1D Multi-Scale Attention | 0.688 | 0.9263 | **0.8300** | 0.8699 | 0.7357 | 0.7491 | 0.9102 | 0.7423 |
| 1D DenseNet + SE | 0.751 | **0.9279** | 0.8228 | 0.8676 | **0.7524** | 0.7018 | **0.9229** | 0.7262 |
| 2D EfficientNet-B0 (STFT) | 0.514 | 0.8371 | 0.6453 | 0.7721 | 0.5329 | 0.7218 | 0.7888 | 0.6131 |

Precision, sensitivity, and F1 refer to the MI class.

**Key findings**

- The three 1D models have very similar AUROC (0.9263 to 0.9279) and AUPRC (0.8228 to 0.8300). Without confidence intervals or repeated runs, these differences should not be read as meaningful.
- The baseline CNN has the highest sensitivity and F1 at its selected threshold, so the added architectural complexity did not clearly improve performance here.
- The spectrogram model scored lower on every metric except sensitivity, where it exceeded only DenseNet + SE.

## Quick start

The notebook is designed for **Google Colab** with a GPU runtime and Google Drive (about 1.7 GB for the dataset archive, plus checkpoints).

```bash
git clone https://github.com/CornHaki/myocardial-infarction-detection.git
```

1. Open `myocardial_infarction_PTB_XL.ipynb` in Colab.
2. Run the cells in order. Authorize Google Drive access when prompted.

The notebook installs `wfdb`, downloads PTB-XL, trains all four models, evaluates them, and produces the Grad-CAM plots. Outputs are stored in `MyDrive/PTB_XL_Project/`:

| File | Contents |
|---|---|
| `ptb-xl-dataset.zip` | Cached dataset archive |
| `best_ecg_model.pth` | Baseline CNN |
| `best_msa_ecg_model.pth` | Multi-Scale Attention |
| `best_densenet_ecg_model.pth` | DenseNet + SE |
| `best_efficientnet_b0_ecg.pth` | EfficientNet-B0 |

To run locally, change the Colab-specific `/content/drive/...` paths.

**Stack:** PyTorch, Torchvision, WFDB, NumPy, pandas, SciPy, scikit-learn, Matplotlib, Seaborn.

## Dataset

PTB-XL 1.0.3, using the 100 Hz recordings (12 leads, 1,000 samples each).

**Target:** a record is labeled MI (`1`) if any of its `scp_codes` maps to the `MI` diagnostic class in `scp_statements.csv`. All other records are `Normal / Other` (`0`). The negative class is **not** a healthy-control group.

**Split:** the predefined PTB-XL folds, with an explicit check that no patient appears in more than one partition.

| Partition | Folds | Records | MI records |
|---|---|---:|---:|
| Train | 1–8 | 17,418 | 4,379 |
| Validation | 9 | 2,183 | 540 |
| Test | 10 | 2,198 | 550 |
| **Total** | 1–10 | **21,799** | **5,469** |

## Method

### Preprocessing (1D models)

1. Load WFDB records and handle NaN values.
2. Apply a third-order Butterworth bandpass filter (0.5–40 Hz).
3. Apply per-lead z-score normalization.
4. Crop to 800 samples (8 s): random for training, center for validation and test.
5. Augment training data only: lead-wise amplitude scaling, Gaussian noise, random lead dropout.

Model input shape: `[batch, 12, 800]`.

### Models

| Model | Design |
|---|---|
| Baseline CNN | Three `Conv1d` blocks (32, 64, 128 channels) and a fully connected head |
| Multi-Scale Attention | Pooled features from three depths, fused with learned per-record softmax weights |
| DenseNet + SE | Three dense blocks of four layers, transition layers, squeeze-and-excitation, global average pooling (440,193 parameters) |
| EfficientNet-B0 | Pretrained backbone on STFT images with a custom binary head |

**STFT pipeline:** per-lead z-score → STFT (`n_fft=64`, `hop_length=8`) → log magnitude → 12 leads stacked into 3 channels of 4 → resize to 224×224 → ImageNet normalization, with time and frequency masking during training.

### Training

- **Loss:** cross-entropy with inverse-frequency class weights (Normal / Other 0.6679, MI 1.9888 in the initial 1D setup).
- **Optimization:** Adam or AdamW with weight decay, depending on the experiment. MSA and DenseNet use `ReduceLROnPlateau`.
- **Schedule:** baseline and DenseNet train for up to 50 epochs, saving the best validation-loss checkpoint.
- **Fine-tuning:** EfficientNet trains the head for 3 epochs, then unfreezes the upper blocks with differential learning rates and early stopping.

## Explainability

A custom `GradCAM1D` class produces a temporal relevance curve from a target layer's activations and gradients. The notebook demonstrates it on DenseNet + SE, overlaying relevance on a selected lead and reporting the true label, prediction, and estimated MI probability.

Grad-CAM shows which time regions influenced the model output. It does **not** establish that the model learned clinically valid ECG criteria.

## Limitations

- **No external validation.** All results come from one dataset and one test fold.
- **No uncertainty estimates.** There are no confidence intervals, repeated seeds, or calibration analysis.
- **Heterogeneous negative class.** `Normal / Other` includes non-MI abnormalities.
- **Uncontrolled comparison.** The models differ in input representation and training configuration.
- **Reproducibility.** Results may vary with hardware, CUDA operations, and library versions.

## Roadmap

- [ ] Report confidence intervals across multiple seeds
- [ ] Run ablations for filtering, cropping, augmentation, and attention
- [ ] Add calibration and subgroup analysis
- [ ] Validate on an independent ECG dataset
- [ ] Refactor the notebook into modules with config files and a pinned `requirements.txt`

## Citation

PTB-XL is distributed through PhysioNet under CC BY 4.0. If you use it, please cite:

- Wagner, P., Strodthoff, N., Bousseljot, R.-D., Samek, W., & Schaeffter, T. (2022). *PTB-XL, a large publicly available electrocardiography dataset* (version 1.0.3). PhysioNet. https://doi.org/10.13026/kfzx-aw45
- Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 7, 154. https://doi.org/10.1038/s41597-020-0495-6

## Author

**Dimpal Baishya**, MCA student
[GitHub](https://github.com/CornHaki) · [LinkedIn](https://linkedin.com/in/dimpalbaishya)
