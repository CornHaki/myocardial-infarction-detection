# 🫀 PTB-XL ECG Analysis for Myocardial Infarction Detection

```{=html}
<p align="center">
```
`<strong>`{=html} 12-Lead ECG Signal Analysis • Deep Learning •
Multi-Scale Attention • Explainable AI `</strong>`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<strong>`{=html} A comparative deep learning study for detecting
myocardial infarction from raw 12-lead ECG signals using 1D CNNs,
Multi-Scale Attention, 1D DenseNet with Squeeze-and-Excitation, and an
EfficientNet-B0 spectrogram pipeline. `</strong>`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">`{=html}
`<img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">`{=html}
`<img src="https://img.shields.io/badge/PhysioNet-PTB--XL-005A9C?style=for-the-badge" alt="PhysioNet PTB-XL">`{=html}
`<img src="https://img.shields.io/badge/ECG-12--Lead%20Signals-0F766E?style=for-the-badge" alt="12-lead ECG">`{=html}
`<img src="https://img.shields.io/badge/XAI-1D%20Grad--CAM-F59E0B?style=for-the-badge" alt="Explainable AI">`{=html}
`<img src="https://img.shields.io/badge/Status-Research%20Prototype-22C55E?style=for-the-badge" alt="Research prototype">`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<a href="#overview">`{=html}Overview`</a>`{=html} •
`<a href="#dataset">`{=html}Dataset`</a>`{=html} •
`<a href="#preprocessing">`{=html}Preprocessing`</a>`{=html} •
`<a href="#model-architectures">`{=html}Architectures`</a>`{=html} •
`<a href="#results">`{=html}Results`</a>`{=html} •
`<a href="#explainable-ai">`{=html}Explainable AI`</a>`{=html} •
`<a href="#installation-and-execution">`{=html}Installation`</a>`{=html}
• `<a href="#limitations">`{=html}Limitations`</a>`{=html}
```{=html}
</p>
```

------------------------------------------------------------------------

## Overview

Electrocardiography (ECG) records the electrical activity of the heart
and is an important source of information for cardiac assessment.
Myocardial infarction (MI) can be associated with changes in ECG
morphology, but automated detection is challenging because patterns vary
across patients, leads, and recording conditions.

This project investigates deep learning methods for **binary myocardial
infarction classification using the 12-lead ECG signals in the PTB-XL
dataset**. Unlike an image-only ECG pipeline, the primary models process
the underlying time-series signals directly. A separate experiment
converts ECG signals into short-time Fourier transform (STFT)
representations and evaluates a 2D EfficientNet-B0 model.

The notebook develops and compares four model configurations:

1.  **1D Baseline CNN** --- a temporal convolutional neural network for
    raw ECG signals.
2.  **1D Multi-Scale Attention (MSA)** --- a temporal CNN that combines
    features from multiple stages using learned scale weights.
3.  **1D DenseNet + Squeeze-and-Excitation (SE)** --- a densely
    connected temporal network with channel attention.
4.  **2D EfficientNet-B0 (STFT)** --- an image-based model trained on
    spectrogram representations of the 12-lead signals.

A **1D Grad-CAM** implementation is also included to inspect temporal
regions that contribute to a model's MI score.

> **Important:** This repository is an academic research prototype. It
> is not a clinically validated diagnostic system and must not be used
> for diagnosis, screening, treatment, or medical decision-making.

------------------------------------------------------------------------

## Key Features

### Patient-independent evaluation

The notebook uses the predefined PTB-XL folds to create separate
training, validation, and test partitions:

-   Folds 1--8: Training
-   Fold 9: Validation
-   Fold 10: Test

It also checks patient identifiers across the three partitions and
asserts that there is no patient overlap. This is intended to reduce the
risk of patient-level data leakage.

### Raw 12-lead ECG processing

The 1D models consume the 12-lead low-resolution PTB-XL waveforms rather
than rendered ECG images.

The refined dataset pipeline includes:

-   WFDB record loading
-   NaN handling
-   0.5--40 Hz Butterworth bandpass filtering
-   Per-lead Z-score normalization
-   Fixed-length temporal cropping
-   Training-only signal augmentation

### Class-imbalance handling

The notebook calculates inverse-frequency class weights from the
training labels and supplies them to `CrossEntropyLoss`. This gives the
minority MI class a larger contribution to the training loss.

### Multiple architecture experiments

Four configurations are evaluated using the same broad patient-level
fold strategy. The comparison includes threshold selection on the
validation fold and evaluation on the held-out test fold.

### Explainable AI with 1D Grad-CAM

The notebook implements temporal Grad-CAM for 1D convolutional models.
It overlays relevance scores on an ECG lead waveform to help inspect
which time regions influence a selected class score.

------------------------------------------------------------------------

## Dataset

### PTB-XL

The project uses the **PTB-XL, a large publicly available
electrocardiography dataset**, distributed through PhysioNet.

-   Dataset: [PTB-XL on
    PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/)
-   Version used by the notebook: **1.0.3**
-   Download archive: [PTB-XL v1.0.3
    ZIP](https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip)

The notebook downloads the dataset archive, extracts it in the Google
Colab runtime, and reads the metadata and WFDB signal records.

### Target definition

The notebook creates a binary target named `target_mi` by examining the
`scp_codes` metadata and mapping codes whose `diagnostic_class` in
`scp_statements.csv` is `MI`.

  ------------------------------------------------------------------------
                         Label Class                 Meaning
  ---------------------------- --------------------- ---------------------
                           `0` Normal / Other        Record without an MI
                                                     diagnostic superclass
                                                     code

                           `1` Myocardial Infarction Record containing an
                                                     MI diagnostic
                                                     superclass code
  ------------------------------------------------------------------------

**Important:** `Normal / Other` is a combined negative class. It should
not be interpreted as a cohort consisting exclusively of clinically
normal ECGs.

### Patient-level split

The notebook reports the following partition sizes:

  Partition      PTB-XL folds      Records   MI records
  ------------ -------------- ------------ ------------
  Training               1--8       17,418        4,379
  Validation                9        2,183          540
  Test                     10        2,198          550
  **Total**         **1--10**   **21,799**    **5,469**

The notebook verifies zero patient overlap between training, validation,
and test partitions.

------------------------------------------------------------------------

## Preprocessing

### 1. Signal loading

PTB-XL stores ECG records in WFDB format. The notebook uses the `wfdb`
package to load the low-resolution signal file referenced by
`filename_lr`.

The signals are represented as 12 leads over 1,000 samples at 100 Hz.

``` text
Input ECG record
      │
      ▼
WFDB record loading
      │
      ▼
NaN handling
      │
      ▼
12-lead signal array
      │
      ▼
Filtering and normalization
```

### 2. Bandpass filtering

The refined 1D dataset applies a third-order Butterworth bandpass
filter:

  Parameter               Value
  -------------------- --------
  Low cutoff             0.5 Hz
  High cutoff             40 Hz
  Sampling frequency     100 Hz
  Filter order                3

The filter is applied along the time axis of each lead.

### 3. Per-lead Z-score normalization

Each lead is standardized independently:

\[ x' = `\frac{x-\mu}{\sigma+\epsilon}`{=tex} \]

where (`\mu`{=tex}) and (`\sigma`{=tex}) are computed over the time axis
for that lead.

### 4. Temporal cropping

The refined dataset uses a crop length of **800 samples**. Training
records receive a random crop when the signal is longer than the crop
length. Validation and test records use a deterministic center crop.

At 100 Hz, 800 samples represent 8 seconds of signal.

### 5. Training-time augmentation

The 1D training dataset applies augmentation during training:

-   Random temporal crop
-   Lead-wise amplitude scaling
-   Low-level Gaussian noise
-   Random lead dropout

The validation and test datasets do not apply these random training
augmentations.

### 6. Tensor representation

The 1D models receive batches with the following shape:

``` text
[Batch Size, 12, 800]
```

where:

-   `12` represents the ECG leads
-   `800` represents the cropped time samples

------------------------------------------------------------------------

## Model Architectures

The notebook compares three 1D temporal architectures and one 2D
spectrogram architecture.

### 1. 1D Baseline CNN

The baseline model uses sequential `Conv1d` blocks to extract temporal
ECG features.

  Block        Main operations                                    Output channels
  ------------ ------------------------------------------------ -----------------
  Block 1      Conv1D, BatchNorm, ReLU, MaxPool                                32
  Block 2      Conv1D, BatchNorm, ReLU, MaxPool                                64
  Block 3      Conv1D, BatchNorm, ReLU, Adaptive Average Pool                 128
  Classifier   Linear, ReLU, Dropout, Linear                            2 classes

The model learns temporal representations from all 12 leads and produces
logits for the two target classes.

``` text
12-Lead ECG Signal
       │
       ▼
   Conv1D Block 1
       │
       ▼
   Conv1D Block 2
       │
       ▼
   Conv1D Block 3
       │
       ▼
 Adaptive Average Pool
       │
       ▼
 Fully Connected Head
       │
       ▼
 Normal / Other | MI
```

### 2. 1D Multi-Scale Attention (MSA)

The MSA model extracts representations at three successive temporal
scales:

-   Scale 1: 32-channel shallow representation
-   Scale 2: 64-channel intermediate representation
-   Scale 3: 128-channel deeper representation

Adaptive average pooling converts each feature map into a vector. The
vectors are concatenated, and an attention network predicts three scale
weights using a Softmax layer. Each scale vector is multiplied by its
corresponding weight before classification.

``` text
              12-Lead ECG
                   │
                   ▼
             Scale 1 CNN
                32 ch
                   │
                   ▼
             Scale 2 CNN
                64 ch
                   │
                   ▼
             Scale 3 CNN
               128 ch
                   │
          ┌────────┼────────┐
          ▼        ▼        ▼
        Pool     Pool     Pool
          └────────┼────────┘
                   ▼
          Concatenate Features
                   │
                   ▼
          Learn 3 Attention Weights
                   │
                   ▼
          Weighted Scale Fusion
                   │
                   ▼
           Classification Head
                   │
                   ▼
          Normal / Other | MI
```

The attention weights are learned per input record. This lets the
classifier assign different importance to the three feature scales.

### 3. 1D DenseNet + Squeeze-and-Excitation

The notebook also implements a 1D DenseNet-style architecture.

Its components include:

-   A convolutional stem with initial temporal downsampling
-   Three dense blocks, each containing four dense layers
-   Transition layers between dense blocks
-   Batch normalization and ReLU
-   Dropout within dense layers
-   A Squeeze-and-Excitation (SE) attention block
-   Global average pooling
-   A fully connected classification head

Each dense layer concatenates its newly generated features with the
features passed into it. The SE block uses global temporal pooling and
fully connected layers to generate channel-wise weights.

The notebook reports **440,193 trainable parameters** for this model
configuration.

``` text
12-Lead ECG
     │
     ▼
 Convolutional Stem
     │
     ▼
 Dense Block 1
     │
     ▼
 Transition Layer
     │
     ▼
 Dense Block 2
     │
     ▼
 Transition Layer
     │
     ▼
 Dense Block 3
     │
     ▼
 BatchNorm + ReLU
     │
     ▼
 Squeeze-and-Excitation
     │
     ▼
 Global Average Pooling
     │
     ▼
 Classification Head
     │
     ▼
 Normal / Other | MI
```

### 4. 2D EfficientNet-B0 using STFT

As a separate representation-learning experiment, the notebook converts
each 12-lead ECG record into an STFT-based 2D representation.

The pipeline:

1.  Standardizes each lead.
2.  Computes the short-time Fourier transform using `n_fft=64` and
    `hop_length=8`.
3.  Computes the log magnitude of the STFT.
4.  Groups the 12 leads into three stacked channels, with four leads per
    channel.
5.  Resizes the resulting tensor to `224 × 224`.
6.  Applies ImageNet normalization.
7.  Applies light time and frequency masking during training.

The resulting three-channel representation is passed to a pretrained
EfficientNet-B0 model. Its classifier is replaced with a custom head for
binary classification.

Training is performed in two stages:

-   **Stage 1:** Freeze the feature backbone and warm up the classifier
    head for 3 epochs.
-   **Stage 2:** Unfreeze the upper feature blocks and fine-tune with
    differential learning rates, using validation loss and early
    stopping.

``` text
12-Lead ECG Signal
        │
        ▼
   Per-Lead Z-Score
        │
        ▼
       STFT
        │
        ▼
  Log-Magnitude Spectrogram
        │
        ▼
  Group 12 Leads into 3 Channels
        │
        ▼
      Resize 224×224
        │
        ▼
  ImageNet Normalization
        │
        ▼
  Pretrained EfficientNet-B0
        │
        ▼
  Custom Classification Head
        │
        ▼
  Normal / Other | MI
```

------------------------------------------------------------------------

## Training Strategy

### Class-weighted Cross-Entropy

The training pipeline calculates inverse-frequency weights from the
training partition:

\[ w_c = `\frac{N}{K \cdot N_c}`{=tex} \]

where:

-   \(N\) is the number of training records
-   \(K\) is the number of classes
-   (N_c) is the number of records belonging to class (c)

The weights are passed to PyTorch's `CrossEntropyLoss`.

The notebook's reported weights for the initial 1D training setup are
approximately:

  Class                     Weight
  ----------------------- --------
  Normal / Other            0.6679
  Myocardial Infarction     1.9888

### Optimizers and scheduling

The notebook uses Adam or AdamW, depending on the model experiment, with
weight decay. The MSA and DenseNet training paths also use
`ReduceLROnPlateau` to reduce the learning rate when validation loss
stops improving.

The baseline and DenseNet training loops run for up to 50 epochs and
save model weights when validation loss improves. The EfficientNet
experiment uses a staged fine-tuning procedure with early stopping.

### Decision threshold tuning

For the DenseNet and unified model-comparison evaluation, the decision
threshold is selected using the validation partition by maximizing
F1-score along the precision-recall curve. The selected threshold is
then applied to the held-out test predictions.

This separates threshold selection from final test evaluation.

------------------------------------------------------------------------

## Results

The notebook's unified comparison cell reports the following results on
the PTB-XL Fold 10 test partition. Thresholds are selected using the
corresponding validation partition.

### Four-model comparison

  ---------------------------------------------------------------------------------------------------------------------------
  Model               Validation        AUROC        AUPRC     Accuracy MI Precision   MI Recall /   Specificity        MI F1
                       threshold                                                       Sensitivity               
  ----------------- ------------ ------------ ------------ ------------ ------------ ------------- ------------- ------------
  1D Baseline CNN          0.641       0.9277       0.8240   **0.8717**       0.7359    **0.7600**        0.9090   **0.7478**

  1D Multi-Scale           0.688       0.9263   **0.8300**       0.8699       0.7357        0.7491        0.9102       0.7423
  Attention                                                                                                      

  1D DenseNet + SE         0.751   **0.9279**       0.8228       0.8676   **0.7524**        0.7018    **0.9229**       0.7262

  2D                       0.514       0.8371       0.6453       0.7721       0.5329        0.7218        0.7888       0.6131
  EfficientNet-B0                                                                                                
  (STFT)                                                                                                         
  ---------------------------------------------------------------------------------------------------------------------------

The values above are copied from the notebook's saved unified comparison
output. They are experimental results on this particular test partition,
not estimates of clinical performance.

### Interpretation

-   The **1D DenseNet + SE** configuration has the highest reported
    AUROC (0.9279) and specificity (0.9229).
-   The **1D Baseline CNN** has the highest reported accuracy (0.8717),
    MI recall (0.7600), and MI F1-score (0.7478) in this comparison.
-   The **1D MSA** model has the highest reported AUPRC (0.8300).
-   The **2D EfficientNet-B0 STFT** experiment has lower scores than the
    three 1D models in this particular evaluation.

No single metric fully describes performance, particularly with an
imbalanced medical classification dataset. Sensitivity, specificity,
precision, F1-score, AUROC, AUPRC, and the confusion matrix should be
considered together.

### Test-set size

The Fold 10 test set contains 2,198 records:

  Target class              Test records
  ----------------------- --------------
  Normal / Other                   1,648
  Myocardial Infarction              550
  **Total**                    **2,198**

------------------------------------------------------------------------

## Explainable AI

### 1D Grad-CAM

The notebook implements a custom `GradCAM1D` class for temporal
convolutional networks.

The method:

1.  Registers a forward hook on a selected target layer.
2.  Stores the layer activations and gradients.
3.  Computes gradients for the selected class score.
4.  Averages gradients over the temporal dimension to obtain channel
    weights.
5.  Combines the weighted activations.
6.  Applies ReLU and min-max normalization to produce a temporal
    relevance curve.

The notebook demonstrates Grad-CAM with the DenseNet + SE model, using
its attention layer as the target layer when attention is enabled.

### Visualization

The visualization displays:

-   The selected ECG lead waveform
-   A Grad-CAM relevance overlay along the time axis
-   A separate temporal importance curve
-   The true class, predicted class, and estimated MI probability

The implementation can be configured to inspect different leads.

> Grad-CAM indicates which temporal regions influence the model's
> output. It does not establish that the model has learned clinically
> valid ECG criteria, and it should not be interpreted as a clinical
> explanation.

------------------------------------------------------------------------

## Installation and Execution

### Environment

The notebook is designed to run in **Google Colab** and uses Google
Drive to store the downloaded dataset archive and model checkpoints.

Recommended environment:

-   Python 3.8+
-   PyTorch
-   Torchvision
-   CUDA-enabled GPU recommended
-   Google Colab with Google Drive access
-   Sufficient Google Drive storage for the PTB-XL archive
    (approximately 1.7 GB)

### 1. Clone the repository

``` bash
git clone https://github.com/CornHaki/myocardial-infarction-detection.git
cd myocardial-infarction-detection
```

### 2. Open the notebook

Open `myocardial_infarction_PTB_XL.ipynb` in Google Colab or upload it
to Colab.

### 3. Install WFDB

The notebook installs the WFDB package:

``` python
!pip install wfdb
```

The notebook also imports common scientific Python and deep learning
libraries, including PyTorch, Torchvision, NumPy, Pandas, SciPy,
scikit-learn, Matplotlib, and Seaborn. Google Colab normally provides
many of these packages already.

### 4. Mount Google Drive

Run the notebook's Google Drive mounting cell and authorize access when
prompted. The notebook creates the following project directory:

``` text
MyDrive/
└── PTB_XL_Project/
    └── ptb-xl-dataset.zip
```

### 5. Download and extract PTB-XL

The notebook downloads PTB-XL v1.0.3 from PhysioNet and extracts it to
the Colab runtime's local storage. The dataset archive is retained in
Google Drive so it does not need to be downloaded again when it is
already present.

### 6. Run the notebook cells in order

Execute the notebook sequentially. It performs metadata preparation,
patient-level splitting, signal preprocessing, model training,
evaluation, Grad-CAM visualization, and the final four-model comparison.

**Note:** The notebook uses Google Colab-specific paths such as
`/content/drive/MyDrive/PTB_XL_Project`. These paths are not directly
portable to a local computer without adapting the data and checkpoint
paths.

------------------------------------------------------------------------

## Dependencies and Technology Stack

  Category                 Libraries / Tools
  ------------------------ ---------------------------------------------
  Programming Language     Python
  Deep Learning            PyTorch
  Model Backbones          Custom 1D CNN, 1D DenseNet, EfficientNet-B0
  ECG Data Access          WFDB
  Signal Processing        SciPy
  Data Handling            NumPy, Pandas
  Evaluation               scikit-learn
  Visualization            Matplotlib, Seaborn
  Experiment Environment   Google Colab
  Storage                  Google Drive

------------------------------------------------------------------------

## Project Structure

The uploaded notebook is a self-contained, cell-based research workflow.
The following is a suggested organization if the project is later
refactored into reusable Python modules; it is not a claim that these
files already exist in the repository.

``` text
myocardial-infarction-detection/
│
├── notebooks/
│   └── myocardial_infarction_PTB_XL.ipynb
│
├── data/
│   └── PTB-XL/                 # Download separately from PhysioNet
│
├── models/                     # Optional exported checkpoints
│
├── results/
│   ├── confusion_matrices/
│   ├── roc_curves/
│   ├── precision_recall_curves/
│   └── gradcam/
│
├── README.md
└── requirements.txt
```

The notebook currently saves checkpoints under the Google Drive
directory `PTB_XL_Project`, including:

-   `best_ecg_model.pth`
-   `best_msa_ecg_model.pth`
-   `best_densenet_ecg_model.pth`
-   `best_efficientnet_b0_ecg.pth`

These checkpoints are generated when the corresponding training cells
are run; they are not embedded in the notebook file itself.

------------------------------------------------------------------------

## Limitations and Research Considerations

### 1. Research prototype, not a diagnostic tool

The models have not been clinically validated and should not be used to
make medical decisions.

### 2. Binary target definition

The negative class is `Normal / Other`, defined as records without an MI
diagnostic superclass code in the metadata. It is not equivalent to a
carefully curated healthy-control group.

### 3. Dataset scope

The reported results are based on one dataset source and its predefined
Fold 10 test partition. External validation across hospitals, devices,
acquisition protocols, and patient populations is not demonstrated in
this notebook.

### 4. Threshold selection

The notebook selects decision thresholds using the validation partition
for the unified model comparison. Thresholds and resulting metrics may
change with different validation data, preprocessing, or model
checkpoints.

### 5. Signal preprocessing and augmentation

Filtering, normalization, temporal cropping, and augmentation affect the
signal representation. Their impact should be assessed through ablation
studies and reproducible experiments.

### 6. Model comparison

The four approaches use different input representations and training
configurations. Their results provide an experimental comparison within
this notebook, but do not constitute a controlled clinical benchmark.

### 7. Reproducibility and artifacts

The notebook uses a fixed seed in its initial data preparation, but
exact reproducibility can still depend on hardware, CUDA operations,
library versions, and runtime state. Model checkpoints and the PTB-XL
dataset must be obtained separately.

------------------------------------------------------------------------

## Roadmap

Potential next steps for further research and engineering include:

### Experimental improvements

-   [ ] Add repeated runs with multiple random seeds
-   [ ] Perform ablation studies for filtering, cropping, augmentation,
    and attention
-   [ ] Compare alternative threshold-selection criteria
-   [ ] Add calibration and uncertainty estimation
-   [ ] Report confidence intervals for test metrics
-   [ ] Validate on an independent ECG dataset
-   [ ] Evaluate subgroup performance where appropriate and supported by
    metadata

### Model improvements

-   [ ] Explore temporal Transformer architectures
-   [ ] Investigate lead-aware attention mechanisms
-   [ ] Compare additional 1D CNN and residual architectures
-   [ ] Explore multimodal fusion of raw ECG signals and image
    representations
-   [ ] Investigate self-supervised ECG representation learning

### Engineering improvements

-   [ ] Refactor notebook code into reusable modules
-   [ ] Add a pinned `requirements.txt`
-   [ ] Add configuration files for dataset and checkpoint paths
-   [ ] Add automated evaluation scripts
-   [ ] Add experiment logging and checkpoint metadata
-   [ ] Build a research demo interface only after appropriate
    validation and safeguards

These items are proposed future work and are not represented as
completed notebook features.

------------------------------------------------------------------------

## Medical Disclaimer

This project is intended strictly for educational and research purposes.
It is not approved, certified, or clinically validated for diagnosis,
screening, treatment, or medical decision-making.

Model predictions and Grad-CAM visualizations should not be used as a
substitute for assessment by a qualified healthcare professional. Do not
use this project to delay or replace emergency care.

------------------------------------------------------------------------

## Dataset and Research Acknowledgement

This project uses the PTB-XL dataset made publicly available through
PhysioNet.

-   Dataset page: [PTB-XL
    v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)
-   Dataset archive: [PTB-XL v1.0.3
    ZIP](https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip)

Please consult the dataset documentation and cite the PTB-XL publication
and dataset DOI as required by the dataset's terms of use.

------------------------------------------------------------------------

## Author

```{=html}
<p align="center">
```
`<strong>`{=html}Dimpal Baishya`</strong>`{=html}

`<br>`{=html}

AI Developer • Full-Stack Software Engineer • MCA Student

`<br>`{=html}`<br>`{=html}

`<a href="https://github.com/CornHaki">`{=html}
`<img src="https://img.shields.io/badge/GitHub-CornHaki-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub">`{=html}
`</a>`{=html}

`<a href="https://linkedin.com/in/dimpalbaishya">`{=html}
`<img src="https://img.shields.io/badge/LinkedIn-Dimpal%20Baishya-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn">`{=html}
`</a>`{=html}

```{=html}
</p>
```

------------------------------------------------------------------------

```{=html}
<p align="center">
```
`<strong>`{=html}ECG Signal Analysis • Deep Learning • Explainable
AI`</strong>`{=html} `<br>`{=html} `<sub>`{=html}Built for research,
experimentation, and responsible medical AI development.`</sub>`{=html}
```{=html}
</p>
```
