# Face2EEG

**Research code accompanying the manuscript:**

*Facial-video-based estimation of preprocessed EEG signals is outperformed by joint EOG regression in within-participant comparisons*

Face2EEG is a research codebase for within-participant estimation of recorded, preprocessed EEG signals from facial videos using a PhysNet-based spatiotemporal 3D convolutional neural network (3D CNN), and for comparison with joint horizontal and vertical electrooculographic (hEOG/vEOG) regression.

The project uses the DEAP dataset and includes the preprocessing, training, validation, and statistical-analysis procedures used in the study.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Methodological Overview](#methodological-overview)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Expected Data Layout](#expected-data-layout)
- [Quickstart](#quickstart)
- [End-to-End Workflow](#end-to-end-workflow)
- [Analyses and Experiments](#analyses-and-experiments)
- [EOG Shuffled-Pairing Control](#eog-shuffled-pairing-control)
- [Reproducibility](#reproducibility)
- [Statistical Analysis](#statistical-analysis)
- [Design Principles](#design-principles)
- [Citation](#citation)
- [License](#license)
- [Acknowledgments](#acknowledgments)
- [Contributors](#contributors)

---

## Overview

This study investigates whether facial-video frames can be used to estimate recorded, preprocessed EEG signals under a trial-matched, within-participant evaluation.

Face2EEG uses the DEAP dataset and a PhysNet-based spatiotemporal 3D CNN to estimate EEG signals from facial-video sequences. Separate models are evaluated for three EEG channels:

- Fz (frontal)
- Pz (parietal)
- Oz (occipital)

The final analysis includes 18 participants, each contributing 40 matched EEG-video trials, using five-fold within-participant GroupKFold validation.

The Video model is evaluated against shuffled-pairing and trivial-predictor controls. Its predictive performance is also compared with joint hEOG/vEOG linear regression under matched cross-validation partitions.

The project is organized into three main components:

- `core/` contains reusable data-processing, modeling, training, evaluation, and statistical utilities.
- `training/` contains notebooks for executing the experiments.
- `analysis/` contains notebooks for statistical analysis and generation of tables and figures.

---

## Key Features

- **Within-participant EEG signal estimation:** Separate models are trained and evaluated for individual participants.

- **PhysNet-based spatiotemporal 3D CNN:** A modified PhysNet-3DCNN-ED architecture estimates recorded, preprocessed EEG signal segments from facial-video sequences.

- **Three EEG target channels:** Fz, Pz, and Oz are evaluated using separate models.

- **Five-fold GroupKFold validation:** Complete trials are assigned to training and held-out partitions within each participant.

- **Training-restricted standardization:** EEG and EOG standardization parameters are fitted using training trials only and applied unchanged to held-out data.

- **Video shuffled-pairing control:** Video–EEG trial correspondence is disrupted independently within training and held-out partitions.

- **Trivial predictors:** Three non-trained predictors are implemented: the zero-output predictor, training-mean constant, and training-set mean waveform.

- **Joint EOG regression:** Horizontal and vertical EOG signals are jointly used as predictors in fold-specific linear regression models.

- **EOG shuffled-pairing control:** The correspondence between hEOG/vEOG predictors and EEG target trials is disrupted within each training and held-out partition.

- **Signal-level EEG–EOG coupling:** Broadband signed Pearson correlation and magnitude-squared coherence are used to characterize associations between recorded EEG and EOG signals.

- **Waveform-level evaluation:** Pearson correlation and RMSE are used to characterize the agreement between estimated and recorded, preprocessed EEG signals.

- **Spectral evaluation:** Welch PSD, magnitude-squared coherence, and relative band-power error are used to assess spectral agreement.

- **Participant-level and population-level inference:** Trials are treated as repeated observations within participants, while participants are the independent units for population-level inference.

---

## Methodological Overview

### Dataset and participant selection

The study uses the DEAP dataset, which contains EEG and peripheral physiological recordings from 32 participants, with facial-video recordings available for 22 participants.

Four participants (S3, S5, S11, and S14) were excluded because at least one facial-video trial was missing due to technical recording issues.

The final analysis includes 18 participants, each contributing 40 matched EEG-video trials, giving a total of 720 trials.

### EEG preprocessing

The released preprocessed DEAP EEG signals were used in this study.

The EEG signals had already undergone:

- EOG artifact correction as part of the DEAP preprocessing pipeline.
- Downsampling to 128 Hz.
- Band-pass filtering between 4 and 45 Hz.
- Common-average referencing.

Each trial contains a 3-second pretrial baseline followed by a 60-second stimulus period.

The first 384 samples (3 seconds) were removed, leaving 7,680 samples (60 seconds) per trial.

Residual ocular and movement-related contributions cannot be completely excluded. Agreement between estimated and recorded EEG signals is therefore not interpreted as evidence that the Video model recovers isolated cortical activity.

### Facial-video preprocessing

Facial-video preprocessing consists of face detection and cropping, followed by frame resizing and normalization.

Face detection was performed using the HOG+SVM approach. Detection was carried out every 25 frames, up to 3,000 frames per video.

The average bounding box was calculated separately for each video and applied consistently to its frames.

The resulting facial crops were resized to 32 × 32 RGB frames for model input. Pixel intensities were divided by 255, and the spatial mean was subtracted separately for each color channel in each frame.

The preprocessing implementation is located in:

`core/data/video.py`

and:

`core/data/preprocess_faces.py`

### EEG–video trial matching and temporal correspondence

Preprocessed EEG trials are ordered by DEAP experiment identity, whereas facial-video filenames encode presentation order.

The correspondence between these two indexing systems is established using `experiment2trial.csv`.

The mapping is implemented in:

`core/data/mapper.py`

and used by:

`core/data/video.py`

The chronological ordering of video frames and EEG samples is preserved over the nominal 60-second stimulus interval.

According to the DEAP documentation, synchronization accuracy was approximately 1/25 second (about 40 ms), barring human error. This is the accuracy reported by the dataset creators; residual timing offsets were not independently measured or corrected in the present study.

### Video model and temporal segmentation

The proposed network is an adaptation of the PhysNet-3DCNN-ED architecture.

The video input consists of consecutive RGB facial frames, and the output is the estimated EEG signal segment corresponding to the same nominal time interval.

The sampling rates are:

- Facial video: 50 frames per second.
- EEG: 128 samples per second.

The main population-level experiments use 2-second input windows:

- 100 video frames.
- 256 EEG samples.

Training windows overlap by 50% in the population-level experiments, whereas held-out video windows are non-overlapping.

Separate models are trained for Fz, Pz, and Oz.

For the main population-level experiments, the models use MSE loss. The training configuration includes 10 epochs, a batch size of 16, an initial learning rate of 1 × 10⁻⁴, and a weight-decay coefficient of 1 × 10⁻⁵.

### Spectral analysis

Spectral analyses of the estimated and recorded EEG signals are restricted to the following bands:

| Band | Frequency range |
|---|---:|
| Theta | 4–8 Hz |
| Alpha | 8–13 Hz |
| Beta | 13–25 Hz |

The nominal Nyquist frequency of 50-fps facial video is 25 Hz. Gamma-band estimation was therefore not evaluated.

The upper beta-band boundary coincides with the video-input Nyquist limit and should be interpreted with particular caution.

---

## Repository Structure

The project is organized as follows:

```text
face2eeg/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── __init__.py
│
├── core/
│   ├── config.py
│   ├── coupling.py
│   ├── evaluation.py
│   ├── plotting.py
│   ├── results.py
│   ├── signals.py
│   ├── stats.py
│   ├── training.py
│   ├── README.md
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── cache.py
│   │   ├── cv.py
│   │   ├── mapper.py
│   │   ├── participant.py
│   │   ├── peripheral.py
│   │   ├── physio.py
│   │   ├── preprocess_faces.py
│   │   ├── scaler.py
│   │   ├── segmentation.py
│   │   ├── video.py
│   │   ├── README.md
│   │   └── __init__.py
│   │
│   ├── experiments/
│   │   ├── eog_baseline.py
│   │   ├── eog_shuffled.py
│   │   ├── pipeline.py
│   │   ├── trivial_baselines.py
│   │   ├── README.md
│   │   └── __init__.py
│   │
│   └── models/
│       ├── checkpoint.py
│       ├── losses.py
│       ├── physnet.py
│       ├── README.md
│       └── __init__.py
│
├── training/
│   ├── 01_loss_function.ipynb
│   ├── 02_segment_lengths.ipynb
│   ├── 03_between_participant_variability.ipynb
│   ├── 04_channel_specificity.ipynb
│   ├── 05_eog_eeg.ipynb
│   ├── 06_null_models.ipynb
│   ├── 07_eog_shuffled.ipynb
│   └── README.md
│
└── analysis/
    ├── 01_loss_function.ipynb
    ├── 02_segment_lengths.ipynb
    ├── 03_null_models.ipynb
    ├── 04_eog_eeg.ipynb
    ├── 06_eog_shuffled.ipynb
    ├── helpers.py
    ├── README.md
    └── __init__.py
```

### Core modules

| Module | Description |
|---|---|
| `core/config.py` | Global constants, sampling rates, channel indices, participant lists, random seed, and frequency bands |
| `core/signals.py` | Band-pass filtering utilities |
| `core/stats.py` | Correlation, statistical summaries, confidence intervals, and permutation-test utilities |
| `core/coupling.py` | Signal-level EEG–peripheral signal coupling analysis |
| `core/evaluation.py` | Batched model prediction and evaluation |
| `core/results.py` | Experiment result loading and reconstruction of held-out trials |
| `core/training.py` | Neural-network training loop, optimization, learning-rate scheduling, and checkpoints |
| `core/plotting.py` | Plotting utilities |
| `core/data/` | Physiological-data loading, video loading, preprocessing, scaling, trial matching, segmentation, and cross-validation |
| `core/experiments/` | Video-model, joint EOG-regression, shuffled EOG-regression, and trivial-baseline implementations |
| `core/models/` | PhysNet architecture, loss functions, and checkpoint utilities |

### Training notebooks

The notebooks in `training/` execute the respective experiments.

| Notebook | Description |
|---|---|
| `01_loss_function.ipynb` | Loss-function comparison using Subject 2 and Fz |
| `02_segment_lengths.ipynb` | Segment-length comparison using Subject 2 and Fz |
| `03_between_participant_variability.ipynb` | Population-level within-participant Fz estimation |
| `04_channel_specificity.ipynb` | Additional Video-model evaluation for Pz and Oz |
| `05_eog_eeg.ipynb` | Signal-level EEG–EOG coupling and joint EOG regression |
| `06_null_models.ipynb` | Video shuffled-pairing null model and trivial predictors |
| `07_eog_shuffled.ipynb` | Shuffled-pairing EOG regression control |

### Analysis notebooks

| Notebook | Description |
|---|---|
| `01_loss_function.ipynb` | Analysis of loss-function comparisons |
| `02_segment_lengths.ipynb` | Analysis of segment-length comparisons |
| `03_null_models.ipynb` | Analysis of video shuffled-pairing and trivial predictors |
| `04_eog_eeg.ipynb` | EEG–EOG coupling and Video-versus-EOG comparison |
| `06_eog_shuffled.ipynb` | Analysis of matched and shuffled-pairing EOG regression |

Every major subdirectory contains a README with additional module-level documentation:

- `core/README.md`
- `core/data/README.md`
- `core/experiments/README.md`
- `core/models/README.md`
- `training/README.md`
- `analysis/README.md`

---

## Installation

### Requirements

Create a Python virtual environment and install the dependencies listed in `requirements.txt`.

```bash
python -m venv venv
```

Activate the environment.

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

The main third-party libraries used in the project include:

| Package | Purpose |
|---|---|
| NumPy | Numerical operations |
| Pandas | Tabular data processing |
| SciPy | Signal processing, Welch PSD, coherence, and statistical procedures |
| scikit-learn | GroupKFold, standardization, and linear regression |
| PyTorch | PhysNet model training and inference |
| OpenCV | Facial-video processing and frame operations |
| PIMS | Video frame reading |
| dlib | Face detection |
| Statsmodels | Multiple-comparison correction utilities |
| Matplotlib | Data visualization |

The exact dependency specifications are provided in `requirements.txt`.

A CUDA-capable GPU is recommended for the video-model training notebooks.

The EOG regression and trivial-predictor analyses do not require a GPU.

### Face-detection backend

The facial-video preprocessing pipeline uses dlib.

Installing dlib may require CMake and a C++ compiler, depending on the operating system and Python environment.

On Ubuntu:

```bash
sudo apt install cmake build-essential
```

On macOS:

```bash
brew install cmake
```

On Windows, install Visual Studio Build Tools with the C++ development workload.

---

## Expected Data Layout

The pipeline expects the DEAP physiological recordings, facial videos, and experiment-to-video mapping file under a common `DATA_ROOT`.

The expected structure is:

```text
DATA_ROOT/
├── experiment2trial.csv
│
├── Physiological_data/
│   ├── s01.dat
│   ├── s02.dat
│   ├── ...
│   └── s22.dat
│
├── Face_videos/
│   ├── s01_trial01_cropped.avi
│   ├── s01_trial02_cropped.avi
│   ├── ...
│   └── s22_trial40_cropped.avi
│
└── Experiments/
    └── Cross-Validation/
        ├── Loss-Functions/
        ├── Segment-Lengths/
        ├── Between-Participant-Variability/
        ├── Channel-Specificity/
        ├── EOG-Regression/
        ├── EOG-Shuffled/
        └── Null-Models/
```

### Physiological data

The project loads physiological recordings from the DEAP `.dat` files using:

`core/data/physio.py`

The physiological arrays contain 40 trials, 32 EEG channels, and 8 peripheral channels.

The first 3 seconds of every trial are removed before the 60-second stimulus interval is analyzed.

At 128 Hz, this produces 7,680 samples per retained trial.

The EEG targets are taken from the released preprocessed DEAP arrays.

### Facial videos

The facial videos are loaded using:

`core/data/video.py`

The processed video filenames follow the format:

```text
sXX_trialYY_cropped.avi
```

The video presentation-order trial identifiers are obtained through the experiment-to-trial mapping.

### Experiment-to-video mapping

The file `experiment2trial.csv` is required by:

`core/data/mapper.py`

It provides the mapping between DEAP experiment indices and facial-video presentation-order trial identifiers.

This mapping is necessary because the preprocessed EEG trials are ordered by stimulus identity, whereas video filenames encode presentation order.

The mapping file should be placed directly under `DATA_ROOT`.

### Preparing facial videos

Raw facial videos can be processed using:

```bash
python -m face2eeg.core.data.preprocess_faces
```

Before execution, configure `RAW_ROOT` and `OUT_ROOT` in:

`core/data/preprocess_faces.py`

The output location should correspond to the `Face_videos/` directory expected by the data loader.

The preprocessing implementation:

1. Detects faces every 25 frames, up to 3,000 frames.
2. Calculates the average bounding box for each video.
3. Applies the same bounding box to all frames of that video.
4. Crops and resizes the facial frames to 256 × 256 pixels.
5. Saves the processed video at 50 fps.

During subsequent data loading, frames are resized to 32 × 32 pixels, normalized to the [0, 1] range, and zero-centered separately for each color channel.

### Data access

The DEAP dataset is not redistributed with this repository.

Researchers may request access to the dataset directly from its maintainers for academic research, subject to the DEAP End User Licence Agreement (EULA).

Official DEAP project webpage:

https://www.eecs.qmul.ac.uk/mmv/datasets/deap/

Original dataset publication:

Koelstra, S., et al. (2012). *DEAP: A Database for Emotion Analysis Using Physiological Signals*. IEEE Transactions on Affective Computing.

---

## Quickstart

The Quickstart provides an initial execution test using the development-stage configuration.

First, install the dependencies and configure the data paths in the relevant notebook.

Open:

```text
training/01_loss_function.ipynb
```

This notebook compares two PhysNet-based models trained using MSE and negative Pearson correlation loss, respectively.

The experiment uses:

- Participant: Subject 2.
- EEG target: Fz.
- Video segment duration: 1 second.
- Validation: Five-fold within-participant GroupKFold.
- Training duration: 20 epochs per fold.
- Optimizer: Adam.

The result files are saved under the loss-function experiment directory:

```text
Loss-Functions/Results/
    sub02_chFz_MSE.pkl
    sub02_chFz_NegPearson.pkl
```

After generating these files, execute:

```text
analysis/01_loss_function.ipynb
```

to produce the corresponding statistical summaries, tables, and figures.

The Quickstart is intended as an initial execution test. Reproducing the population-level results requires executing the additional training and analysis notebooks.

---

## End-to-End Workflow

The recommended workflow consists of four main stages.

### 1. Prepare the data

Obtain the DEAP physiological and facial-video data under the applicable EULA.

Arrange the files according to the expected data layout and ensure that `experiment2trial.csv` is available.

If cropped facial videos are not already available, run the facial-video preprocessing procedure after configuring the input and output paths.

Configure `SOURCE_ROOT` and `DATA_ROOT` in the training and analysis notebooks according to the execution environment.

The supplied notebooks include environment-specific path configurations, including local Windows and Google Colab settings.

### 2. Execute the training notebooks

The training notebooks are organized according to the analyses reported in the manuscript.

| Order | Notebook | Analysis |
|---:|---|---|
| 1 | `01_loss_function.ipynb` | Development-stage loss-function comparison |
| 2 | `02_segment_lengths.ipynb` | Development-stage segment-length comparison |
| 3 | `03_between_participant_variability.ipynb` | Population-level Fz Video-model evaluation |
| 4 | `04_channel_specificity.ipynb` | Additional Video-model evaluation for Pz and Oz |
| 5 | `05_eog_eeg.ipynb` | Signal-level EEG–EOG coupling and joint EOG regression |
| 6 | `06_null_models.ipynb` | Video shuffled-pairing null model and trivial predictors |
| 7 | `07_eog_shuffled.ipynb` | EOG shuffled-pairing control |

The notebooks call the corresponding reusable functions implemented in `core/`.

Experiment outputs, including prediction files and model checkpoints where applicable, are stored in the experiment-specific directories under:

```text
DATA_ROOT/Experiments/Cross-Validation/
```

### 3. Analyze the results

After generating the required experiment outputs, execute the corresponding notebooks in `analysis/`.

The analysis notebooks load held-out predictions, reconstruct complete 60-second EEG signals, and perform the relevant statistical analyses.

The analyses include participant-level estimates, population-level summaries, confidence intervals, paired contrasts, and figure and table generation.

The EOG shuffled-pairing analysis additionally verifies trial mappings, target alignment, prediction variability, and the correspondence between stored permutations and source-trial indices.

### 4. Reproduce the manuscript results

The following analysis notebooks correspond to the principal analytical components:

| Analysis | Notebook |
|---|---|
| Loss-function comparison | `analysis/01_loss_function.ipynb` |
| Segment-length comparison | `analysis/02_segment_lengths.ipynb` |
| Video shuffled-pairing and trivial predictors | `analysis/03_null_models.ipynb` |
| Signal-level EEG–EOG coupling and Video-versus-EOG comparison | `analysis/04_eog_eeg.ipynb` |
| EOG shuffled-pairing control | `analysis/06_eog_shuffled.ipynb` |

The manuscript's main tables, supplementary tables, and figures are associated with the corresponding analysis notebooks and their saved experiment outputs.

For the principal control analyses:

- `analysis/03_null_models.ipynb` analyzes the video shuffled-pairing null model and trivial predictors.
- `analysis/04_eog_eeg.ipynb` analyzes signal-level EEG–EOG coupling and compares the Video model with joint EOG regression.
- `analysis/06_eog_shuffled.ipynb` analyzes matched and shuffled-pairing EOG regression.

The complete code required for these analyses is distributed across the corresponding experiment modules, data-processing utilities, statistical utilities, and notebooks.

---

## Analyses and Experiments

The study consists of development-stage configuration analyses, population-level Video-model evaluation, signal-level EEG–EOG coupling analysis, and comparisons between video-based estimation and joint EOG regression.

### 1. Development-stage configuration

Two development-stage comparisons were performed using Fz-channel EEG from Subject 2.

#### Loss-function comparison

The PhysNet-3DCNN-ED network was evaluated using:

- Mean squared error (MSE).
- Negative Pearson correlation loss (NegPearson).

Both models used 1-second facial-video segments and the same training configuration.

The comparison was used to select MSE for the subsequent experiments.

#### Segment-length comparison

The selected MSE configuration was evaluated using the following input durations:

- 0.5 seconds.
- 1 second.
- 2 seconds.
- 3 seconds.

The 2-second duration was selected for the subsequent population-level experiments based on its observed waveform-level performance in the development participant.

Subject 2 was retained in the final 18-participant cohort. Therefore, the population-level results are not fully independent of the development-stage configuration-selection process.

### 2. Population-level estimation and validation of Fz EEG signals

The selected Video model was evaluated across 18 participants using Fz-channel EEG.

Each participant contributed 40 held-out trials.

The analysis compared the Video model against:

- An original-target shuffled-pairing null model.
- A permuted-target shuffled-pairing evaluation.
- The training-set mean waveform.
- The training-mean constant.
- The zero-output predictor.

The shuffled-pairing video control disrupts the correspondence between facial-video and EEG trials independently within the training and held-out partitions.

The EEG signals are permuted while video trial ordering remains unchanged.

For the original-target scoring condition, the shuffled-pairing predictions are evaluated against the original trial-matched EEG targets.

For the permuted-target scoring condition, the predictions are evaluated against the shuffled EEG targets assigned to the held-out video positions.

These two scoring conditions use different reference arrays and are reported separately.

### 3. Signal-level EEG–EOG coupling

Signal-level EEG–EOG coupling is analyzed independently of the trained Video model and joint regression predictions.

The analysis uses the preprocessed EEG targets and the corresponding horizontal and vertical EOG references.

The hEOG and vEOG signals are band-pass filtered between 4 and 45 Hz.

Broadband signed Pearson correlations are calculated for each trial and aggregated at the participant and population levels.

Magnitude-squared coherence is estimated using Welch's method with:

- `nperseg = 1024`.
- 50% overlap.

Coherence is summarized within the theta, alpha, and beta frequency bands.

These analyses characterize signal-level associations and do not establish physiological coupling, causality, or ocular contamination of the Video model's predictions.

### 4. Comparison of video-based estimation and joint EOG regression

The Video model is compared with joint hEOG/vEOG linear regression across Fz, Pz, and Oz.

Both pipelines use the same participant-specific five-fold GroupKFold partitions and the same original held-out EEG target trials.

For the Video model:

- Separate models are trained for the EEG target channels.
- Input segments are 2 seconds long.
- Held-out segments are non-overlapping.
- Predictions are concatenated chronologically to reconstruct complete 60-second held-out EEG estimates.

For joint EOG regression:

- hEOG and vEOG are used jointly as predictors.
- A separate linear regression model is fitted for each participant, target channel, and fold.
- Standardization parameters are fitted using training trials only.
- Each complete 60-second trial is processed without segmentation.

The comparison includes:

- Held-out Pearson correlations.
- Paired Fisher-z correlation contrasts.
- Magnitude-squared coherence.
- Relative band-power error.

### 5. EOG shuffled-pairing control

The EOG shuffled-pairing control investigates whether the predictive performance of joint hEOG/vEOG regression depends on correct trial-level correspondence between the EOG predictors and EEG target signals.

Unlike matched EOG regression, the control uses EOG signals from a different trial of the same participant.

Training and held-out EOG assignments are independently deranged within their respective cross-validation partitions.

The original EEG target trials retain their original ordering.

The matched EOG regression and shuffled-pairing EOG regression are compared using the same original held-out EEG targets.

The implementation details are described in the following section.

---

## EOG Shuffled-Pairing Control

### Purpose

The matched joint hEOG/vEOG regression produced higher correlations with the held-out preprocessed EEG signals than the Video model.

The EOG shuffled-pairing control investigates whether this predictive performance depends on correct trial-level correspondence between the EOG signals and EEG targets.

The control breaks the original trial pairing without changing the order of the EEG target trials.

### EOG channels and data extraction

The EOG signals are extracted from the DEAP physiological `.dat` arrays.

The peripheral-channel indices are defined in:

`core/config.py`

| Channel | Python array index (zero-based) | One-based position |
|---|---:|---:|
| hEOG | 32 | 33 |
| vEOG | 33 | 34 |

The EEG targets are taken from the released preprocessed DEAP arrays.

### EOG preprocessing

The hEOG and vEOG signals are processed using:

- A fourth-order Butterworth band-pass filter.
- A frequency range of 4–45 Hz.
- Forward-backward zero-phase filtering using `scipy.signal.filtfilt`.
- A sampling frequency of 128 Hz.

The corresponding implementation is located in:

`core/data/peripheral.py`

### Cross-validation and trial pairing

The control uses the same five-fold GroupKFold partitions as the matched EOG regression.

For each participant and target EEG channel:

- 32 trials are used for training in each fold.
- 8 trials are held out in each fold.
- Training and held-out partitions are disjoint.

A separate derangement is generated for the training and held-out partitions.

Each EEG target trial is assigned EOG predictors from a different trial within the same participant and the same CV partition.

The EEG target ordering remains unchanged.

The training regression therefore uses mismatched EOG inputs with the original training EEG targets, and held-out predictions use mismatched EOG inputs with the original held-out EEG targets.

### Derangement and random seeds

The base random seed is:

```python
SEED = 1338
```

For fold index `fold_idx`, the seeds are:

```python
train_seed = SEED + fold_idx

test_seed = SEED + 1000 + fold_idx
```

The implementation generates a permutation and repairs fixed points so that no target trial is assigned its own EOG trial.

One deterministic training derangement and one deterministic testing derangement are generated per fold.

The procedure is implemented in:

`core/experiments/eog_shuffled.py`

### Standardization and regression

A separate `StandardScaler` is fitted for the joint hEOG/vEOG inputs using the training trials.

The EEG target is standardized independently using training-target statistics.

The fitted transformations are applied unchanged to the held-out data.

The regression model is:

```python
sklearn.linear_model.LinearRegression
```

The model uses two predictors, hEOG and vEOG, and is fitted independently for each participant, target channel, and fold.

No neural network is trained for this control.

### Evaluation and saved outputs

The training notebook saves:

- Original held-out EEG targets.
- Shuffled-pairing EOG predictions.
- Original target trial indices.
- Training and testing trial indices.
- Training and testing EOG source-trial indices.
- Training and testing permutations.
- Fold-specific random seeds.
- Regression coefficients and intercepts.
- Training-derived scaler parameters.
- Experiment configuration metadata.

The execution notebook is:

`training/07_eog_shuffled.ipynb`

The analysis notebook is:

`analysis/06_eog_shuffled.ipynb`

The current analysis compares the matched EOG model with the shuffled-pairing model using original-target scoring.

It calculates trial-level waveform metrics, participant-level summaries, population-level estimates, paired contrasts, confidence intervals, sign-flip permutation tests, and Wilcoxon signed-rank tests.

The analysis also includes checks of trial mappings, fixed points, held-out target alignment, and prediction variability.

---

## Reproducibility

The repository includes the participant-selection configuration, cross-validation implementation, experiment runners, and analysis notebooks required to reproduce the principal analyses.

### Participant list

The final analysis includes the following 18 participants:

```python
VALID_SUBJECTS = [
    1, 2, 4, 6, 7, 8, 9, 10,
    12, 13, 15, 16, 17, 18, 19, 20, 21, 22
]
```

The excluded participants are:

```python
EXCLUDED_SUBJECTS = [3, 5, 11, 14]
```

Both lists are defined in:

`core/config.py`

### Cross-validation procedure

Cross-validation is implemented in:

`core/data/cv.py`

The function `get_cv_splits()` generates the five-fold GroupKFold partitions using the following procedure:

```python
X = np.ones(n_points)

y = None

groups = np.arange(n_points)

cv = GroupKFold(n_splits=n_splits)
```

The main experimental configuration is:

```python
get_cv_splits(
    n_points=40,
    n_splits=5
)
```

The resulting partition sizes are:

| Parameter | Value |
|---|---:|
| Trials per participant | 40 |
| Number of folds | 5 |
| Training trials per fold | 32 |
| Held-out trials per fold | 8 |

Each trial is held out exactly once.

The same fold-generation function is used by:

- `core/experiments/pipeline.py`
- `core/experiments/eog_baseline.py`
- `core/experiments/eog_shuffled.py`
- `core/experiments/trivial_baselines.py`

The GroupKFold implementation uses the ordered DEAP experiment indices `0–39`, with `groups = np.arange(40)` and no shuffling.

### Trial ordering and video matching

EEG trials are indexed by DEAP experiment identity.

Facial-video filenames encode presentation-order trial identifiers.

The mapping between these indexing systems is implemented using:

`core/data/mapper.py`

The file `experiment2trial.csv` provides the experiment-to-trial correspondence used to locate the appropriate facial-video file.

The original experiment ordering must be preserved when regenerating the cross-validation partitions and matching the EEG and video trials.

### Seed and shuffled-pairing reproducibility

The main random seed is defined in:

```python
SEED = 1338
```

For the video shuffled-pairing null model and the EOG shuffled-pairing control, fold-specific seeds are derived from the base seed.

For each fold:

```python
train_seed = SEED + fold_idx

test_seed = SEED + 1000 + fold_idx
```

The EOG shuffled-pairing implementation additionally saves the actual training and testing permutations and their corresponding source-trial mappings.

### Code for the main control analyses

The following files contain the principal implementations needed for the reviewer-requested analyses:

| Analysis | Implementation | Training notebook | Analysis notebook |
|---|---|---|---|
| Video shuffled-pairing null | `core/experiments/pipeline.py`, `core/data/segmentation.py` | `06_null_models.ipynb` | `03_null_models.ipynb` |
| Trivial predictors | `core/experiments/trivial_baselines.py` | `06_null_models.ipynb` | `03_null_models.ipynb` |
| Joint hEOG/vEOG regression | `core/experiments/eog_baseline.py` | `05_eog_eeg.ipynb` | `04_eog_eeg.ipynb` |
| Signal-level EEG–EOG coupling | `core/coupling.py`, `core/data/peripheral.py` | `05_eog_eeg.ipynb` | `04_eog_eeg.ipynb` |
| EOG shuffled-pairing control | `core/experiments/eog_shuffled.py` | `07_eog_shuffled.ipynb` | `06_eog_shuffled.ipynb` |

The statistical utilities are implemented primarily in:

- `core/stats.py`
- `analysis/helpers.py`

### Reproducing the principal manuscript tables

The following LaTeX labels identify the main result tables and their corresponding analysis notebooks:

| Manuscript table label | Analysis notebook |
|---|---|
| `tab:null_model_conditions` | `analysis/03_null_models.ipynb` |
| `tab:null_model_contrasts` | `analysis/03_null_models.ipynb` |
| `tab:video_eog_performance` | `analysis/04_eog_eeg.ipynb` |
| `tab:video_eog_spectral` | `analysis/04_eog_eeg.ipynb` |

The corresponding training implementations are identified in the preceding table.

The EOG shuffled-pairing control is analyzed separately in `analysis/06_eog_shuffled.ipynb`.

### Requirements for reproducing the analyses

Reproducing the analyses requires:

1. Access to the DEAP physiological recordings and facial-video data.
2. The `experiment2trial.csv` mapping file.
3. The dependencies specified in `requirements.txt`.
4. The source code and cross-validation implementation in this repository.
5. The corresponding experiment and analysis notebooks.

The DEAP dataset is not redistributed with this repository.

---

## Statistical Analysis

The statistical procedures used in the study are implemented primarily in:

- `core/stats.py`
- `analysis/helpers.py`

### Pearson correlation

Pearson's correlation coefficient quantifies the linear association between an estimated EEG signal and its corresponding recorded, preprocessed EEG signal.

It is undefined for constant predictions.

### Fisher-z aggregation

Trial-level Pearson correlation coefficients are Fisher-z transformed before aggregation.

The aggregation is performed in two stages:

1. The 40 trial-level correlation coefficients are Fisher-z transformed, averaged within each participant, and back-transformed to obtain the participant-level estimate.
2. The 18 participant-level estimates are Fisher-z transformed, averaged across participants, and back-transformed to obtain the population-level estimate.

Paired correlation contrasts are calculated in Fisher-z space.

### RMSE

Root mean square error quantifies amplitude-domain differences between the estimated and reference EEG signals.

RMSE is calculated on the standardized EEG-target scale.

For standardized targets, RMSE is mathematically related to Pearson correlation and is therefore treated as a complementary amplitude-domain measure rather than independent evidence of waveform agreement.

### Spectral metrics

Spectral agreement is evaluated using:

- Welch power spectral density (PSD).
- Magnitude-squared coherence.
- Relative band power (RBP).
- Absolute RBP error.

Coherence is estimated using Welch's method with a segment length of 1,024 samples and 50% overlap.

PSD is estimated using Welch's method with a Hanning window.

Relative band power is calculated as the power in a given frequency band divided by total 4–25 Hz power.

RBP error is the absolute difference between the estimated and reference relative band-power fractions.

### Confidence intervals

Percentile-bootstrap confidence intervals are calculated according to the analysis level.

- Subject 2 development-stage analyses use the 40 held-out trials as the resampling units.
- Population-level analyses use the 18 participants as the resampling units.
- Paired comparisons preserve pairing during resampling.

Population-level confidence intervals are based on 10,000 bootstrap resamples.

### Statistical inference

Two-sided sign-flip permutation tests are used for the principal paired population-level comparisons.

The population-level inferential unit is the participant, rather than the individual trial or cross-validation fold.

The Phipson–Smyth correction is used for Monte Carlo permutation p-values.

Wilcoxon signed-rank tests are used as secondary non-parametric checks where specified.

Holm–Bonferroni correction is applied within the comparison families defined for the relevant analyses.

Development-stage segment-length comparisons use Friedman tests as the primary omnibus procedure, with repeated-measures ANOVA as a secondary analysis.

---

## Design Principles

The codebase follows the methodological principles described in the manuscript.

1. **Training-restricted preprocessing.** Standardization parameters are fitted using training trials only and applied unchanged to held-out trials.

2. **Trial-level validation.** Complete trials are assigned to training or held-out partitions. Temporal windows from the same trial are not distributed across different CV partitions.

3. **Participant-level population inference.** Trials are treated as repeated observations within each participant, while participants constitute the independent units for population-level inference.

4. **Fisher-z correlation aggregation.** Pearson correlation coefficients are Fisher-z transformed before aggregation and correlation-based population inference.

5. **Explicit multiple-comparison correction.** Holm–Bonferroni correction is applied within the relevant comparison families.

6. **Matched evaluation.** The Video and joint EOG regression models use the same participant-specific CV partitions and original held-out EEG targets.

7. **Separate development and population analyses.** Subject 2 informs configuration selection and remains included in the final population cohort. This dependence is acknowledged in the manuscript.

8. **Distinction between predictive agreement and physiological origin.** Agreement with recorded, preprocessed EEG signals is not interpreted as evidence of recovery of isolated cortical activity.

---

### Citation

For the most up-to-date citation information for Face2EEG, including the latest software release, its version-specific Zenodo DOI, and the citation details of the associated manuscript, please refer to the **Citation** section of the README in the [official GitHub repository](https://github.com/alaeimo/face2eeg/).

When using this software in your research, please cite the specific software release you used, along with the associated manuscript, as appropriate. Always refer to the GitHub README for the latest citation details.

---

## License

This project is released under the MIT License.

See the `LICENSE` file for details.

The DEAP dataset is not redistributed with this repository and remains subject to its own End User Licence Agreement.

---

## Acknowledgments

- **DEAP dataset:** Koelstra, S., et al. (2012). *DEAP: A Database for Emotion Analysis Using Physiological Signals*. IEEE Transactions on Affective Computing.
- **PhysNet architecture:** Yu, Z., Li, X., and Zhao, G. (2019). *Remote Photoplethysmograph Signal Measurement from Facial Videos Using Spatio-Temporal Networks*. Proceedings of IJCAI 2019.
- **PhysNet reference implementation:** https://github.com/ZitongYu/PhysNet/tree/master

---

## Contributors

**Mohammad Alaei** — [alaeimo.ir](https://alaeimo.ir)

For questions, bug reports, or collaboration, please open an issue in the repository or contact the corresponding author.