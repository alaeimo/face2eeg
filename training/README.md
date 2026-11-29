# `training/README.md`

# `training/` — Model training and experiment notebooks

This folder contains seven Jupyter notebooks that execute the model-training and regression experiments used in the paper. They are thin drivers: all reusable implementation logic lives in `face2eeg.core`. A notebook's job is to:

1. Set up `sys.path` and `DATA_ROOT`.
2. Select the appropriate experiment directory and hyperparameters.
3. Call the appropriate runner from `face2eeg.core.experiments`.
4. Save the returned results as `.pkl` files and skip compatible work that has already been completed.

Because of point 4, the notebooks support reproducible execution and recovery after interruption. Existing results are checked before being reused. In particular, the EOG shuffled-pairing notebook verifies the existing result configuration and refuses to overwrite an incompatible result.

The first six notebooks cover video-model training, matched EOG regression, and video null-model experiments. The seventh notebook implements the shuffled-trial EOG regression control, which uses linear regression rather than a neural network.

---

## Table of contents

- [Common setup](#common-setup)
- [Notebook reference](#notebook-reference)
- [Output layout](#output-layout)
- [Relationship to the paper](#relationship-to-the-paper)
- [Recommended execution order](#recommended-execution-order)
- [Design conventions](#design-conventions)

---

## Common setup

The notebooks use a common structure for environment detection, project paths, imports, reproducibility settings, and output-directory creation.

**1. Environment detection**

```python
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
```

If running on Colab, Drive is mounted and `pims` is installed where required. Local runs skip both steps.

**2. Project paths**

```python
SOURCE_ROOT = r'D:\Thesis\Codes\Source'
DATA_ROOT   = r'D:\Thesis\Codes\Data'
```

A `FileNotFoundError` is raised if `SOURCE_ROOT/face2eeg` is missing, which catches almost every deployment mistake before training starts.

**3. Reproducibility**

The main random seed is imported from `face2eeg.core.config`:

```python
SEED = 1338
```

The neural-network notebooks use NumPy and PyTorch random seeds where applicable.

The EOG shuffled-pairing experiment uses explicit fold-specific seeds with `np.random.default_rng()` to generate reproducible trial derangements.

**4. Directory creation**

Each notebook defines its own `RESULTS_DIR` and, where applicable, `MODELS_DIR` under:

`DATA_ROOT/Experiments/Cross-Validation/<Experiment>/`

Directories are created using:

```python
os.makedirs(RESULTS_DIR, exist_ok=True)
```

Every notebook ends with a status or output-verification step that checks whether the expected result files exist and, where implemented, whether they match the current experiment configuration.

---

## Notebook reference

### `01_loss_function.ipynb` — MSE vs Neg-Pearson

**Question.** Does the loss function change prediction quality?

**Scope.**

| Item | Value |
|---|---|
| Subject | 2 |
| Channel | Fz |
| Time window | 1 s |
| CV | 5-fold GroupKFold over 40 trials |
| Overlap | Train 0 %, Test 0 % |
| Epochs | 20 |
| Batch size | 16 |
| Optimizer | Adam (lr = 1e-4, wd = 1e-5) |
| LR schedule | StepLR, γ = 0.1 every 10 epochs |

**Runs.** Two identical PhysNet-3DCNN-ED instances, differing only in the loss:

- MSE → `exp_start = 131`
- Neg-Pearson → `exp_start = 136`

**Output.**

`Loss-Functions/Results/sub02_chFz_MSE.pkl` and

`Loss-Functions/Results/sub02_chFz_NegPearson.pkl`.

**Paper.** Section 4.3, Tables 2–4, Figures 7–9.

---

### `02_segment_lengths.ipynb` — Segment-length scan

**Question.** How does the temporal input length *T* affect waveform estimation and spectral fidelity?

**Scope.**

| Item | Value |
|---|---|
| Subject | 2 |
| Channel | Fz |
| Time windows | T ∈ {0.5, 1, 2, 3} s |
| Loss | MSE (fixed) |
| CV | 5-fold GroupKFold over 40 trials |
| Overlap | Train 0 %, Test 0 % |
| Epochs | 20 |
| Optimizer | Adam (lr = 1e-4, wd = 1e-5) |
| LR schedule | StepLR, γ = 0.1 every 10 epochs |

**Runs.**

| Variant | T (s) | exp_start | Note |
|---|---:|---:|---|
| `tw0.5` | 0.5 | 141 | |
| `tw1` | 1.0 | (skipped) | Reuses the MSE run from `01_loss_function` |
| `tw2` | 2.0 | 151 | |
| `tw3` | 3.0 | 156 | |

**Output.**

`Segment-Lengths/Results/sub02_chFz_tw{0.5,1,2,3}.pkl`.

**Paper.** Section 4.4, Tables 5–6, Figures 10–11.

---

### `03_between_participant_variability.ipynb` — One model per subject

**Question.** How does prediction quality vary across participants under identical within-participant conditions?

**Scope.**

| Item | Value |
|---|---|
| Subjects | `VALID_SUBJECTS` (n = 18) |
| Channel | Fz |
| Time window | 2 s (selected from `02_segment_lengths`) |
| Loss | MSE |
| CV | 5-fold GroupKFold over 40 trials |
| Overlap | Train 50 %, Test 0 % |
| Epochs | 10 |
| Optimizer | Adam (lr = 1e-4, wd = 1e-5) |
| LR schedule | StepLR, γ = 0.1 every 5 epochs |

`exp_start` is assigned per subject as `200 + 10·index` to avoid checkpoint collisions.

**Output.**

`Between-Participant-Variability/Results/sub{XX}_chFz.pkl`.

**Notes.** The notebook calls `clear_video_cache()` and `clear_signals_cache()` between subjects to keep RAM bounded, and frees the CUDA cache after each subject.

**Paper.** Section 4.5, Table 7, Figure 12.

---

### `04_channel_specificity.ipynb` — Posterior channels (Pz, Oz)

**Question.** Is the model's performance spatially specific to the frontal channel (Fz), or does it generalize to posterior sites?

**Scope.**

| Item | Value |
|---|---|
| Subjects | `VALID_SUBJECTS` (n = 18) |
| Channels | Pz, Oz (Fz is the reference from experiment 3) |
| Time window | 2 s |
| Loss | MSE |
| CV | 5-fold GroupKFold over 40 trials |
| Overlap | Train 50 %, Test 0 % |
| Epochs | 10 |
| Optimizer | Adam (lr = 1e-4, wd = 1e-5) |
| LR schedule | StepLR, γ = 0.1 every 5 epochs |

`exp_start` is set per channel:

- Pz → 300
- Oz → 400

**Output.**

`Channel-Specificity/Results/sub{XX}_ch{Pz,Oz}.pkl`.

**Notes.** Directly extends the primary Fz video-model evaluation to posterior EEG targets and supports the comparison of Video-model performance across the three target channels.

**Paper.** Section 4.5 and the channel-specificity analysis.

---

### `05_eog_eeg.ipynb` — EOG → EEG linear regression baseline

**Question.** How much of the reported performance can a plain linear regression from horizontal and vertical EOG explain?

**Scope.**

| Item | Value |
|---|---|
| Subjects | `VALID_SUBJECTS` (n = 18) |
| Channels | Fz, Pz, Oz |
| References | hEOG, vEOG |
| CV | 5-fold GroupKFold over 40 trials |
| Regression | Joint per-sample linear regression |
| Preprocessing | 4–45 Hz band-pass on EOG, per-fold z-scoring using training statistics |

**Model.** Per-sample linear regression:

```text
EEG(t) ≈ β0 + β1 · hEOG(t) + β2 · vEOG(t)
```

**Output.**

`EOG-Regression/Results/sub{XX}_ch{CH}.pkl` and

`EOG-Regression/Results/EOG2EEG_summary.json`.

**Notes.** No GPU is required. The pickle schema matches `run_kfold_pipeline`, so the same loader (`load_experiment_result`) can read it. The filename pattern is identical to the video model; the runner must be pointed at its own `RESULTS_DIR`.

The EOG inputs are taken from the DEAP preprocessed Python arrays and band-pass filtered between 4 and 45 Hz using a fourth-order Butterworth filter with forward-backward zero-phase filtering.

The hEOG and vEOG signals are jointly standardized using training-fold statistics, and the fitted transformations are applied unchanged to the held-out trials.

**Paper.** Section 4.5 and the comparison of video-based estimation with joint EOG regression.

---

### `06_null_models.ipynb` — Trivial and shuffled null models

**Question.** What does the same pipeline give when video and EEG are unrelated? What is the floor for RMSE and correlation?

**Scope.**

| Item | Value |
|---|---|
| Subjects | `VALID_SUBJECTS` (n = 18) |
| Channel | Fz |
| Time window | 2 s |
| CV | 5-fold GroupKFold over 40 trials |
| Overlap | Train 50 %, Test 0 % (shuffled model) |
| Epochs | 10 (shuffled model only) |
| Optimizer | Adam (lr = 1e-4, wd = 1e-5) |
| LR schedule | StepLR, γ = 0.1 every 5 epochs |
| Shuffle seed | `SHUFFLE_SEED = SEED` (= 1338) |

**Part 1 — Trivial baselines (no training).**

Under the same CV splits, three predictors are computed on the test folds:

| Predictor | Definition |
|---|---|
| `const_zero` | Zero everywhere |
| `const_train_mean` | Training-set scalar mean |
| `mean_waveform` | Training-set mean waveform |

Only the EEG signal is loaded; no video decoding is required.

**Part 2 — Shuffled pairing.**

Trains the full video pipeline with video and EEG paired across different trials of the same subject.

Everything else—the network, loss, optimizer, epochs, folds, overlap, and evaluation targets—follows the corresponding video-model configuration.

The training and held-out EEG trial permutations are generated independently. The permutation is fixed-point-free so that no video trial is paired with its corresponding EEG trial.

**Output.**

- `Null-Models/Trivial/Results/sub{XX}_chFz.pkl`
- `Null-Models/Shuffled/Results/sub{XX}_chFz.pkl`

**Paper.** Section 4.5 and the discussion of the null-model reference points in response to Reviewer 2, Comment 2.

---

### `07_eog_shuffled.ipynb` — Shuffled-trial EOG → EEG regression control

**Question.** Does the high predictive performance of joint hEOG/vEOG regression depend on correct trial-level correspondence between the EOG predictors and the EEG target?

This experiment deliberately breaks the original trial-level correspondence between joint horizontal and vertical EOG signals and their EEG targets, while preserving the original EEG target ordering.

Unlike the matched EOG regression in experiment 5, the shuffled-pairing model uses EOG signals from a different trial of the same participant to predict each EEG target trial.

**Scope.**

| Item | Value |
|---|---|
| Subjects | `VALID_SUBJECTS` (n = 18) |
| Channels | Fz, Pz, Oz |
| Trials | 40 per participant |
| Trial duration | 60 s |
| Sampling frequency | 128 Hz |
| CV | 5-fold GroupKFold over 40 trials |
| Training trials | 32 per fold |
| Held-out trials | 8 per fold |
| EOG predictors | hEOG, vEOG |
| Regression | scikit-learn `LinearRegression` |
| EOG filtering | 4–45 Hz, fourth-order Butterworth, forward-backward zero-phase filtering |
| Standardization | `StandardScaler`, fitted on training trials only |
| Base random seed | `SHUFFLE_SEED = SEED` (= 1338) |
| GPU | Not required |

The full experiment runs 18 participants × 3 EEG channels, producing 54 participant-channel result files and 270 fold-specific regression fits.

**Model.**

The regression model is identical in form to the matched EOG baseline:

```text
EEG(t) ≈ β0 + β1 · hEOG(t) + β2 · vEOG(t)
```

The difference is the trial-level correspondence between the predictors and the target.

**Shuffled-pairing procedure.**

For each participant, EEG channel, and CV fold:

1. The 40 trials are divided into 32 training trials and 8 held-out trials using the same GroupKFold procedure as the other experiments.
2. A random derangement is generated independently for the training partition.
3. The original EEG training targets are paired with hEOG/vEOG signals from different training trials.
4. A separate random derangement is generated for the held-out partition.
5. The original held-out EEG targets are predicted using hEOG/vEOG signals from different held-out trials.
6. A separate linear regression model is fitted for each fold.
7. The held-out predictions, original EEG targets, EOG source-trial mappings, random permutations, and regression parameters are saved.

The EOG source trials always belong to the same CV partition as their corresponding EEG targets. Training EOG signals are not taken from held-out trials, and held-out EOG signals are not taken from training trials.

No fixed points are allowed: the EOG source trial must differ from its corresponding EEG target trial.

Training and testing derangements are generated independently.

**Random-seed scheme.**

The base seed is imported from:

```python
from face2eeg.core.config import SEED
```

with:

```python
SEED = 1338
```

For fold index `fold_idx`, the seeds are:

```python
train_seed = SEED + fold_idx

test_seed = SEED + 1000 + fold_idx
```

This provides reproducible training and held-out EOG assignments.

The implementation generates one deterministic derangement for each training and held-out partition in every fold. It does not average predictions over repeated random derangements.

**Standardization.**

The hEOG and vEOG predictors are jointly standardized using a `StandardScaler` fitted on all samples from the training EOG trials.

The EEG target is standardized separately using training EEG trials.

The fitted transformations are then applied unchanged to the corresponding held-out EOG signals and EEG targets.

**Model execution.**

The main implementation is:

`core/experiments/eog_shuffled.py`

The notebook imports and executes:

```python
from face2eeg.core.experiments import run_shuffled_eog_regression
```

The default full experiment configuration is:

```python
SMOKE_TEST = False

SUBJECTS = list(VALID_SUBJECTS)

CHANNELS = ['Fz', 'Pz', 'Oz']

N_POINTS = 40

N_SPLITS = 5

REFERENCES = ('heog', 'veog')

FILTER_BAND = (4.0, 45.0)

SHUFFLE_SEED = int(SEED)
```

Setting `SMOKE_TEST = True` restricts execution to Subject 2 and the Oz channel, saving results in a separate smoke-test directory.

**Output.**

```text
EOG-Shuffled/
│
└── Results/
    ├── sub01_chFz.pkl
    ├── sub01_chPz.pkl
    ├── sub01_chOz.pkl
    ├── ...
    ├── sub22_chFz.pkl
    ├── sub22_chPz.pkl
    ├── sub22_chOz.pkl
    └── EOG_Shuffled_summary.json
```

The result pickle contains, for every fold:

- `y_test`: Original held-out EEG target signals after training-derived standardization.
- `y_pred`: Predictions from the shuffled-pairing EOG regression.
- `trials`: Original held-out EEG target trial indices.
- `train_trials` and `test_trials`: Original CV partition indices.
- `train_eog_source_trials` and `test_eog_source_trials`: EOG source-trial assignments.
- `train_permutation` and `test_permutation`: Local derangement indices.
- `train_seed` and `test_seed`: Fold-specific random seeds.
- `model_coef` and `model_intercept`: Fitted regression parameters.
- `scaler_X_mean`, `scaler_X_scale`, `scaler_y_mean`, and `scaler_y_scale`: Training-derived standardization parameters.

The runner does not calculate evaluation metrics. It saves predictions and pairing information for subsequent statistical analysis.

**Existing-result validation.**

Before execution, the notebook checks whether a result file already exists.

Compatible results are skipped. Existing files that do not match the expected experiment configuration are not silently overwritten; the notebook raises an error and requires deliberate removal or selection of a different output directory.

The notebook also verifies the completeness of the generated results and checks the fold structure, partition sizes, mappings, random seeds, prediction shapes, and absence of fixed points.

**Analysis.**

The corresponding analysis notebook is:

`analysis/06_eog_shuffled.ipynb`

It loads the matched EOG regression results from `EOG-Regression/Results/` and the shuffled-pairing predictions from `EOG-Shuffled/Results/`.

It verifies:

- Participant and channel identity.
- Fold correspondence.
- Training and held-out partition separation.
- EOG source-trial mappings.
- Absence of fixed points.
- Original EEG target-trial alignment.
- Equality of the matched and shuffled held-out EEG target arrays.
- Numerical validity and prediction variability.

The primary comparison is between:

1. Matched joint EOG regression.
2. Shuffled-pairing EOG regression evaluated against the original held-out EEG targets.

Trial-level correlations and RMSE are calculated for each condition. Participant-level effects are then aggregated across the 18 participants using the population-level statistical procedures.

The analysis exports pairing-quality-control tables, prediction-variability summaries, participant-level performance tables, within-participant paired comparisons, and population-level condition and contrast tables.

It also generates a population-level figure comparing the matched and shuffled EOG regression models across Fz, Pz, and Oz.

**Output directories.**

- Training predictions: `EOG-Shuffled/Results/`
- Analysis tables: `EOG-Shuffled/Analysis-Tables/`
- Analysis figures: `EOG-Shuffled/Analysis-Figures/`

**Paper.** Results and Discussion sections addressing the shuffled-pairing control for joint EOG regression and its role in assessing trial-level predictive correspondence.

---

## Output layout

```text
DATA_ROOT/
└── Experiments/
    └── Cross-Validation/
        ├── Loss-Functions/
        │   ├── Results/
        │   │   sub02_chFz_MSE.pkl
        │   │   sub02_chFz_NegPearson.pkl
        │   └── Models/
        │       model-E131_sub2_chFz_tw1_fold{k}.pt ...
        │
        ├── Segment-Lengths/
        │   ├── Results/
        │   │   sub02_chFz_tw0.5.pkl
        │   │   sub02_chFz_tw2.pkl
        │   │   sub02_chFz_tw3.pkl
        │   └── Models/
        │       model-E{141,151,156}_sub2_chFz_tw{T}_fold{k}.pt ...
        │
        ├── Between-Participant-Variability/
        │   ├── Results/
        │   │   sub{01..22}_chFz.pkl
        │   └── Models/
        │       model-E{200,210,..}_sub{XX}_chFz_tw2_fold{k}.pt ...
        │
        ├── Channel-Specificity/
        │   ├── Results/
        │   │   sub{XX}_chPz.pkl
        │   │   sub{XX}_chOz.pkl
        │   └── Models/
        │       model-E{300,400}_sub{XX}_ch{CH}_tw2_fold{k}.pt ...
        │
        ├── EOG-Regression/
        │   └── Results/
        │       sub{XX}_ch{CH}.pkl
        │       EOG2EEG_summary.json
        │
        ├── EOG-Shuffled/
        │   └── Results/
        │       sub{XX}_ch{Fz,Pz,Oz}.pkl
        │       EOG_Shuffled_summary.json
        │
        └── Null-Models/
            ├── Shuffled/
            │   ├── Results/
            │   │   sub{XX}_chFz.pkl
            │   └── Models/
            │       model-E5{XX}_sub{XX}_chFz_tw2_fold{k}.pt ...
            │
            └── Trivial/
                └── Results/
                    sub{XX}_chFz.pkl
```

Every experiment result pickle follows the common top-level structure and can be loaded through:

`face2eeg.core.results.load_experiment_result`.

The trivial baselines store multiple predictions in each fold and are read by specifying the appropriate `pred_key`.

The shuffled EOG results store predictions under `y_pred` and retain the original EEG target-trial ordering, together with the corresponding EOG source-trial mappings.

---

## Relationship to the paper

| Notebook | Paper section / analysis |
|---|---|
| `01_loss_function` | 4.3 (Tables 2–4, Figs. 7–9) |
| `02_segment_lengths` | 4.4 (Tables 5–6, Figs. 10–11) |
| `03_between_participant_variability` | 4.5 (Table 7, Fig. 12) |
| `04_channel_specificity` | Channel-specificity analysis and posterior-channel comparisons |
| `05_eog_eeg` | Matched joint EOG regression, signal-level EEG–EOG coupling, and Video-versus-EOG comparison |
| `06_null_models` | Video shuffled-pairing null model and trivial predictors |
| `07_eog_shuffled` | EOG mismatched-trial control and comparison with matched joint EOG regression |

The corresponding figures and statistical summaries are generated by the analysis notebooks in `face2eeg/analysis/`, not by the training notebooks.

In particular, the EOG mismatched-trial control is analyzed separately by:

`analysis/06_eog_shuffled.ipynb`.

---

## Recommended execution order

If you are running the whole project from scratch:

1. `05_eog_eeg` — no GPU; produces the matched EOG regression baseline.
2. `07_eog_shuffled` — no GPU; produces the shuffled-pairing EOG regression control.
3. `06_null_models` — Part 1 (trivial predictors) is GPU-free; Part 2 (shuffled video model) needs GPU.
4. `01_loss_function` — single subject, fast sanity check.
5. `02_segment_lengths` — single subject, four segment-length conditions.
6. `03_between_participant_variability` — main experiment, 18 subjects.
7. `04_channel_specificity` — 18 subjects × 2 posterior channels.

The matched EOG regression should be available before running the corresponding EOG shuffled-pairing analysis, because the latter compares the matched and mismatched EOG predictions.

Notebooks 1–4 are development and video-model experiments. Running them first, or using the saved results from a previous execution, helps confirm that the environment, data paths, and checkpoints are correctly configured before launching longer GPU-intensive experiments.

The EOG regression notebooks (`05` and `07`) and the trivial-baseline part of `06` can be executed on a CPU.

If a run is interrupted, re-execute the notebook cells. Existing compatible result files are checked before execution, and completed experiments can be skipped.

For the shuffled EOG control, incompatible existing result files must be deliberately removed or assigned a separate output directory before a new configuration is executed.

---

## Design conventions

| Rule | Why |
|---|---|
| Notebooks are drivers, not logic | All reusable experiment behavior lives in `face2eeg.core.experiments` |
| Existing results are checked before reuse | Prevents accidental replacement or reuse of incompatible outputs |
| Hyperparameters match across video-model notebooks | Maintains consistency of the selected 2-second, MSE, 10-epoch population-level configuration |
| Exp starts are unique per run | Prevents checkpoint collisions across experiments |
| RAM is cleared between subjects | `clear_video_cache()` + `clear_signals_cache()` |
| CUDA cache is cleared after each run | `torch.cuda.empty_cache()` |
| `pred_key` distinguishes baselines | Trivial predictions coexist in one pickle with the main result structure |
| Model files are overwritten per epoch | Only the last epoch is kept on disk; the loss history is stored in the result |
| Matched and shuffled EOG use common CV partitions | Ensures that trial-level EOG comparisons use corresponding training and held-out partitions |
| EOG derangements are fixed-point-free | Ensures that an EEG target is never paired with its own trial's EOG signals in the shuffled condition |
| Training and testing EOG derangements are independent | Prevents the training permutation from determining the held-out EOG assignments |
| EOG source-trial mappings are stored | Allows independent verification of the shuffled-pairing procedure |
| Fold-specific random seeds are stored | Supports reproducibility of the training and held-out derangements |

---

## Related documentation

- [`../README.md`](../README.md) — project overview
- [`../core/experiments/README.md`](../core/experiments/README.md) — the experiment runners these notebooks call
- [`../core/models/README.md`](../core/models/README.md) — PhysNet-3DCNN-ED and losses
- [`../core/training.py`](../core/training.py) — training loop and checkpoint format
- [`../core/results.py`](../core/results.py) — `ExperimentResult` container and loaders
- [`../analysis/README.md`](../analysis/README.md) — notebooks that consume the saved results
