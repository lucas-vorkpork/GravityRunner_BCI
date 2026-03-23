# Gravity Runner BCI

EEG-based motor imagery brain–computer interface for controlling a 2D platform game. Users imagine right-hand movement (motor imagery, MI) to lift a ball or character. The pipeline trains several classifiers (FBCSP, ERD, alpha, EEGNet) and selects the best by cross-validation; **Filter-Bank CSP (FBCSP)** is typically the dominant classifier due to its robustness for MI-BCI.

---

## Table of Contents

- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Technical Architecture](#technical-architecture)
- [Configuration](#configuration)
- [Data](#data)
- [Requirements](#requirements)

---

## Project Structure

```
GravityRunnerBCI/
├── bci_app/                      # Main adaptive BCI application
│   ├── run.py                    # Entry point: collection → train → NF → game
│   ├── config.py                 # Central config (session paths, epoch params, game)
│   ├── inference_engine.py       # Real-time MI detection for game phase
│   ├── game_controller.py        # Gravity Runner wrapper with BCI control
│   ├── ARCHITECTURE.md           # Pipeline overview
│   └── pipelines/
│       ├── erd_lda.py            # ERD band-power → LDA classifier
│       └── eegnet_clf.py         # EEGNet CNN (optional, requires PyTorch)
│
├── adaptive_neurofeedback/       # Neurofeedback & training subsystem
│   ├── run.py                    # Standalone NF flow (NF → collection → train)
│   ├── config.py                 # NF params, sensitivity, ball physics
│   ├── data_collector.py         # LSL EEG + marker collection thread
│   ├── ball_environment.py       # Ball-based NF/collection UI (pygame)
│   ├── trainer.py                # Train FBCSP/ERD/EEGNet/alpha, pick best
│   ├── predictor.py              # Unified MI probability (alpha or model)
│   ├── preprocessor.py           # Epoch extraction from CSV (0.5 s windows)
│   ├── online_preprocess.py      # Real-time preprocessing for inference
│   ├── alpha_processor.py        # Alpha-power ERD feedback
│   └── README.md
│
├── data_collection/             # Standalone data collection scripts
│   ├── data_collection.py        # PsychoPy MI experiment (cued trials)
│   ├── data_collection_neurofeedback.py  # MI + alpha ERD neurofeedback bar
│   └── data/
│       └── README.md             # Data folder placeholder (no EEG stored in repo)
│
├── processed_data/               # Preprocessing & epoching for analysis
│   ├── preprocess_and_epoch.py   # Full Lucas pipeline (notch, bandpass, CAR, ASR, autoreject)
│   └── *.npz                     # Preprocessed epochs (not in repo)
│
├── analysis/                     # Jupyter notebooks for pipeline exploration
│   ├── full_pipeline_*.ipynb     # Per-user pipeline notebooks
│   └── Session7Challenge.ipynb
│
├── ui/
│   ├── main_ui.py                # Gravity Runner game (GameManager)
│   └── assets/
│
├── .gitignore
└── README.md                     # This file
```

---

## How to Run

### Primary Application (Recommended)

Full adaptive flow: data collection → training → neurofeedback → game.

```bash
# With real EEG hardware (LSL stream "EEG_BCI")
python -m bci_app.run

# Demo mode: no EEG required; SPACE controls ball/character. Train on source data only.
python -m bci_app.run --demo
# Or: python -m bci_app.run -d
```

**Demo mode:** Set `ADAPTIVE_SOURCE_FOLDER` in `bci_app/config.py` to a folder with existing CSV files. The app skips EEG, uses SPACE for collection/NF/game, and trains on that source data.

### Standalone Adaptive Neurofeedback

Alternate NF flow (NF → collection → train loop). Requires EEG LSL stream.

```bash
python -m adaptive_neurofeedback.run
```

### Standalone Data Collection

For collecting labeled EEG data without the full BCI pipeline:

| Script | Purpose |
|--------|---------|
| `data_collection/data_collection.py` | PsychoPy cued trials: baseline → MI/Rest with markers. Edit `SESSION_NAME`, `DATA_SAVE_DIR` inside file. |
| `data_collection/data_collection_neurofeedback.py` | Same trial structure + real-time alpha ERD feedback bar during MI trials. |

Run from project root (e.g. `python data_collection/data_collection.py`). Requires EEG stream, marker stream, and PsychoPy.

### Preprocessing & Epoching (Offline)

Preprocess session CSVs and save epoch arrays:

```bash
python processed_data/preprocess_and_epoch.py
```

Edit `SESSIONS` and `DATA_DIR` in the script to target specific sessions. Output: `processed_data/preprocessed_epochs*.npz`.

### Analysis Notebooks

Open Jupyter notebooks in `analysis/` for exploratory analysis (e.g. `full_pipeline_Ethan.ipynb`).

---

## Technical Architecture

### Pipeline Overview

1. **Collection** — Ball follows SPACE (hold = MI, release = Rest). Markers written to CSV via LSL.
2. **Training** — `adaptive_neurofeedback.trainer`: FBCSP, ERD, EEGNet, alpha on 0.5 s epochs. Best model and dataset (session vs session+source) selected by cross-validation.
3. **Neurofeedback** — Ball responds to model (or SPACE in demo). Threshold adjustable. `C` = collect more; `ENTER`/`G` = play.
4. **Game** — Gravity Runner with proportional BCI control (or SPACE in demo).

### Data Flow (Game Phase)

```
LSL EEG stream → GameController (pull_sample) → InferenceEngine (add_sample)
                                              → get_mi_detected() / get_smoothed_probability()
                                              → _BCIEEGAdapter (get_proportional_lift)
                                              → GameManager (Player)
```

### Signal Processing

- **Sample rate:** 250 Hz
- **Epoch window:** 0.5 s (125 samples) for adaptive BCI
- **Online preprocessing (inference):** `adaptive_neurofeedback.online_preprocess.preprocess_epoch` — notch 60 Hz, bandpass 0.5–45 Hz. Matches training pipeline.
- **Offline preprocessing:** `processed_data/preprocess_and_epoch.py` — notch, bandpass, optional CAR, ASR, Autoreject. Supports event-marker and continuous-label schemas.

### Classifier Models

Models are trained on 0.5 s epochs. Best model is chosen by stratified k-fold cross-validation (balanced accuracy).

**FBCSP (Filter-Bank Common Spatial Patterns)** — the dominant classifier for MI-BCI in this pipeline. How it works:

1. **Filter bank** — Bandpass filters split each epoch into μ (8–13 Hz) and β (13–30 Hz) bands, where motor imagery produces Event-Related Desynchronization (power decrease).
2. **CSP** — For each band, Common Spatial Pattern analysis finds spatial filters that maximize variance between MI vs. rest. Typically 6 components per band; log-variance of filtered signals yields discriminative features.
3. **LDA** — Linear Discriminant Analysis classifies the concatenated CSP features.

FBCSP outperforms single-band CSP by capturing both μ and β rhythms and is robust to inter-session variability.

| Model | Description | Dependencies |
|-------|-------------|---------------|
| **FBCSP** | Filter-bank CSP (μ 8–13 Hz, β 13–30 Hz) → LDA | mne, scikit-learn |
| **ERD** | Mu + beta band power per channel → LDA | scipy, scikit-learn |
| **alpha** | C3 alpha power vs rest; simple threshold | scipy, scikit-learn |
| **EEGNet** | Compact CNN for EEG | PyTorch (optional) |

### Inference Engine

- **InferenceEngine** wraps `AdaptivePredictor` for the game.
- Sliding window: 125 samples; exponential smoothing for probability output.
- **Proportional control:** `get_proportional_lift()` maps probability to symmetric up/down (`+1` / `-1`) based on threshold.

### Data Formats

- **CSV schema (collection):** `lsl_timestamp`, `Ch1`–`Ch8`, `marker`
- **Markers:** `0` = Rest, `1` = MI, `2` = Baseline
- **Alternative schema:** `Timestamp`, `Label` (continuous-label mode supported by `preprocess_and_epoch.py`)

---

## Configuration

### `bci_app/config.py`

| Parameter | Description |
|-----------|-------------|
| `ADAPTIVE_SESSION_FOLDER` | Where to save session CSVs |
| `ADAPTIVE_SOURCE_FOLDER` | Optional: existing data for training (e.g. demo, transfer) |
| `ADAPTIVE_SKIP_COLLECTION_IF_SOURCE` | Skip collection if source has CSVs |
| `ADAPTIVE_DEMO_MODE` | `True` = SPACE control, no EEG |
| `ADAPTIVE_EPOCH_WINDOW_SEC` | Epoch length in seconds (0.5) |
| `ADAPTIVE_MIN_EPOCHS_PER_CLASS` | Min epochs per class before training |
| `ADAPTIVE_MODEL_CANDIDATES` | Models to try: `["fbcsp", "erd", "alpha"]` (add `"eegnet"` if PyTorch available) |
| `GAME_SPEED_INITIAL`, `OBSTACLE_FREQUENCY_*` | Game difficulty params |

### `adaptive_neurofeedback/config.py`

- `DATA_FOLDER`, `EPOCH_WINDOW_SEC`, `MIN_EPOCHS_PER_CLASS`
- `SENSITIVITY_THRESHOLD`, `PREDICTOR_SMOOTHING_ALPHA`
- `ALPHA_BAND`, `FEEDBACK_CHANNEL`, `ERD_GAIN`

---

## Data

EEG session data and preprocessed outputs are **not** stored in the repo (for privacy).

| Path | Contents |
|------|----------|
| `data_collection/data/` | Session CSV files (created on first run) |
| `processed_data/*.npz` | Preprocessed epochs |

Set `ADAPTIVE_SESSION_FOLDER` and `ADAPTIVE_SOURCE_FOLDER` in `bci_app/config.py` for your data paths.

---

## Requirements

- **Python:** 3.10+
- **Core:** `pygame`, `pylsl`, `numpy`, `scipy`, `scikit-learn`, `pandas`
- **Optional:** `PyTorch` (EEGNet), `mne`, `meegkit`, `autoreject`, `psychopy` (standalone collection)
- **Hardware:** EEG device streaming via Lab Streaming Layer (LSL) with stream name `EEG_BCI` (or type `EEG`). 8 channels.
