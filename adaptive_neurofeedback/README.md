# Adaptive Neurofeedback

Alternates between **neurofeedback** (ball driven by MI detection) and **data collection** (ball follows MI/Rest cues). Retrains on accumulated data and picks the best of FBCSP, EEGNet, ERD, and alpha-power classifiers.

## Run

```bash
python -m adaptive_neurofeedback.run
```

Requires: EEG LSL stream (`EEG_BCI`), pygame, pylsl, and the rest of the GravityRunnerBCI stack.

## Flow

1. **Baseline** (10 s) — marker 2, alpha baseline for first NF
2. **Neurofeedback** — ball moves up with ERD/classifier; green bar shows MI probability. Press ENTER/SPACE to advance.
3. **Data collection** — words flash "MI" or "Rest", ball follows after delay. Markers every 1 s. Collects until balanced epochs.
4. **Train** — preprocess 1 s epochs, train FBCSP, EEGNet, ERD, alpha; pick best by CV accuracy.
5. Repeat from step 2 (NF → collection → train).

## Config

Edit `config.py`:

- `DATA_FOLDER` — where CSVs are saved (default: `data_collection/data/AdaptiveNF`)
- `MIN_EPOCHS_PER_CLASS` — min epochs before training (default: 6)
- **Sensitivity**
  - `EPOCH_WINDOW_SEC` — window length (1.0 = 1 s; 0.5 = faster, noisier)
  - `SENSITIVITY_THRESHOLD` — lower (e.g. 0.45) = easier to trigger MI
  - `PREDICTOR_SMOOTHING_ALPHA` — higher = faster ball response (0.2–0.5)

## Data format

Same as `data_collection_neurofeedback`: `lsl_timestamp`, Ch1–Ch8, marker. Markers: 0=rest, 1=MI, 2=baseline.
