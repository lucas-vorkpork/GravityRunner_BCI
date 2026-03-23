# Adaptive BCI Architecture

## Run
```bash
python -m bci_app.run
python -m bci_app.run --demo   # No EEG; SPACE for NF & game; train on source
```

## Folder Structure

```
bci_app/
├── __init__.py
├── config.py                 # All params: collection, training, NF, inference, game
├── inference_engine.py       # Sliding-window MI detection
├── game_controller.py        # Gravity Runner with BCI
├── run.py                    # Entry point: collection → train → NF → game
└── pipelines/
    ├── __init__.py
    ├── erd_lda.py            # ERD model (used by adaptive_neurofeedback.trainer)
    └── eegnet_clf.py         # EEGNet model
```

## Flow

1. **Collection** — Ball follows SPACE (hold = MI, release = Rest). Markers written to CSV.
2. **Training** — adaptive_neurofeedback.trainer: FBCSP, ERD, EEGNet, alpha on 0.5s epochs. Best model + dataset (session vs session+source) selected.
3. **NF phase** — Ball responds to model (or SPACE in demo). Adjust threshold. C = collect more, ENTER/G = play.
4. **Game** — Gravity Runner with proportional BCI control (or SPACE in demo).

## Demo Mode (`--demo` or ADAPTIVE_DEMO_MODE=True)

- Collection: fake EEG, ball follows SPACE
- Training: on ADAPTIVE_SOURCE_FOLDER (set it)
- NF & game: SPACE controls ball/character

## Data Flow

```
LSL EEG stream → GameController (pull_sample) → InferenceEngine (add_sample)
                                              → get_mi_detected() / get_smoothed_probability()
                                              → _BCIEEGAdapter (get_proportional_lift)
                                              → GameManager (Player)
```

## Config

- `config.py` — single config: session/source folders, epoch params, NF/game params, inference defaults
