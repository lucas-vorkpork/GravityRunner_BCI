"""
Preprocessor for 1-second epochs. Uses Lucas preprocessing + extract_epochs with epoch_samples=250.
"""
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from .config import EPOCH_SAMPLES


def preprocess_csvs(csv_paths: list) -> tuple[dict[str, np.ndarray], dict]:
    """
    Load CSVs, preprocess (Lucas), extract 1s epochs from markers.
    Returns epochs_dict {"MI": (n,8,250), "rest": (n,8,250), "baseline": ...}, meta.
    """
    from processed_data.preprocess_and_epoch import (
        preprocess_single_session,
        extract_epochs_from_markers,
        SAMPLE_RATE,
    )
    sessions = []
    for p in csv_paths:
        path = Path(p)
        if not path.exists():
            continue
        try:
            sessions.append(preprocess_single_session(path))
        except Exception as e:
            print(f"  [preprocess] Skip {path.name}: {e}")
    if not sessions:
        raise ValueError("No valid sessions loaded")
    epochs, meta = extract_epochs_from_markers(
        sessions,
        epoch_samples=EPOCH_SAMPLES,
        use_marker2_baseline=True,
    )
    def to_arr(lst):
        return np.array(lst, dtype=float) if lst else np.empty((0, 8, EPOCH_SAMPLES))
    return {
        "MI": to_arr(epochs["MI"]),
        "rest": to_arr(epochs["rest"]),
        "baseline": to_arr(epochs.get("baseline") or []),
    }, meta
