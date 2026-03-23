"""
Unified predictor: alpha (ERD) or trained classifier. Returns 0-1 MI probability.
Online preprocessing matches training pipeline (notch + bandpass) so live EEG
matches the distribution the model was trained on.
"""
import numpy as np
from collections import deque

from .config import EPOCH_SAMPLES, PREDICTOR_SMOOTHING_ALPHA
from .online_preprocess import preprocess_epoch


class AdaptivePredictor:
    """
    Wrapper: use alpha processor (ERD) or trained model.
    add_sample(channel_values), get_mi_prob() -> 0-1.
    """
    def __init__(self, alpha_processor=None, model=None):
        self._alpha = alpha_processor
        self._model = model
        self._buffer = deque(maxlen=EPOCH_SAMPLES)
        self._smoothed = 0.0
        self._alpha_smoothing = PREDICTOR_SMOOTHING_ALPHA

    def set_model(self, model):
        self._model = model
        self._smoothed = 0.5

    def add_sample(self, channel_values):
        if len(channel_values) >= 8:
            self._buffer.append(channel_values[:8])
        if self._alpha:
            self._alpha.add_sample(channel_values)

    def get_mi_prob(self) -> float:
        """Return 0-1. Uses alpha if no model, else model."""
        if self._model is not None and len(self._buffer) >= EPOCH_SAMPLES:
            data = np.array(list(self._buffer), dtype=float).T
            if data.shape == (8, EPOCH_SAMPLES):
                try:
                    data = preprocess_epoch(data)
                    X = data[np.newaxis, ...]
                    p = self._model.predict_proba(X)[0, 1]
                    self._smoothed = self._alpha_smoothing * p + (1 - self._alpha_smoothing) * self._smoothed
                    return float(self._smoothed)
                except Exception:
                    pass
        if self._alpha:
            fb = self._alpha.get_feedback()
            if fb is not None:
                return float(fb)
        return 0.0
