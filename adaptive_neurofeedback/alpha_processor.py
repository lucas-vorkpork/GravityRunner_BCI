"""
Alpha/ERD processor for neurofeedback when no classifier is trained yet.
Based on data_collection_neurofeedback.NeurofeedbackProcessor.
"""
import threading
import numpy as np
from scipy import signal

from .config import SAMPLE_RATE, ALPHA_BAND, FEEDBACK_CHANNEL, ERD_GAIN, SMOOTHING_ALPHA

FEEDBACK_WINDOW_SEC = 1.0


class AlphaProcessor:
    """
    Real-time alpha bandpower (8-12 Hz) from C3 and ERD computation.
    Bar/ball goes UP when power drops (ERD) relative to baseline.
    """
    def __init__(self):
        self.eeg_buffer = []
        self._max_buf = int(SAMPLE_RATE * 3)
        self.baseline_power = None
        self.baseline_multiplier = 1.0  # Tune in-game: higher = less sensitive
        self.smoothed_bar = 0.0
        self.window_samples = int(SAMPLE_RATE * FEEDBACK_WINDOW_SEC)
        self._lock = threading.Lock()

    def set_baseline_multiplier(self, val):
        """Set baseline multiplier (0.3–2.0). Higher = need more power drop for same ERD."""
        self.baseline_multiplier = max(0.2, min(2.5, val))

    def add_sample(self, eeg_array):
        """Add one EEG sample (list/array of 8 channel values)."""
        with self._lock:
            self.eeg_buffer.append(np.array(eeg_array, dtype=float))
            if len(self.eeg_buffer) > self._max_buf:
                self.eeg_buffer.pop(0)

    def _bandpower(self, data, band):
        if data.ndim == 2:
            data = data[FEEDBACK_CHANNEL, :]
        n = len(data)
        if n < 64:
            return 0.0
        nperseg = min(128, n // 2)
        freqs, psd = signal.welch(data, fs=SAMPLE_RATE, nperseg=nperseg)
        mask = (freqs >= band[0]) & (freqs <= band[1])
        if not np.any(mask):
            return 0.0
        return float(np.trapz(psd[mask], freqs[mask]))

    def _current_power(self):
        with self._lock:
            buf = list(self.eeg_buffer)
        if len(buf) < self.window_samples:
            return None
        data = np.array(buf[-self.window_samples:]).T
        return self._bandpower(data, ALPHA_BAND)

    def finalize_baseline(self):
        with self._lock:
            buf = list(self.eeg_buffer)
        if len(buf) < self.window_samples:
            self.baseline_power = 1.0
            return
        data = np.array(buf).T
        self.baseline_power = self._bandpower(data, ALPHA_BAND)
        if self.baseline_power <= 0:
            self.baseline_power = 1.0

    def get_feedback(self):
        """Return 0-1. ERD -> higher value."""
        if self.baseline_power is None or self.baseline_power <= 0:
            return None
        power = self._current_power()
        if power is None:
            return None
        baseline_eff = self.baseline_power * self.baseline_multiplier
        erd = (baseline_eff - power) / baseline_eff if baseline_eff > 0 else 0
        bar_raw = max(0.0, min(1.0, erd * ERD_GAIN))
        self.smoothed_bar = SMOOTHING_ALPHA * bar_raw + (1 - SMOOTHING_ALPHA) * self.smoothed_bar
        return self.smoothed_bar
