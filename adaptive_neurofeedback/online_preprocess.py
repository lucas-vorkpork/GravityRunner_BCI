"""
Online preprocessing for real-time inference.
Matches processed_data/preprocess_and_epoch: notch 60 Hz + bandpass 0.5-45 Hz.
Apply before feeding epochs to the trained model so live EEG matches training distribution.
"""
import numpy as np
from scipy import signal

SAMPLE_RATE = 250
NOTCH_FREQ = 60.0
NOTCH_Q = 30
BANDPASS_LOW = 0.5
BANDPASS_HIGH = 45.0


def preprocess_epoch(data: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """
    Notch 60 Hz + bandpass 0.5-45 Hz.
    data: (n_channels, n_samples) e.g. (8, 125)
    Returns preprocessed array of same shape.
    """
    out = np.asarray(data, dtype=float)
    b_notch, a_notch = signal.iirnotch(NOTCH_FREQ, NOTCH_Q, sample_rate)
    out = signal.filtfilt(b_notch, a_notch, out, axis=1)
    sos = signal.butter(4, [BANDPASS_LOW, BANDPASS_HIGH], btype="band", fs=sample_rate, output="sos")
    out = signal.sosfiltfilt(sos, out, axis=1)
    return out
