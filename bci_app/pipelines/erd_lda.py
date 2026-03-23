"""
ERD (Event-Related Desynchronization) feature pipeline for MI-BCI.
Band power in mu (8-13 Hz) and beta (13-30 Hz) per channel -> LDA.
Sklearn-compatible; no PyTorch required.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

SAMPLE_RATE = 250
MU_BAND = (8, 13)
BETA_BAND = (13, 30)


def _bandpower(X: np.ndarray, band: tuple, fs: int, order: int = 4) -> np.ndarray:
    """Compute band power (variance) per channel. X: (n_epochs, n_channels, n_times) or (n_channels, n_times)."""
    low, high = band
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    X_f = sosfiltfilt(sos, X, axis=-1)
    return np.var(X_f, axis=-1)


class ERDFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extract mu and beta band power per channel.
    fit(X, y): X (n_epochs, n_channels, n_times)
    transform(X): X (n_epochs, n_channels, n_times) or (n_channels, n_times) -> (n_epochs, n_features) or (n_features,)
    """

    def __init__(self, fs: int = SAMPLE_RATE, bands: tuple = ((MU_BAND, BETA_BAND))):
        self.fs = fs
        self.bands = bands

    def fit(self, X: np.ndarray, y=None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        single = X.ndim == 2
        if single:
            X = X[np.newaxis, ...]
        feats = []
        for band in self.bands:
            bp = _bandpower(X, band, self.fs)
            feats.append(bp)
        out = np.hstack(feats)
        if single:
            return out[0]
        return out


def make_erd_lda(
    fs: int = SAMPLE_RATE,
    bands: tuple = (MU_BAND, BETA_BAND),
) -> "sklearn.pipeline.Pipeline":
    """
    ERD band power (mu + beta per channel) -> StandardScaler -> LDA.
    Expects X shaped (n_epochs, n_channels, n_times).
    """
    extractor = ERDFeatureExtractor(fs=fs, bands=bands)
    return make_pipeline(
        extractor,
        StandardScaler(),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    )
