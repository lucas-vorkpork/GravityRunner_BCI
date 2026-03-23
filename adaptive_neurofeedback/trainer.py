"""
Train FBCSP, EEGNet, ERD (alpha) classifiers on 1s epochs. Pick best by CV accuracy.
"""
import random
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from .config import EPOCH_SAMPLES, RANDOM_SEED, SAMPLE_RATE


def _make_fbcsp_1s():
    """FBCSP for 1s epochs (8, 250)."""
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.pipeline import make_pipeline
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from scipy.signal import butter, sosfiltfilt
    from mne.decoding import CSP
    MU, BETA = (8, 13), (13, 30)
    class FilterBankCSP(BaseEstimator, TransformerMixin):
        def __init__(self):
            self._csps = []
        def _bandpass(self, X, band):
            sos = butter(4, list(band), btype="bandpass", fs=SAMPLE_RATE, output="sos")
            return sosfiltfilt(sos, X, axis=-1)
        def fit(self, X, y):
            for band in [MU, BETA]:
                Xf = self._bandpass(X, band)
                csp = CSP(n_components=6, reg="ledoit_wolf", log=True, norm_trace=False)
                csp.fit(Xf, y)
                self._csps.append((band, csp))
            return self
        def transform(self, X):
            out = np.hstack([csp.transform(self._bandpass(X, b)) for b, csp in self._csps])
            # Clip inf/nan from log(0) in CSP to avoid LDA failure (real EEG can have zero-variance components)
            return np.nan_to_num(out, posinf=1e10, neginf=-1e10, nan=0.0)
    return make_pipeline(
        FilterBankCSP(),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    )


def _make_erd_1s():
    """ERD (mu+beta band power) for 1s epochs."""
    from bci_app.pipelines.erd_lda import make_erd_lda
    return make_erd_lda()


def _make_eegnet_1s():
    """EEGNet for 1s epochs (chunk_size=250)."""
    from bci_app.pipelines.eegnet_clf import EEGNetClassifier, HAS_TORCH
    if not HAS_TORCH:
        return None
    return EEGNetClassifier(
        chunk_size=EPOCH_SAMPLES,
        epochs=60,
        batch_size=16,
        lr=0.001,
        random_state=RANDOM_SEED,
    )


def _make_alpha_naive():
    """
    Naive alpha-power classifier: C3 alpha band power vs baseline.
    During training we don't have a global baseline, so we use mean alpha per class.
    For inference: lower alpha -> MI. We fit a simple threshold.
    """
    from sklearn.base import BaseEstimator, ClassifierMixin
    from scipy.signal import welch, butter, sosfiltfilt
    ALPHA = (8, 12)
    C3_IDX = 1
    class AlphaClassifier(BaseEstimator, ClassifierMixin):
        def __init__(self):
            self.rest_mean_ = None
            self.mi_mean_ = None
            self.threshold_ = 0.5
        def _bandpower(self, X):
            if X.ndim == 3:
                X = X[:, C3_IDX, :]
            else:
                X = X[C3_IDX:C3_IDX+1, :]
            sos = butter(4, ALPHA, btype="bandpass", fs=SAMPLE_RATE, output="sos")
            Xf = sosfiltfilt(sos, X, axis=-1)
            if Xf.ndim == 1:
                Xf = Xf[np.newaxis, :]
            bp = []
            for i in range(len(Xf)):
                f, p = welch(Xf[i], fs=SAMPLE_RATE, nperseg=min(64, len(Xf[i])//2))
                mask = (f >= ALPHA[0]) & (f <= ALPHA[1])
                bp.append(np.trapz(p[mask], f[mask]) if np.any(mask) else 0)
            return np.array(bp)
        def fit(self, X, y):
            X = np.asarray(X)
            y = np.asarray(y).ravel()
            self.classes_ = np.unique(y)
            bp = self._bandpower(X)
            self.rest_mean_ = np.mean(bp[y == 0])
            self.mi_mean_ = np.mean(bp[y == 1])
            mid = (self.rest_mean_ + self.mi_mean_) / 2
            self.threshold_ = mid
            return self
        def predict_proba(self, X):
            X = np.asarray(X)
            if X.ndim == 2:
                X = X[np.newaxis, ...]
            bp = self._bandpower(X)
            if np.isscalar(bp):
                bp = np.array([bp])
            denom = self.mi_mean_ - self.rest_mean_
            if abs(denom) < 1e-9:
                p_mi = 0.5 * np.ones_like(bp)
            else:
                p_mi = 1 - np.clip((bp - self.rest_mean_) / denom, 0, 1)
            p_mi = np.clip(p_mi, 0, 1)
            return np.column_stack([1 - p_mi, p_mi])
        def predict(self, X):
            return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

        def get_params(self, deep=True):
            return {}

        def set_params(self, **params):
            return self
    return AlphaClassifier()


def _get_model_factories(candidate_names: list[str] | None) -> list[tuple[str, object]]:
    """Map candidate names to (name, factory) pairs. None = use all."""
    registry = {
        "fbcsp": _make_fbcsp_1s,
        "erd": _make_erd_1s,
        "alpha": lambda: _make_alpha_naive(),
        "eegnet": _make_eegnet_1s,
    }
    if candidate_names is None:
        candidate_names = ["fbcsp", "erd", "eegnet", "alpha"]
    out = []
    for name in candidate_names:
        n = name.lower()
        if n in registry:
            out.append((n, registry[n]))
    return out


def train_and_select(
    csv_paths: list,
    on_progress=None,
    model_candidates: list[str] | None = None,
) -> tuple:
    """
    Preprocess, train candidate models. Return (best_model, best_name, best_accuracy).
    model_candidates: list of names ("fbcsp", "erd", "eegnet", "alpha") or None for all.
    """
    from .preprocessor import preprocess_csvs
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    if on_progress:
        on_progress("preprocess", "Preprocessing...")
    epochs_dict, _ = preprocess_csvs(csv_paths)
    mi = epochs_dict["MI"]
    rest = epochs_dict["rest"]
    n_mi, n_rest = len(mi), len(rest)
    if n_mi == 0 or n_rest == 0:
        raise ValueError(f"Need both MI and rest epochs. Got MI={n_mi}, rest={n_rest}")
    X = np.concatenate([rest, mi], axis=0)
    y = np.concatenate([np.zeros(n_rest, dtype=int), np.ones(n_mi, dtype=int)])
    n = len(X)
    n_splits = min(5, n, int(min(np.bincount(y))))
    if n_splits < 2:
        raise ValueError("Too few samples for CV")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    candidates = _get_model_factories(model_candidates)
    best_model, best_name, best_acc = None, "", -1.0
    for name, make_fn in candidates:
        if on_progress:
            on_progress("train", f"Evaluating {name}...")
        try:
            model = make_fn()
            if model is None:
                continue
            scores = cross_val_score(model, X, y, cv=cv, scoring="balanced_accuracy", n_jobs=1)
            acc = float(np.mean(scores))
            if acc > best_acc:
                best_acc = acc
                best_model = model
                best_name = name
            print(f"  [train] {name}: {acc:.3f}")
        except Exception as e:
            print(f"  [train] {name}: failed ({e})")
    if best_model is None:
        raise ValueError("All models failed")
    if on_progress:
        on_progress("train", f"Selected {best_name} ({best_acc:.3f})")
    best_model.fit(X, y)
    return best_model, best_name, best_acc


def train_and_select_best_of(
    session_csv_paths: list,
    source_csv_paths: list | None = None,
    on_progress=None,
    model_candidates: list[str] | None = None,
) -> tuple:
    """
    Train on session only; if source_paths given, also train on session+source.
    Return best (model, name, acc) by CV accuracy.
    model_candidates: list of model names to try, or None for all.
    """
    candidates = []
    if session_csv_paths:
        try:
            m, n, a = train_and_select(
                session_csv_paths,
                on_progress=on_progress,
                model_candidates=model_candidates,
            )
            candidates.append((m, n, a, "session"))
        except Exception as e:
            if on_progress:
                on_progress("train", f"Session-only failed: {e}")
    if source_csv_paths:
        combined = list(dict.fromkeys(session_csv_paths + source_csv_paths))
        if combined:
            try:
                m, n, a = train_and_select(
                    combined,
                    on_progress=on_progress,
                    model_candidates=model_candidates,
                )
                candidates.append((m, n, a, "session+source" if session_csv_paths else "source"))
            except Exception as e:
                if on_progress:
                    on_progress("train", f"Combined/source failed: {e}")
    if not candidates:
        raise ValueError("All training attempts failed")
    best = max(candidates, key=lambda x: x[2])
    if on_progress:
        on_progress("train", f"Best: {best[1]} ({best[2]:.3f}) from {best[3]}")
    return best[0], best[1], best[2]
