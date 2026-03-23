"""
Pipelines for ERD and EEGNet models (used by adaptive_neurofeedback.trainer).
"""
from .erd_lda import make_erd_lda
from .eegnet_clf import make_eegnet_clf, HAS_TORCH

__all__ = ["make_erd_lda", "make_eegnet_clf", "HAS_TORCH"]
