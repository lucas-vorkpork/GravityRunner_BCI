"""
InferenceEngine — real-time MI detection for game phase.
Delegates to AdaptivePredictor for consistency with adaptive_nf (NF phase uses same predictor).
"""
from typing import Any

from adaptive_neurofeedback.predictor import AdaptivePredictor
from .config import ADAPTIVE_EPOCH_SAMPLES, ADAPTIVE_SMOOTHING_ALPHA


class InferenceEngine:
    """
    Adapter: provides add_sample, get_mi_detected, get_smoothed_probability for GameController.
    Uses AdaptivePredictor internally — same code path as adaptive_nf NF phase.
    """
    def __init__(
        self,
        *,
        window_samples: int | None = None,
        confidence_threshold: float = 0.5,
        smoothing_alpha: float | None = None,
        **kwargs,
    ):
        self._window_samples = window_samples if window_samples is not None else ADAPTIVE_EPOCH_SAMPLES
        self._threshold = confidence_threshold
        self._ref_floor = 0.0
        self._last_raw = 0.5  # cached; matches predictor's initial smoothed
        self._predictor = AdaptivePredictor(alpha_processor=None)
        self._predictor._alpha_smoothing = smoothing_alpha if smoothing_alpha is not None else ADAPTIVE_SMOOTHING_ALPHA

    def set_model(
        self,
        model: Any,
        feature_extractor: Any = None,
        scaler: Any | None = None,
    ) -> None:
        self._predictor.set_model(model)
        self._last_raw = 0.5

    def set_threshold(self, threshold: float) -> None:
        self._threshold = threshold

    def set_ref_floor(self, ref_floor: float) -> None:
        """Prob value to treat as 0. Remaps [ref_floor, 1] -> [0, 1] to fix saturation."""
        self._ref_floor = max(0.0, min(0.99, ref_floor))

    def _adjusted_prob(self, raw: float) -> float:
        rf = self._ref_floor
        if rf >= 0.99:
            return max(0.0, min(1.0, raw))
        denom = 1.0 - rf
        if denom < 0.01:
            return max(0.0, min(1.0, raw))
        return max(0.0, min(1.0, (raw - rf) / denom))

    def get_threshold(self) -> float:
        return self._threshold

    def set_window_samples(self, n: int) -> None:
        self._window_samples = n

    def add_sample(self, channel_values: list[float]) -> None:
        self._predictor.add_sample(channel_values)

    def get_mi_detected(self) -> bool:
        self._last_raw = self._predictor.get_mi_prob()
        return self._adjusted_prob(self._last_raw) >= self._threshold

    def get_smoothed_probability(self) -> float:
        """Return adjusted MI probability. Call get_mi_detected() first to update."""
        return self._adjusted_prob(self._last_raw)
