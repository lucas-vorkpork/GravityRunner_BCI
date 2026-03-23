"""
GameController — Phase 3: game mode using same MI detection as Phase 2.
Wraps existing GameManager; replaces spacebar with InferenceEngine.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

from .config import (
    GAME_SPEED_INITIAL,
    GAME_SPEED_INCREMENT,
    OBSTACLE_FREQUENCY_INITIAL,
    OBSTACLE_FREQUENCY_MIN,
)


class GameController:
    """
    Runs Gravity Runner with BCI control. Injects InferenceEngine into game loop.
    """
    def __init__(
        self,
        inference_engine: "InferenceEngine",
        force_keyboard: bool = False,
        use_proportional: bool = False,
    ):
        self._inf = inference_engine
        self._force_keyboard = force_keyboard
        self._use_proportional = use_proportional
        self._running = False
        self._game_manager = None

    def start(self) -> None:
        """Start game with BCI control (blocking)."""
        sys.path.insert(0, str(PROJECT_ROOT))
        from ui.main_ui import GameManager
        from pylsl import resolve_byprop, StreamInlet

        eeg_streams = resolve_byprop("name", "EEG_BCI", timeout=2)
        if not eeg_streams:
            eeg_streams = resolve_byprop("type", "EEG", timeout=2)
        inlet = StreamInlet(eeg_streams[0], max_buflen=360) if eeg_streams else None
        keyboard_fallback = self._force_keyboard or (inlet is None)

        game_params = {
            "game_speed_initial": GAME_SPEED_INITIAL,
            "game_speed_increment": GAME_SPEED_INCREMENT,
            "obstacle_frequency_initial": OBSTACLE_FREQUENCY_INITIAL,
            "obstacle_frequency_min": OBSTACLE_FREQUENCY_MIN,
        }
        self._game_manager = GameManager(game_params=game_params)
        self._game_manager.eeg_interface = _BCIEEGAdapter(
            self._inf,
            use_keyboard_fallback=keyboard_fallback,
            use_proportional=self._use_proportional,
        )
        self._running = True

        clock = self._game_manager.clock
        while self._running:
            self._game_manager.handle_events()
            if inlet:
                chunk, _ = inlet.pull_chunk(max_samples=120, timeout=0.0)
                for sample in chunk:
                    if len(sample) >= 8:
                        self._inf.add_sample(sample[:8])
            self._game_manager.update()
            self._game_manager.draw()
            clock.tick(60)

    def stop(self) -> None:
        self._running = False


class _BCIEEGAdapter:
    """Adapter: provides in_air or proportional lift from InferenceEngine for GameManager."""
    def __init__(
        self,
        inference_engine: "InferenceEngine",
        use_keyboard_fallback: bool = False,
        use_proportional: bool = False,
    ):
        self._inf = inference_engine
        self._keyboard_fallback = use_keyboard_fallback
        self._use_proportional = use_proportional

    def get_gravity_state(self) -> bool | None:
        """Return True = in_air, False = on ground. None = use keyboard or proportional."""
        if self._keyboard_fallback:
            return None
        if self._use_proportional:
            return None  # GameManager will use get_proportional_lift instead
        return self._inf.get_mi_detected()

    def get_proportional_lift(self) -> float | None:
        """
        Symmetric proportional control: +1 = full up, -1 = full down, 0 = neutral.
        Same mapping as adaptive_nf ball_environment (up/down symmetric).
        None = use keyboard fallback.
        """
        if self._keyboard_fallback:
            return None
        if not self._use_proportional:
            return None
        self._inf.get_mi_detected()  # update smoothed probability
        prob = self._inf.get_smoothed_probability()
        th = self._inf.get_threshold()
        if th >= 1.0:
            return 1.0 if prob > 0.5 else (-1.0 if prob < 0.5 else 0.0)
        if th <= 0.0:
            return 0.0
        if prob > th:
            return (prob - th) / (1.0 - th)
        if prob < th:
            return -(th - prob) / th
        return 0.0
