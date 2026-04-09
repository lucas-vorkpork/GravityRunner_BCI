"""
Multi-launch UI for Adaptive BCI programs.

Run:
  python -m bci_app.run_multiple_ui
"""
import sys
import time
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pygame

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pylsl import StreamInfo, StreamOutlet

from .config import (
    ADAPTIVE_COLLECTION_LIFT_SPEED,
    ADAPTIVE_DEMO_MODE,
    ADAPTIVE_EPOCH_SAMPLES,
    ADAPTIVE_LIFT_SPEED,
    ADAPTIVE_MIN_EPOCHS_PER_CLASS,
    ADAPTIVE_MODEL_CANDIDATES,
    ADAPTIVE_SESSION_FOLDER,
    ADAPTIVE_SKIP_COLLECTION_IF_SOURCE,
    ADAPTIVE_SMOOTHING_ALPHA,
    ADAPTIVE_SOURCE_FOLDER,
    PONG_AI_SPEED,
    PONG_BALL_SPEED_X,
    PONG_BALL_SPEED_Y,
    PONG_PLAYER_FALL_SPEED,
    PONG_PLAYER_LIFT_SPEED,
    PONG_WINNING_SCORE,
)
from .game_controller import GameController
from .inference_engine import InferenceEngine

from adaptive_neurofeedback.config import MARKER_STREAM_NAME
from adaptive_neurofeedback.data_collector import AdaptiveDataCollector
from adaptive_neurofeedback.ball_environment import (
    run_collection_spacebar_cue,
    run_neurofeedback_phase_bci_game,
)
from adaptive_neurofeedback.predictor import AdaptivePredictor
from adaptive_neurofeedback.trainer import train_and_select_best_of


@dataclass
class MenuOption:
    key: str
    label: str
    rect: pygame.Rect


class PongController:
    """Runs Neuro Pong with BCI control using the same InferenceEngine adapter."""

    def __init__(
        self,
        inference_engine: "InferenceEngine",
        force_keyboard: bool = False,
        use_proportional: bool = True,
        game_params: dict | None = None,
    ):
        self._inf = inference_engine
        self._force_keyboard = force_keyboard
        self._use_proportional = use_proportional
        self._game_params = game_params or {}
        self._running = False
        self._game_manager = None

    def start(self) -> None:
        sys.path.insert(0, str(PROJECT_ROOT))
        from ui.pong_ui import GameManager
        from pylsl import resolve_byprop, StreamInlet

        eeg_streams = resolve_byprop("name", "EEG_BCI", timeout=2)
        if not eeg_streams:
            eeg_streams = resolve_byprop("type", "EEG", timeout=2)
        inlet = StreamInlet(eeg_streams[0], max_buflen=360) if eeg_streams else None
        keyboard_fallback = self._force_keyboard or (inlet is None)

        self._game_manager = GameManager(game_params=self._game_params)
        self._game_manager.eeg_interface = _InferenceEEGAdapter(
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


class _InferenceEEGAdapter:
    """Adapter from InferenceEngine to UI game interfaces."""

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
        if self._keyboard_fallback:
            return None
        if self._use_proportional:
            return None
        return self._inf.get_mi_detected()

    def get_proportional_lift(self) -> float | None:
        if self._keyboard_fallback:
            return None
        if not self._use_proportional:
            return None
        self._inf.get_mi_detected()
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


def _resolve_folder(path_or_none) -> Path | None:
    if path_or_none is None:
        return None
    p = Path(path_or_none)
    if not p.is_absolute():
        p = PROJECT_ROOT / path_or_none
    return p if p.exists() else None


def _run_data_collection_only(demo: bool) -> None:
    print("Adaptive BCI - data collection only")
    if demo:
        print("  [DEMO MODE] Using keyboard/fake EEG for collection.")
    ADAPTIVE_SESSION_FOLDER.mkdir(parents=True, exist_ok=True)
    print(f"Session folder: {ADAPTIVE_SESSION_FOLDER}")

    marker_info = StreamInfo(
        MARKER_STREAM_NAME, "Markers", 1, 0, "string", "motor_imagery_markers"
    )
    marker_outlet = StreamOutlet(marker_info)

    session_name = f"AdaptiveBCI_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    stop_event = threading.Event()
    collector = AdaptiveDataCollector(
        stop_event,
        session_name,
        processor=None,
        write_csv=True,
        output_dir=ADAPTIVE_SESSION_FOLDER,
        demo_mode=demo,
    )
    collector.start()
    time.sleep(2)
    result = run_collection_spacebar_cue(
        marker_outlet,
        collector,
        on_complete=lambda _: None,
        min_epochs_per_class=ADAPTIVE_MIN_EPOCHS_PER_CLASS,
        lift_speed=ADAPTIVE_COLLECTION_LIFT_SPEED,
    )
    stop_event.set()
    collector.join(timeout=5)

    if result == "quit":
        print("Collection canceled.")
        return

    saved_csvs = sorted(ADAPTIVE_SESSION_FOLDER.glob("*.csv"))
    if saved_csvs:
        print(f"Collection complete. Latest file: {saved_csvs[-1]}")
    else:
        print("Collection ended, but no CSV was found.")


def _get_pong_game_params_from_config() -> dict:
    return {
        "winning_score": PONG_WINNING_SCORE,
        "player_fall_speed": PONG_PLAYER_FALL_SPEED,
        "player_lift_speed": PONG_PLAYER_LIFT_SPEED,
        "ai_speed": PONG_AI_SPEED,
        "ball_speed_x": PONG_BALL_SPEED_X,
        "ball_speed_y": PONG_BALL_SPEED_Y,
    }


def _get_training_paths_from_config() -> tuple[list[str], list[str] | None]:
    """
    Build training paths from config only:
    - ADAPTIVE_SESSION_FOLDER
    - ADAPTIVE_SOURCE_FOLDER
    - ADAPTIVE_SKIP_COLLECTION_IF_SOURCE
    """
    ADAPTIVE_SESSION_FOLDER.mkdir(parents=True, exist_ok=True)
    session_csvs = sorted(ADAPTIVE_SESSION_FOLDER.glob("*.csv"))

    source_folder = _resolve_folder(ADAPTIVE_SOURCE_FOLDER)
    source_csvs = sorted(source_folder.glob("*.csv")) if source_folder else []

    use_session = True
    if ADAPTIVE_SKIP_COLLECTION_IF_SOURCE and source_csvs:
        use_session = False

    session_paths = [str(p) for p in session_csvs] if use_session else []
    source_paths = [str(p) for p in source_csvs] if source_csvs else None

    print(f"Session folder: {ADAPTIVE_SESSION_FOLDER} ({len(session_csvs)} CSVs found)")
    if source_folder:
        print(f"Source folder: {source_folder} ({len(source_csvs)} CSVs found)")
    else:
        print("Source folder: not found or not configured")
    print(f"ADAPTIVE_SKIP_COLLECTION_IF_SOURCE={ADAPTIVE_SKIP_COLLECTION_IF_SOURCE}")
    if not use_session:
        print("Using source data only (session skipped by config).")

    return session_paths, source_paths


def _train_model_from_config() -> tuple[object, str, float]:
    session_paths, source_paths = _get_training_paths_from_config()

    if not session_paths and not source_paths:
        raise ValueError(
            "No training CSV files found in configured session/source folders."
        )

    def on_progress(phase, msg):
        print(f"  [{phase}] {msg}")

    model, model_name, acc = train_and_select_best_of(
        session_paths,
        source_paths,
        on_progress=on_progress,
        model_candidates=ADAPTIVE_MODEL_CANDIDATES,
    )
    print(f"Trained. Best: {model_name} ({acc:.3f})")
    return model, model_name, acc


def _run_demo_only() -> None:
    """Run only the keyboard demo NF screen (no collection, no gravity game)."""
    print("Adaptive BCI - demo only")
    marker_info = StreamInfo(
        MARKER_STREAM_NAME, "Markers", 1, 0, "string", "motor_imagery_markers"
    )
    marker_outlet = StreamOutlet(marker_info)
    predictor = AdaptivePredictor(alpha_processor=None)
    predictor._alpha_smoothing = ADAPTIVE_SMOOTHING_ALPHA
    result, threshold, ref_floor = run_neurofeedback_phase_bci_game(
        predictor,
        marker_outlet,
        lift_speed=ADAPTIVE_LIFT_SPEED,
        symmetric=True,
        use_keyboard=True,
    )
    print(
        f"Demo finished with result={result}, threshold={threshold:.2f}, ref_floor={ref_floor:.2f}"
    )


def _run_gravity_runner_only() -> None:
    """
    Train from configured session/source paths, then launch Gravity Runner directly.
    No collection phase and no NF phase in this launcher path.
    """
    print("Adaptive BCI - gravity runner only")
    try:
        model, _, _ = _train_model_from_config()
    except Exception as e:
        print(f"Unable to start Gravity Runner: {e}")
        return

    inf = InferenceEngine(
        window_samples=ADAPTIVE_EPOCH_SAMPLES,
        confidence_threshold=0.5,
        use_asymmetric_smoothing=False,
        smoothing_alpha=ADAPTIVE_SMOOTHING_ALPHA,
    )
    inf.set_model(model)
    inf.set_threshold(0.5)
    inf.set_ref_floor(0.0)

    game = GameController(inf, force_keyboard=False, use_proportional=True)
    print("Starting Gravity Runner...")
    game.start()


def _run_pong_only() -> None:
    """
    Train from configured session/source paths, then launch Pong directly.
    No collection phase and no NF phase in this launcher path.
    """
    print("Adaptive BCI - pong only")
    try:
        model, _, _ = _train_model_from_config()
    except Exception as e:
        print(f"Unable to start Pong: {e}")
        return

    inf = InferenceEngine(
        window_samples=ADAPTIVE_EPOCH_SAMPLES,
        confidence_threshold=0.5,
        use_asymmetric_smoothing=False,
        smoothing_alpha=ADAPTIVE_SMOOTHING_ALPHA,
    )
    inf.set_model(model)
    inf.set_threshold(0.5)
    inf.set_ref_floor(0.0)

    game = PongController(
        inf,
        force_keyboard=False,
        use_proportional=True,
        game_params=_get_pong_game_params_from_config(),
    )
    print("Starting Pong...")
    game.start()


def _run_adaptive_flow(*, demo: bool, target_game: str) -> None:
    print("Adaptive BCI - collection -> train -> NF -> game")
    if demo:
        print("  [DEMO MODE] Collection + SPACE for NF & game. Train on source when available.")
    print(f"Session folder: {ADAPTIVE_SESSION_FOLDER}")
    ADAPTIVE_SESSION_FOLDER.mkdir(parents=True, exist_ok=True)

    source_folder = _resolve_folder(ADAPTIVE_SOURCE_FOLDER)
    if source_folder:
        print(f"Source folder: {source_folder}")
        source_csvs = sorted(source_folder.glob("*.csv"))
        print(f"  {len(source_csvs)} CSV(s) in source")
    else:
        source_csvs = []

    marker_info = StreamInfo(
        MARKER_STREAM_NAME, "Markers", 1, 0, "string", "motor_imagery_markers"
    )
    marker_outlet = StreamOutlet(marker_info)

    model = None
    session_csv_paths = []
    collector = None
    stop_event = None

    def _stop_collector(timeout_sec: float = 3.0) -> None:
        nonlocal collector, stop_event
        if stop_event is not None:
            stop_event.set()
        if collector is not None:
            collector.join(timeout=timeout_sec)
        collector = None
        stop_event = None

    # ---- Data collection ----
    skip_collection = ADAPTIVE_SKIP_COLLECTION_IF_SOURCE and len(source_csvs) >= 1
    if skip_collection:
        print("Skipping collection (source has data, ADAPTIVE_SKIP_COLLECTION_IF_SOURCE=True)")
        session_csv_paths = []
    else:
        session_name = f"AdaptiveBCI_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        stop_event = threading.Event()
        collector = AdaptiveDataCollector(
            stop_event,
            session_name,
            processor=None,
            write_csv=True,
            output_dir=ADAPTIVE_SESSION_FOLDER,
            demo_mode=demo,
        )
        collector.start()
        time.sleep(2)
        result = run_collection_spacebar_cue(
            marker_outlet,
            collector,
            on_complete=lambda _: None,
            min_epochs_per_class=ADAPTIVE_MIN_EPOCHS_PER_CLASS,
            lift_speed=ADAPTIVE_COLLECTION_LIFT_SPEED,
        )
        _stop_collector(timeout_sec=5)

        if result == "quit":
            print("Exiting.")
            return

        session_csv_paths = sorted(ADAPTIVE_SESSION_FOLDER.glob("*.csv"))
        if not session_csv_paths and not source_csvs:
            print("No data available for training.")
            return

    # ---- Training ----
    def on_progress(phase, msg):
        print(f"  [{phase}] {msg}")

    if demo and source_csvs:
        train_paths = ([], [str(p) for p in source_csvs])
    else:
        train_paths = (
            [str(p) for p in session_csv_paths],
            [str(p) for p in source_csvs] if source_csvs else None,
        )

    session_str, source_str = train_paths[0], train_paths[1]
    if demo and not source_csvs:
        print("  [DEMO] No source folder found, training on collected session data")
    elif demo:
        print("  [DEMO] Training on source data only (collection was for GUI test)")

    if not session_str and not source_str:
        print("Training skipped: no CSV files found.")
        return

    try:
        model, model_name, acc = train_and_select_best_of(
            session_str,
            source_str,
            on_progress=on_progress,
            model_candidates=ADAPTIVE_MODEL_CANDIDATES,
        )
        print(f"Trained. Best: {model_name} ({acc:.3f})")
    except Exception as e:
        print(f"Training failed: {e}")
        return

    # ---- NF phase with option to collect more or play ----
    predictor = AdaptivePredictor(alpha_processor=None)
    predictor.set_model(model)
    predictor._alpha_smoothing = ADAPTIVE_SMOOTHING_ALPHA
    threshold = 0.5
    ref_floor = 0.0

    while True:
        stop_event = threading.Event()
        collector = AdaptiveDataCollector(
            stop_event,
            "nf",
            processor=predictor,
            write_csv=False,
            demo_mode=demo,
        )
        collector.start()
        time.sleep(2)

        result, threshold, ref_floor = run_neurofeedback_phase_bci_game(
            predictor,
            marker_outlet,
            lift_speed=ADAPTIVE_LIFT_SPEED,
            symmetric=True,
            use_keyboard=demo,
        )
        _stop_collector(timeout_sec=3)

        if result == "quit":
            print("Exiting.")
            return
        if result == "play_game":
            break

        print("\n--- Collecting more data ---")
        session_name = f"AdaptiveBCI_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        stop_event = threading.Event()
        collector = AdaptiveDataCollector(
            stop_event,
            session_name,
            processor=None,
            write_csv=True,
            output_dir=ADAPTIVE_SESSION_FOLDER,
            demo_mode=demo,
        )
        collector.start()
        time.sleep(2)

        res = run_collection_spacebar_cue(
            marker_outlet,
            collector,
            on_complete=lambda _: None,
            min_epochs_per_class=ADAPTIVE_MIN_EPOCHS_PER_CLASS,
            lift_speed=ADAPTIVE_COLLECTION_LIFT_SPEED,
        )
        _stop_collector(timeout_sec=5)

        if res == "quit":
            print("Exiting.")
            return

        session_csv_paths = sorted(ADAPTIVE_SESSION_FOLDER.glob("*.csv"))
        try:
            model, model_name, acc = train_and_select_best_of(
                [str(p) for p in session_csv_paths],
                source_str,
                on_progress=on_progress,
                model_candidates=ADAPTIVE_MODEL_CANDIDATES,
            )
            predictor.set_model(model)
            print(f"Retrained. Best: {model_name} ({acc:.3f})")
        except Exception as e:
            print(f"Retrain failed: {e}")

    # ---- Launch selected game ----
    inf = InferenceEngine(
        window_samples=ADAPTIVE_EPOCH_SAMPLES,
        confidence_threshold=threshold,
        use_asymmetric_smoothing=False,
        smoothing_alpha=ADAPTIVE_SMOOTHING_ALPHA,
    )
    inf.set_model(model)
    inf.set_threshold(threshold)
    inf.set_ref_floor(ref_floor)

    if target_game == "gravity_runner":
        game = GameController(inf, force_keyboard=demo, use_proportional=True)
        print("\nStarting Gravity Runner...")
        game.start()
        return

    if target_game == "pong":
        game = PongController(
            inf,
            force_keyboard=demo,
            use_proportional=True,
            game_params=_get_pong_game_params_from_config(),
        )
        print("\nStarting Pong...")
        game.start()
        return

    print(f"Unknown target game: {target_game}")


def _build_menu_options(screen_w: int, screen_h: int) -> list[MenuOption]:
    labels = [
        ("data_collection", "DATA COLLECTION"),
        ("demo_mode", "NEUROFEEDBACK PLAYGROUND"),
        ("gravity_runner", "GRAVITY RUNNER"),
        ("pong", "PONG"),
        ("pong_2_player", "PONG 2 PLAYER"),
    ]
    box_w = int(440 * 1.2)
    box_h = 68
    gap = 16
    total_h = len(labels) * box_h + (len(labels) - 1) * gap
    start_y = (screen_h - total_h) // 2
    start_x = (screen_w - box_w) // 2

    options = []
    for idx, (key, label) in enumerate(labels):
        rect = pygame.Rect(start_x, start_y + idx * (box_h + gap), box_w, box_h)
        options.append(MenuOption(key=key, label=label, rect=rect))
    return options


def _draw_launcher(
    screen: pygame.Surface,
    title_font: pygame.font.Font,
    item_font: pygame.font.Font,
    small_font: pygame.font.Font,
    options: list[MenuOption],
) -> None:
    screen.fill((18, 21, 35))
    title = title_font.render("Adaptive BCI Launcher", True, (245, 245, 245))
    subtitle = small_font.render("Click a mode to start", True, (182, 191, 217))
    screen.blit(title, title.get_rect(center=(screen.get_width() // 2, 92)))
    screen.blit(subtitle, subtitle.get_rect(center=(screen.get_width() // 2, 126)))

    mouse_pos = pygame.mouse.get_pos()
    for option in options:
        hovered = option.rect.collidepoint(mouse_pos)
        fill = (68, 98, 160) if hovered else (48, 69, 114)
        border = (110, 141, 210) if hovered else (79, 103, 155)
        pygame.draw.rect(screen, fill, option.rect, border_radius=12)
        pygame.draw.rect(screen, border, option.rect, width=2, border_radius=12)
        label = item_font.render(option.label, True, (245, 245, 245))
        screen.blit(label, label.get_rect(center=option.rect.center))

    hint = small_font.render("ESC to exit", True, (150, 160, 192))
    screen.blit(hint, (22, screen.get_height() - 34))
    pygame.display.flip()


def _get_screen_size(default_w: int = 960, default_h: int = 700) -> tuple[int, int]:
    """Return current display size with safe fallbacks."""
    try:
        info = pygame.display.Info()
        if info.current_w > 0 and info.current_h > 0:
            return info.current_w, info.current_h
    except pygame.error:
        pass
    return default_w, default_h


def _select_program() -> str | None:
    pygame.init()
    screen_w, screen_h = _get_screen_size()
    screen = pygame.display.set_mode((screen_w, screen_h))
    pygame.display.set_caption("Adaptive BCI Program Selector")
    clock = pygame.time.Clock()
    title_font = pygame.font.SysFont(None, 68)
    item_font = pygame.font.SysFont(None, 44)
    small_font = pygame.font.SysFont(None, 28)
    options = _build_menu_options(screen.get_width(), screen.get_height())

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return None
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                pygame.quit()
                return None
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for option in options:
                    if option.rect.collidepoint(event.pos):
                        pygame.quit()
                        return option.key
        _draw_launcher(screen, title_font, item_font, small_font, options)
        clock.tick(60)


def _show_not_implemented() -> None:
    pygame.init()
    screen_w, screen_h = _get_screen_size()
    screen = pygame.display.set_mode((screen_w, screen_h))
    pygame.display.set_caption("Pong 2 Player")
    font_title = pygame.font.SysFont(None, 56)
    font_text = pygame.font.SysFont(None, 32)
    clock = pygame.time.Clock()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_SPACE):
                    pygame.quit()
                    return

        screen.fill((22, 24, 34))
        t1 = font_title.render("PONG 2 PLAYER", True, (245, 245, 245))
        t2 = font_text.render("Not implemented yet.", True, (198, 206, 230))
        t3 = font_text.render("Press SPACE, ENTER, or ESC to close.", True, (166, 176, 204))
        cx = screen.get_width() // 2
        cy = screen.get_height() // 2
        screen.blit(t1, t1.get_rect(center=(cx, cy - 55)))
        screen.blit(t2, t2.get_rect(center=(cx, cy)))
        screen.blit(t3, t3.get_rect(center=(cx, cy + 45)))
        pygame.display.flip()
        clock.tick(60)


def main() -> None:
    actions = {
        "demo_mode": _run_demo_only,
        "data_collection": lambda: _run_data_collection_only(demo=ADAPTIVE_DEMO_MODE),
        "gravity_runner": _run_gravity_runner_only,
        "pong": _run_pong_only,
        "pong_2_player": _show_not_implemented,
    }

    while True:
        selected = _select_program()
        if selected is None:
            return

        action = actions.get(selected)
        if action is None:
            print(f"Unknown selection: {selected}")
            continue

        try:
            action()
        except SystemExit:
            # ESC in game windows often triggers sys.exit(); return to launcher.
            continue


if __name__ == "__main__":
    main()
