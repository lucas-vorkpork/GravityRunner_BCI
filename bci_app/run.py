"""
Adaptive BCI — collection → train → NF (adjust threshold) → game.
Run: python -m bci_app.run

Flow:
  1. Data collection: ball follows SPACEBAR (up when held, down when released)
  2. Train: try session-only and session+source (if set), pick best
  3. NF phase: ball responds to model, symmetric control, adjust threshold
  4. Option: C = collect more, ENTER/G = play game
  5. Game: Gravity Runner with tuned model
"""
import sys
import time
import threading
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pylsl import StreamInfo, StreamOutlet

from .config import (
    ADAPTIVE_SESSION_FOLDER,
    ADAPTIVE_SOURCE_FOLDER,
    ADAPTIVE_SKIP_COLLECTION_IF_SOURCE,
    ADAPTIVE_DEMO_MODE,
    ADAPTIVE_EPOCH_SAMPLES,
    ADAPTIVE_LIFT_SPEED,
    ADAPTIVE_COLLECTION_LIFT_SPEED,
    ADAPTIVE_SMOOTHING_ALPHA,
    ADAPTIVE_MIN_EPOCHS_PER_CLASS,
    ADAPTIVE_MODEL_CANDIDATES,
)
from .inference_engine import InferenceEngine
from .game_controller import GameController

from adaptive_neurofeedback.data_collector import AdaptiveDataCollector
from adaptive_neurofeedback.ball_environment import (
    run_collection_spacebar_cue,
    run_neurofeedback_phase_bci_game,
)
from adaptive_neurofeedback.trainer import train_and_select_best_of
from adaptive_neurofeedback.predictor import AdaptivePredictor
from adaptive_neurofeedback.config import MARKER_STREAM_NAME


def _resolve_folder(path_or_none) -> Path | None:
    if path_or_none is None:
        return None
    p = Path(path_or_none)
    if not p.is_absolute():
        p = PROJECT_ROOT / path_or_none
    return p if p.exists() else None


def main():
    demo = ADAPTIVE_DEMO_MODE or "--demo" in sys.argv or "-d" in sys.argv
    print("Adaptive BCI - collection -> train -> NF -> game")
    if demo:
        print("  [DEMO MODE] Collection + SPACE for NF & game. Train on source. Set ADAPTIVE_SOURCE_FOLDER.")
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

    def do_quit():
        if collector and stop_event:
            stop_event.set()
            collector.join(timeout=3)
        print("Exiting.")
        sys.exit(0)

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
        stop_event.set()
        collector.join(timeout=5)
        if result == "quit":
            do_quit()
        session_csv_paths = sorted(ADAPTIVE_SESSION_FOLDER.glob("*.csv"))
        if not session_csv_paths:
            print("No session data saved.")
            do_quit()

    # ---- Training ----
    def on_progress(phase, msg):
        print(f"  [{phase}] {msg}")

    # Demo: train on source only (collection was for GUI test). Fall back to session if no source.
    if demo and source_csvs:
        train_paths = ([], [str(p) for p in source_csvs])
    else:
        train_paths = ([str(p) for p in session_csv_paths], [str(p) for p in source_csvs] if source_csvs else None)
    session_str, source_str = train_paths[0], train_paths[1]
    if demo and not source_csvs:
        print("  [DEMO] No source folder — training on collected session data")
    elif demo:
        print("  [DEMO] Training on source data only (collection was for GUI test)")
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
        do_quit()

    # ---- NF phase with option to collect more or play ----
    predictor = AdaptivePredictor(alpha_processor=None)
    predictor.set_model(model)
    predictor._alpha_smoothing = ADAPTIVE_SMOOTHING_ALPHA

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
        stop_event.set()
        collector.join(timeout=3)

        if result == "quit":
            do_quit()
        if result == "play_game":
            break

        # collect_more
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
        stop_event.set()
        collector.join(timeout=5)
        if res == "quit":
            do_quit()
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

    # ---- Game ----
    inf = InferenceEngine(
        window_samples=ADAPTIVE_EPOCH_SAMPLES,
        confidence_threshold=threshold,
        use_asymmetric_smoothing=False,
        smoothing_alpha=ADAPTIVE_SMOOTHING_ALPHA,
    )
    inf.set_model(model)
    inf.set_threshold(threshold)
    inf.set_ref_floor(ref_floor)

    game = GameController(inf, force_keyboard=demo, use_proportional=True)
    print("\nStarting Gravity Runner...")
    game.start()


if __name__ == "__main__":
    main()
