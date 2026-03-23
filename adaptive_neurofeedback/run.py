"""
Adaptive Neurofeedback — alternates neurofeedback and data collection.
Retrains on accumulated data, picks best of FBCSP, EEGNet, ERD, alpha.
Run: python -m adaptive_neurofeedback.run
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
    DATA_FOLDER,
    MARKER_STREAM_NAME,
    BASELINE_DURATION_SEC,
    NUM_ALPHA_NF,
)
from .alpha_processor import AlphaProcessor
from .data_collector import AdaptiveDataCollector
from .ball_environment import run_baseline, run_neurofeedback_phase, run_collection_phase
from .trainer import train_and_select
from .predictor import AdaptivePredictor


def main():
    print("Adaptive Neurofeedback — alternating NF + data collection with retraining")
    print(f"Data folder: {DATA_FOLDER}")
    DATA_FOLDER.mkdir(parents=True, exist_ok=True)
    csv_paths = sorted(DATA_FOLDER.glob("*.csv"))
    if csv_paths:
        print(f"Found {len(csv_paths)} existing CSV(s). Will retrain on all.")
    else:
        print("No existing data. Starting with baseline + first collection.")

    marker_info = StreamInfo(
        MARKER_STREAM_NAME, "Markers", 1, 0, "string", "motor_imagery_markers"
    )
    marker_outlet = StreamOutlet(marker_info)
    alpha = AlphaProcessor()
    predictor = AdaptivePredictor(alpha_processor=alpha)
    model = None
    model_name = "alpha"

    def on_progress(phase, msg):
        print(f"  [{phase}] {msg}")

    phase = "neurofeedback"
    first_run = True
    nf_count = 0
    collector = None
    stop_event = None

    def do_quit():
        if collector is not None and stop_event is not None:
            stop_event.set()
            collector.join(timeout=3)
        print("Exiting.")
        sys.exit(0)

    while True:
        if phase == "neurofeedback":
            nf_count += 1
            use_alpha = nf_count <= NUM_ALPHA_NF
            predictor.set_model(None if use_alpha else model)
            print(f"\n--- Neurofeedback phase {nf_count} ({'alpha/ERD' if use_alpha else model_name}) ---")
            if first_run:
                session_name = f"AdaptiveNF_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                stop_event = threading.Event()
                collector = AdaptiveDataCollector(stop_event, session_name, processor=predictor, write_csv=True)
                collector.start()
                time.sleep(2)
                if run_baseline(marker_outlet, BASELINE_DURATION_SEC) == "quit":
                    do_quit()
                alpha.finalize_baseline()
                print(f"Baseline done (alpha power: {alpha.baseline_power:.6f}). Starting neurofeedback...")
            else:
                session_name = f"AdaptiveNF_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                stop_event = threading.Event()
                collector = AdaptiveDataCollector(stop_event, session_name, processor=predictor, write_csv=False)
                collector.start()
                time.sleep(2)
            result = run_neurofeedback_phase(predictor, marker_outlet, lambda: None, alpha)
            if result == "quit":
                do_quit()
            if not first_run:
                stop_event.set()
                collector.join(timeout=3)
            phase = "collection"
        else:
            print("\n--- Data collection phase ---")
            if first_run:
                result = run_collection_phase(marker_outlet, collector, lambda _: None, predictor, alpha)
                stop_event.set()
                collector.join(timeout=5)
                if result == "quit":
                    do_quit()
            else:
                session_name = f"AdaptiveNF_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                stop_event = threading.Event()
                collector = AdaptiveDataCollector(stop_event, session_name, processor=predictor)
                collector.start()
                time.sleep(2)
                if run_baseline(marker_outlet, BASELINE_DURATION_SEC) == "quit":
                    do_quit()
                alpha.finalize_baseline()
                result = run_collection_phase(marker_outlet, collector, lambda _: None, predictor, alpha)
                stop_event.set()
                collector.join(timeout=5)
                if result == "quit":
                    do_quit()
            first_run = False
            csv_paths = sorted(DATA_FOLDER.glob("*.csv"))
            if len(csv_paths) >= 1:
                try:
                    model, model_name, acc = train_and_select(
                        [str(p) for p in csv_paths],
                        on_progress=on_progress,
                    )
                    predictor.set_model(model)
                    print(f"Retrained. Best: {model_name} ({acc:.3f})")
                except Exception as e:
                    print(f"Training failed: {e}")
            phase = "neurofeedback"


if __name__ == "__main__":
    main()
