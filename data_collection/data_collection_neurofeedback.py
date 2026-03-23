#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
data_collection_neurofeedback.py - Motor Imagery Data Collection with Neurofeedback UI

Extends data_collection.py with EEG-based neurofeedback: a green bar during MI trials
that reflects alpha bandpower (8-12 Hz) from C3 relative to baseline. When power drops (ERD),
the bar goes up. Data output format matches the standard data collection script.

Features:
  - Same data collection and marker structure as data_collection.py
  - Real-time alpha (8-12 Hz) bandpower from C3
  - Green bar: height = ERD (power drop vs baseline); bar up when power drops
  - Rest trials: black screen only
  - 5 s black screen between all trials
"""

from pylsl import StreamInlet, StreamOutlet, StreamInfo, resolve_byprop
from psychopy import visual, core, event
import numpy as np
from scipy import signal
import threading
import time
import csv
import os
import sys
import logging
from collections import deque
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

# -------- Configuration --------
DATA_SAVE_DIR = './data/'
SESSION_NAME = 'PietteEthan_Session07'
TRIAL_DURATION = 3   # seconds
INTER_TRIAL_INTERVAL = 3   # seconds (black screen between every trial)
NUM_TRIALS_PER_CLASS = 10    # MI and Rest each
EEG_STREAM_NAME = 'EEG_BCI'  # LSL stream name
MARKER_STREAM_NAME = 'MotorImageryMarkers'
EEG_CHANNELS = [f"Ch{i}" for i in range(1, 9)]  # Ch1-Ch8
MERGE_THRESHOLD = 0.002  # seconds for timestamp alignment
POLL_SLEEP = 0.001

# Window: FULLSCREEN=True for fullscreen; False = auto-fit to screen
FULLSCREEN = True
WINDOW_SIZE = (1024, 768)  # used when FULLSCREEN=False and auto-size fails

# Neurofeedback: alpha band (8-12 Hz) from C3 only
SAMPLE_RATE = 250  # Hz
ALPHA_BAND = (8.0, 12.0)
FEEDBACK_CHANNEL = 1  # C3 (0-based index; Ch2 = C3 in 10-20)
FEEDBACK_WINDOW_SEC = 1.0   # seconds of data for power computation
FEEDBACK_UPDATE_HZ = 20     # max updates per second (smoothing)
ERD_GAIN = 2.5              # scale ERD to bar; ~40% drop = full bar
SMOOTHING_ALPHA = 0.15      # exponential moving average

# Progress bar (norm units)
PROGRESS_BAR_WIDTH = 1.6
PROGRESS_BAR_HEIGHT = 0.06
PROGRESS_BAR_Y = -0.35
PROGRESS_BAR_COLOR = 'green'
PROGRESS_BAR_TRACK_COLOR = [0.15, 0.15, 0.15]

# Marker codes: 0 = Rest, 1 = Motor Imagery (MI), 2 = Baseline
MARKER_REST = "0"
MARKER_MI = "1"
MARKER_BASELINE = "2"
BASELINE_DURATION = 10.0  # seconds

# Makes directories if they don't exist
os.makedirs(DATA_SAVE_DIR, exist_ok=True)


def _get_window_size():
    """Return (width, height) for window. Fullscreen or auto-fit to screen."""
    if FULLSCREEN:
        return None  # PsychoPy uses fullscr=True, size ignored
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        w = root.winfo_screenwidth()
        h = root.winfo_screenheight()
        root.destroy()
        # Use ~90% to leave room for taskbar
        return (int(w * 0.9), int(h * 0.88))
    except Exception:
        return WINDOW_SIZE

###############################################################################
#                      NEUROFEEDBACK PROCESSOR
###############################################################################
class NeurofeedbackProcessor:
    """
    Real-time alpha bandpower (8-12 Hz) from C3 and ERD computation.
    Bar goes UP when power drops (ERD) relative to baseline.
    """
    def __init__(self):
        self.eeg_buffer = deque(maxlen=int(SAMPLE_RATE * 3))  # 3 s max
        self.baseline_power = None
        self.smoothed_bar = 0.0
        self.window_samples = int(SAMPLE_RATE * FEEDBACK_WINDOW_SEC)
        self._lock = threading.Lock()

    def add_sample(self, eeg_array):
        """Add one EEG sample (list/array of 8 channel values)."""
        with self._lock:
            self.eeg_buffer.append(np.array(eeg_array, dtype=float))

    def _bandpower(self, data, band):
        """Compute bandpower using Welch's method. data: (n_samples,) 1D signal."""
        if data.ndim == 2:
            data = data[FEEDBACK_CHANNEL, :]  # C3 only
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
        """Alpha bandpower from C3, most recent window."""
        with self._lock:
            buf = list(self.eeg_buffer)
        if len(buf) < self.window_samples:
            return None
        data = np.array(buf[-self.window_samples:]).T  # (n_ch, n_samples)
        return self._bandpower(data, ALPHA_BAND)

    def finalize_baseline(self):
        """Compute baseline power from buffered data. Call after baseline period."""
        with self._lock:
            buf = list(self.eeg_buffer)
        if len(buf) < self.window_samples:
            logging.warning(f"Baseline: only {len(buf)} samples (need {self.window_samples})")
            self.baseline_power = 1.0  # fallback to avoid div-by-zero
            return
        data = np.array(buf).T
        self.baseline_power = self._bandpower(data, ALPHA_BAND)
        logging.info(f"Baseline power (alpha, C3): {self.baseline_power:.6f}")

    def get_feedback(self):
        """
        Return bar value 0-1. ERD (power drop) -> bar up.
        Returns None if baseline not set or insufficient data.
        """
        if self.baseline_power is None or self.baseline_power <= 0:
            return None
        power = self._current_power()
        if power is None:
            return None
        # ERD = (baseline - current) / baseline; positive when power drops
        erd = (self.baseline_power - power) / self.baseline_power
        bar_raw = max(0.0, min(1.0, erd * ERD_GAIN))
        self.smoothed_bar = SMOOTHING_ALPHA * bar_raw + (1 - SMOOTHING_ALPHA) * self.smoothed_bar
        return self.smoothed_bar

    def reset_trial(self):
        """Optional: reset smoothing at trial start."""
        self.smoothed_bar = 0.0

###############################################################################
#                         DATA COLLECTOR CLASS
###############################################################################
class LSLDataCollector(threading.Thread):
    """
    Background thread that:
      - Subscribes to EEG and Marker LSL streams
      - Computes clock offset from EEG inlet
      - Buffers and merges data by timestamp
      - Writes merged rows to CSV
      - Optionally pushes EEG samples to NeurofeedbackProcessor
    """
    def __init__(self, stop_event, session_name, neurofeedback_processor=None):
        super().__init__()
        self.stop_event = stop_event
        self.eeg_buffer = deque()
        self.marker_buffer = deque()
        self.neurofeedback_processor = neurofeedback_processor
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_csv = os.path.join(DATA_SAVE_DIR, f"{session_name}_{timestamp_str}.csv")
        self.eeg_inlet = None
        self.marker_inlet = None
        self.clock_offset = 0.0

    def resolve_streams(self):
        try:
            logging.info("Resolving EEG LSL stream...")
            eeg_streams = resolve_byprop("name", EEG_STREAM_NAME, timeout=10)
            if not eeg_streams:
                eeg_streams = resolve_byprop("type", "EEG", timeout=10)
            if not eeg_streams:
                logging.error(f"No EEG stream found. Exiting.")
                sys.exit(1)
            self.eeg_inlet = StreamInlet(eeg_streams[0], max_buflen=360)
            self.clock_offset = self.eeg_inlet.time_correction()
            logging.info(f"EEG stream connected. Clock offset: {self.clock_offset:.6f} seconds")

            logging.info("Resolving Marker LSL stream...")
            marker_streams = resolve_byprop("name", MARKER_STREAM_NAME, timeout=10)
            if not marker_streams:
                logging.error(f"No Marker stream found with name '{MARKER_STREAM_NAME}'. Exiting.")
                sys.exit(1)
            self.marker_inlet = StreamInlet(marker_streams[0], max_buflen=360)
            logging.info("Marker stream connected. Starting data collection...")
        except Exception as e:
            logging.exception("Exception during stream resolution:")
            sys.exit(1)

    def flush_remaining(self, writer):
        """Flush any remaining buffered data to CSV."""
        while self.eeg_buffer or self.marker_buffer:
            if self.eeg_buffer and self.marker_buffer:
                ts_eeg, eeg_data = self.eeg_buffer[0]
                ts_marker, marker = self.marker_buffer[0]
                if abs(ts_marker - ts_eeg) < MERGE_THRESHOLD:
                    row = [ts_eeg] + eeg_data + [marker]
                    writer.writerow(row)
                    self.eeg_buffer.popleft()
                    self.marker_buffer.popleft()
                elif ts_marker < ts_eeg:
                    row = [ts_marker] + ([""] * len(eeg_data)) + [marker]
                    writer.writerow(row)
                    self.marker_buffer.popleft()
                else:
                    row = [ts_eeg] + eeg_data + [""]
                    writer.writerow(row)
                    self.eeg_buffer.popleft()
            elif self.eeg_buffer:
                ts_eeg, eeg_data = self.eeg_buffer.popleft()
                row = [ts_eeg] + eeg_data + [""]
                writer.writerow(row)
            elif self.marker_buffer:
                ts_marker, marker = self.marker_buffer.popleft()
                row = [ts_marker] + ([""] * len(EEG_CHANNELS)) + [marker]
                writer.writerow(row)

    def run(self):
        self.resolve_streams()
        try:
            with open(self.output_csv, mode="w", newline="") as f:
                writer = csv.writer(f)
                header = ["lsl_timestamp"] + EEG_CHANNELS + ["marker"]
                writer.writerow(header) 
                
                while not self.stop_event.is_set():
                    # Pull EEG samples
                    try:
                        sample_eeg, ts_eeg = self.eeg_inlet.pull_sample(timeout=0.0)
                        if sample_eeg is not None and ts_eeg is not None:
                            self.eeg_buffer.append((ts_eeg, sample_eeg))
                            if self.neurofeedback_processor is not None:
                                self.neurofeedback_processor.add_sample(sample_eeg)
                    except Exception as e:
                        logging.exception("Error pulling EEG sample:")
                    
                    # Pull marker samples
                    try:
                        sample_marker, ts_marker = self.marker_inlet.pull_sample(timeout=0.0)
                        if sample_marker is not None and ts_marker is not None:
                            adjusted_ts_marker = ts_marker - self.clock_offset
                            marker_val = sample_marker[0]
                            self.marker_buffer.append((adjusted_ts_marker, marker_val))
                            logging.info(f"Marker received: {marker_val} at {adjusted_ts_marker:.3f}")
                    except Exception as e:
                        logging.exception("Error pulling Marker sample:")

                    # Merge data from both buffers
                    while self.eeg_buffer and self.marker_buffer:
                        ts_eeg, eeg_data = self.eeg_buffer[0]
                        ts_marker, marker = self.marker_buffer[0]
                        if abs(ts_marker - ts_eeg) < MERGE_THRESHOLD:
                            row = [ts_eeg] + eeg_data + [marker]
                            writer.writerow(row)
                            self.eeg_buffer.popleft()
                            self.marker_buffer.popleft()
                        elif ts_marker < ts_eeg:
                            row = [ts_marker] + ([""] * len(eeg_data)) + [marker]
                            writer.writerow(row)
                            self.marker_buffer.popleft()
                        else:
                            row = [ts_eeg] + eeg_data + [""]
                            writer.writerow(row)
                            self.eeg_buffer.popleft()
                    time.sleep(POLL_SLEEP)
                
                logging.info("Stop event set. Flushing remaining data...")
                self.flush_remaining(writer)
        except Exception as e:
            logging.exception("Exception in data collector run loop:")
        finally:
            logging.info(f"Data collection stopped. Data saved to {self.output_csv}")

###############################################################################
#                        EXPERIMENT LOGIC
###############################################################################
def run_motor_imagery_experiment(marker_outlet, win, instruction, progress_bar_track, progress_bar_fill, neurofeedback_processor):
    """Run the motor imagery experiment with marker stream and EEG-based neurofeedback bar."""
    # Silent baseline at the very start (no cue, black screen)
    win.callOnFlip(lambda: marker_outlet.push_sample([MARKER_BASELINE]))
    win.flip()
    logging.info("Silent baseline started (marker=2)")
    timer = core.Clock()
    while timer.getTime() < BASELINE_DURATION:
        win.flip()
        if 'escape' in event.getKeys():
            logging.info("Experiment manually stopped.")
            win.close()
            return
    neurofeedback_processor.finalize_baseline()

    # Instructions screen
    instruction.text = """Welcome to the Motor Imagery experiment (with neurofeedback).

You will see either:
 • A black screen (Rest) — relax and do not imagine movement
 • "Motor imagery" with a green bar — imagine slowly raising your right arm and extending it outwards. The bar reflects your brain activity: when power drops, the bar goes up.

Trials appear in randomized order.

Press SPACE to begin or ESC to quit."""
    instruction.draw()
    win.flip()

    while True:
        keys = event.getKeys()
        if 'space' in keys:
            break
        if 'escape' in keys:
            win.close()
            core.quit()
            sys.exit(0)

    # Generate trial labels (0=Rest, 1=MI) with max 2 consecutive repeats
    rng = np.random.default_rng()
    max_attempts = 1000
    for attempt in range(max_attempts):
        labels = rng.permutation(np.repeat([0, 1], NUM_TRIALS_PER_CLASS)).tolist()
        valid = True
        for i in range(len(labels) - 2):
            if labels[i] == labels[i+1] == labels[i+2]:
                valid = False
                break
        if valid:
            logging.info(f"Generated valid trial sequence (attempt {attempt+1})")
            break
    else:
        logging.warning("Could not generate sequence with max 2 repeats, using best attempt")
    
    logging.info(f"Trial sequence: {['MI' if l == 1 else 'Rest' for l in labels]}")

    # Run trials
    for idx, label in enumerate(labels, start=1):
        trial_type = 'MI' if label == 1 else 'rest'
        marker_code = MARKER_MI if label == 1 else MARKER_REST
        logging.info(f"Trial {idx}/{len(labels)}: {trial_type} (marker={marker_code})")

        if label == 1:
            instruction.text = "Motor imagery"
        else:
            instruction.text = ""  # Black screen (nothing drawn)

        win.callOnFlip(lambda code=marker_code: marker_outlet.push_sample([code]))
        if label == 1:
            neurofeedback_processor.reset_trial()
        instruction.draw()
        if label == 1:
            progress_bar_track.draw()
            progress_bar_fill.width = 0.001  # Start empty
            progress_bar_fill.draw()
        win.flip()
        logging.info(f"  -> Sent marker: {marker_code}")

        # Trial duration
        timer = core.Clock()
        while timer.getTime() < TRIAL_DURATION:
            if label == 1:
                bar_val = neurofeedback_processor.get_feedback()
                progress = bar_val if bar_val is not None else 0.0
                instruction.draw()
                progress_bar_track.draw()
                progress_bar_fill.width = PROGRESS_BAR_WIDTH * progress
                progress_bar_fill.pos = (-PROGRESS_BAR_WIDTH / 2 * (1 - progress), PROGRESS_BAR_Y)
                progress_bar_fill.draw()
            else:
                instruction.draw()
            
            win.flip()
            if 'escape' in event.getKeys():
                logging.info("Experiment manually stopped.")
                win.close()
                return

        # Inter-trial interval (black screen)
        instruction.text = ""
        instruction.draw()
        win.flip()
        core.wait(INTER_TRIAL_INTERVAL)

    win.close()
    logging.info("Motor imagery experiment finished.")

###############################################################################
#                                   MAIN
###############################################################################
def main():
    logging.info("Starting Motor Imagery BCI experiment (neurofeedback mode).")
    
    neurofeedback_processor = NeurofeedbackProcessor()
    
    try:
        win_size = _get_window_size()
        win = visual.Window(
            fullscr=FULLSCREEN,
            size=win_size if win_size else (800, 600),  # size ignored when fullscr=True
            winType='pyglet',
            waitBlanking=False,
            color='black',
            units='height'
        )
        instruction = visual.TextStim(win, text='', height=0.035, color='white', wrapWidth=1.6, alignText='left')
        
        # Progress bar: track (background) and fill (green)
        progress_bar_track = visual.Rect(
            win, width=PROGRESS_BAR_WIDTH, height=PROGRESS_BAR_HEIGHT,
            pos=(0, PROGRESS_BAR_Y), fillColor=PROGRESS_BAR_TRACK_COLOR,
            lineColor=None
        )
        progress_bar_fill = visual.Rect(
            win, width=0.001, height=PROGRESS_BAR_HEIGHT,
            pos=(-PROGRESS_BAR_WIDTH / 2, PROGRESS_BAR_Y),
            fillColor=PROGRESS_BAR_COLOR, lineColor=None
        )
        logging.info("PsychoPy window created.")
    except Exception as e:
        logging.exception("Error setting up PsychoPy window:")
        sys.exit(1)

    # 1) Create marker outlet
    try:
        marker_info = StreamInfo(
            MARKER_STREAM_NAME, 
            "Markers", 
            1, 0, "string",
            "motor_imagery_markers"
        )
        marker_outlet = StreamOutlet(marker_info)
        logging.info("Marker stream created.")
    except Exception as e:
        logging.exception("Failed to create LSL Marker stream:")
        sys.exit(1)
    
    # 2) Start data collector thread (feeds EEG to neurofeedback processor)
    stop_event = threading.Event()
    collector = LSLDataCollector(stop_event, f"{SESSION_NAME}_neurofeedback", neurofeedback_processor)
    collector.start()
    
    time.sleep(2)
    
    # 3) Run the experiment
    run_motor_imagery_experiment(marker_outlet, win, instruction, progress_bar_track, progress_bar_fill, neurofeedback_processor)
    
    # 4) Stop the collector thread
    logging.info("Experiment complete. Stopping data collector thread...")
    stop_event.set()
    collector.join()
    
    logging.info(f"Data saved to: {collector.output_csv}")
    logging.info("All processes complete. Exiting script.")

if __name__ == "__main__":
    main()
