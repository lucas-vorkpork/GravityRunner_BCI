from pylsl import StreamInlet, StreamOutlet, StreamInfo, resolve_byprop, local_clock
from psychopy import visual, core, event
import numpy as np
import pandas as pd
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
SESSION_NAME = 'PietteEthan_Session06'
TRIAL_DURATION = 3.0   # seconds
INTER_TRIAL_INTERVAL = 5.0   # seconds (black screen between every trial)
NUM_TRIALS_PER_CLASS = 10    # MI and Rest each
EEG_STREAM_NAME = 'EEG_BCI'  # LSL stream name
MARKER_STREAM_NAME = 'MotorImageryMarkers'
EEG_CHANNELS = [f"Ch{i}" for i in range(1, 9)]  # Ch1-Ch8
MERGE_THRESHOLD = 0.002  # seconds for timestamp alignment
POLL_SLEEP = 0.001

# Marker codes: 0 = Rest, 1 = Motor Imagery (MI), 2 = Baseline
MARKER_REST = "0"
MARKER_MI = "1"
MARKER_BASELINE = "2"
BASELINE_DURATION = 10.0  # seconds

# Makes directories if they don't exist
os.makedirs(DATA_SAVE_DIR, exist_ok=True)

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
    """
    def __init__(self, stop_event, session_name):
        super().__init__()
        self.stop_event = stop_event
        self.eeg_buffer = deque()
        self.marker_buffer = deque()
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
                    except Exception as e:
                        logging.exception("Error pulling EEG sample:")
                    
                    # Pull marker samples
                    try:
                        sample_marker, ts_marker = self.marker_inlet.pull_sample(timeout=0.0)
                        if sample_marker is not None and ts_marker is not None:
                            # Adjust marker timestamp by clock offset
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
                
                # Flush remaining data after stop
                logging.info("Stop event set. Flushing remaining data...")
                self.flush_remaining(writer)
        except Exception as e:
            logging.exception("Exception in data collector run loop:")
        finally:
            logging.info(f"Data collection stopped. Data saved to {self.output_csv}")

###############################################################################
#                        EXPERIMENT LOGIC
###############################################################################
def run_motor_imagery_experiment(marker_outlet):
    """Run the motor imagery experiment with marker stream."""
    # PsychoPy setup
    try:
        win = visual.Window(
            fullscr=False, 
            size=(1280, 800), 
            winType='pyglet',
            waitBlanking=False, 
            color='black'
        )
        instruction = visual.TextStim(win, text='', height=0.1, color='white')
        logging.info("PsychoPy window created.")
    except Exception as e:
        logging.exception("Error setting up PsychoPy window:")
        sys.exit(1)

    # Instructions screen
    instruction.text = """Welcome to the Motor Imagery experiment.

First, you will see a 10-second baseline period. Stay relaxed and avoid movement or mental imagery during this time.

Then you will see either:
 • A black screen (Rest) — relax and do not imagine movement
 • "Motor imagery" text — imagine slowly raising your right arm and extending it outwards

Trials appear in randomized order. Focus on the instruction shown during each trial.

Press SPACE to begin or ESC to quit."""
    instruction.height = 0.07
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

    # Baseline period (10 s) — marker "2"
    instruction.text = "Baseline — stay relaxed"
    instruction.height = 0.08
    win.callOnFlip(lambda: marker_outlet.push_sample([MARKER_BASELINE]))
    instruction.draw()
    win.flip()
    logging.info("Baseline started (marker=2)")
    timer = core.Clock()
    while timer.getTime() < BASELINE_DURATION:
        instruction.draw()
        win.flip()
        if 'escape' in event.getKeys():
            logging.info("Experiment manually stopped.")
            win.close()
            return
    instruction.height = 0.07

    # Generate trial labels (0=Rest, 1=MI) with max 2 consecutive repeats
    rng = np.random.default_rng()
    
    # Keep shuffling until we get a valid sequence (no more than 2 in a row)
    max_attempts = 1000
    for attempt in range(max_attempts):
        labels = rng.permutation(np.repeat([0, 1], NUM_TRIALS_PER_CLASS)).tolist()
        
        # Check if sequence is valid (no more than 2 consecutive same trials)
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
        marker_code = MARKER_MI if label == 1 else MARKER_REST  # "1" for MI, "0" for rest
        logging.info(f"Trial {idx}/{len(labels)}: {trial_type} (marker={marker_code})")

        # Rest: black screen. MI: "Motor imagery" text
        if label == 1:
            instruction.text = "Motor imagery"
        else:
            instruction.text = ""  # Black screen (nothing drawn)

        # Send marker at flip; marker: "1" = MI, "0" = Rest
        win.callOnFlip(lambda code=marker_code: marker_outlet.push_sample([code]))
        instruction.draw()
        win.flip()
        logging.info(f"  -> Sent marker: {marker_code}")

        # Trial duration
        timer = core.Clock()
        while timer.getTime() < TRIAL_DURATION:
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
    logging.info("Starting Motor Imagery BCI experiment.")
    
    # 1) Create marker outlet FIRST (before collector starts looking for it)
    try:
        marker_info = StreamInfo(
            MARKER_STREAM_NAME, 
            "Markers", 
            1, 
            0, 
            "string",  # Markers: "0" = Rest, "1" = MI, "2" = Baseline
            "motor_imagery_markers"
        )
        marker_outlet = StreamOutlet(marker_info)
        logging.info("Marker stream created.")
    except Exception as e:
        logging.exception("Failed to create LSL Marker stream:")
        sys.exit(1)
    
    # 2) Start data collector thread (now marker stream exists)
    stop_event = threading.Event()
    collector = LSLDataCollector(stop_event, SESSION_NAME)
    collector.start()
    
    # Give collector time to connect to both streams
    time.sleep(2)
    
    # 3) Run the experiment (stimulus presentation + markers)
    run_motor_imagery_experiment(marker_outlet)
    
    # 4) Stop the collector thread gracefully
    logging.info("Experiment complete. Stopping data collector thread...")
    stop_event.set()
    collector.join()
    
    logging.info(f"Data saved to: {collector.output_csv}")
    logging.info("All processes complete. Exiting script.")

if __name__ == "__main__":
    main()
