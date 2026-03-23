"""
LSL data collector for adaptive neurofeedback.
Merges EEG + markers, writes to CSV. Same format as data_collection_neurofeedback.
"""
import csv
import os
import time
import threading
from datetime import datetime
from collections import deque

from pylsl import StreamInlet, StreamOutlet, StreamInfo, resolve_byprop, local_clock

from pathlib import Path
from .config import (
    DATA_FOLDER,
    EEG_STREAM_NAME,
    MARKER_STREAM_NAME,
    EEG_CHANNELS,
    MARKER_BASELINE,
)

MERGE_THRESHOLD = 0.002
POLL_SLEEP = 0.001


class AdaptiveDataCollector(threading.Thread):
    """Collects EEG + markers, writes CSV. Feeds EEG to optional processor."""
    def __init__(self, stop_event, session_name, processor=None, write_csv=True, output_dir=None, demo_mode=False):
        super().__init__()
        self.stop_event = stop_event
        self.eeg_buffer = deque()
        self.marker_buffer = deque()
        self.processor = processor
        self.write_csv = write_csv
        self.demo_mode = demo_mode
        out_dir = Path(output_dir) if output_dir else DATA_FOLDER
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_csv = str(out_dir / f"{session_name}_{ts}.csv")
        self.eeg_inlet = None
        self.marker_inlet = None
        self.clock_offset = 0.0

    def resolve_streams(self):
        if not self.demo_mode:
            eeg_streams = resolve_byprop("name", EEG_STREAM_NAME, timeout=10)
            if not eeg_streams:
                eeg_streams = resolve_byprop("type", "EEG", timeout=10)
            if not eeg_streams:
                raise RuntimeError("No EEG stream found. Set demo_mode=True to test without hardware.")
            self.eeg_inlet = StreamInlet(eeg_streams[0], max_buflen=360)
            self.clock_offset = self.eeg_inlet.time_correction()
        else:
            self.eeg_inlet = None
            # clock_offset set below when marker_inlet exists (for merge alignment)

        if self.write_csv:
            marker_streams = resolve_byprop("name", MARKER_STREAM_NAME, timeout=10)
            if not marker_streams:
                raise RuntimeError(f"No marker stream '{MARKER_STREAM_NAME}'")
            self.marker_inlet = StreamInlet(marker_streams[0], max_buflen=360)
            # Demo: use LSL clock for EEG so merge works (markers use LSL time)
            if self.demo_mode:
                self.clock_offset = self.marker_inlet.time_correction()
        else:
            self.marker_inlet = None

    def run(self):
        self.resolve_streams()
        f = open(self.output_csv, "w", newline="") if self.write_csv else None
        try:
            if f:
                writer = csv.writer(f)
                writer.writerow(["lsl_timestamp"] + EEG_CHANNELS + ["marker"])
            while not self.stop_event.is_set():
                if self.demo_mode:
                    sample_eeg = [0.0] * 8
                    ts_eeg = local_clock()  # Match LSL marker time for merge
                    if self.write_csv:
                        self.eeg_buffer.append((ts_eeg, sample_eeg))
                    if self.processor:
                        self.processor.add_sample(sample_eeg)
                else:
                    if self.write_csv:
                        sample_eeg, ts_eeg = self.eeg_inlet.pull_sample(timeout=0.0)
                        if sample_eeg is not None and ts_eeg is not None:
                            self.eeg_buffer.append((ts_eeg, sample_eeg))
                            if self.processor:
                                self.processor.add_sample(sample_eeg)
                    else:
                        # NF phase: pull all available samples to avoid dropping any
                        chunk, _ = self.eeg_inlet.pull_chunk(max_samples=120, timeout=0.0)
                        for sample_eeg in chunk:
                            if self.processor and len(sample_eeg) >= 8:
                                self.processor.add_sample(sample_eeg[:8])
                if self.write_csv:
                    sample_marker, ts_marker = self.marker_inlet.pull_sample(timeout=0.0)
                    if sample_marker is not None and ts_marker is not None:
                        adj = ts_marker - self.clock_offset
                        self.marker_buffer.append((adj, str(sample_marker[0])))
                    merge_thresh = 0.1 if self.demo_mode else MERGE_THRESHOLD  # Wider in demo for clock jitter
                    while self.eeg_buffer and self.marker_buffer:
                        ts_e, eeg = self.eeg_buffer[0]
                        ts_m, m = self.marker_buffer[0]
                        if abs(ts_m - ts_e) < merge_thresh:
                            writer.writerow([ts_e] + list(eeg) + [m])
                            self.eeg_buffer.popleft()
                            self.marker_buffer.popleft()
                        elif ts_m < ts_e:
                            writer.writerow([ts_m] + [""] * len(EEG_CHANNELS) + [m])
                            self.marker_buffer.popleft()
                        else:
                            writer.writerow([ts_e] + list(eeg) + [""])
                            self.eeg_buffer.popleft()
                elif self.marker_inlet:
                    self.marker_inlet.pull_sample(timeout=0.0)
                time.sleep(POLL_SLEEP)
            if self.write_csv and (self.eeg_buffer or self.marker_buffer):
                mth = 0.1 if self.demo_mode else MERGE_THRESHOLD
                while self.eeg_buffer or self.marker_buffer:
                    if self.eeg_buffer and self.marker_buffer:
                        ts_e, eeg = self.eeg_buffer[0]
                        ts_m, m = self.marker_buffer[0]
                        if abs(ts_m - ts_e) < mth:
                            writer.writerow([ts_e] + list(eeg) + [m])
                            self.eeg_buffer.popleft()
                            self.marker_buffer.popleft()
                        elif ts_m < ts_e:
                            writer.writerow([ts_m] + [""] * len(EEG_CHANNELS) + [m])
                            self.marker_buffer.popleft()
                        else:
                            writer.writerow([ts_e] + list(eeg) + [""])
                            self.eeg_buffer.popleft()
                    elif self.eeg_buffer:
                        ts_e, eeg = self.eeg_buffer.popleft()
                        writer.writerow([ts_e] + list(eeg) + [""])
                    else:
                        ts_m, m = self.marker_buffer.popleft()
                        writer.writerow([ts_m] + [""] * len(EEG_CHANNELS) + [m])
        finally:
            if f:
                f.close()
