"""
Preprocess and epoch EEG data for right-hand motor imagery classification.
Used by bci_app/adaptive_neurofeedback trainer.

Preprocessing: notch 60 Hz, bandpass 0.5-45 Hz. Optional: CAR, ASR, Autoreject.
  - Notch at 60 Hz
  - Bandpass 0.5-45 Hz
  - Common Average Referencing (CAR)
  - ASR (Artifact Subspace Reconstruction) - optional
  - Autoreject for epoch-level artifact rejection - optional

Supports both raw data schemas:
1) Event-marker schema: lsl_timestamp, marker
2) Continuous-label schema: Timestamp, Label
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import signal

# Optional: ASR and Autoreject
try:
    from meegkit import asr as meegkit_asr
    HAS_ASR = True
except ImportError:
    HAS_ASR = False
try:
    import mne
    from autoreject import AutoReject
    HAS_AUTOREJECT = True
except ImportError:
    HAS_AUTOREJECT = False

# ========== CONFIGURATION ==========
SAMPLE_RATE = 250  # Hz
CHANNELS = [f"Ch{i}" for i in range(1, 9)]

# --- Preprocessing toggles (opt in/out for ablation) ---
USE_NOTCH = True
USE_BANDPASS = True
USE_CAR = False
USE_ASR = False
USE_AUTOREJECT = False

# Filter parameters (when enabled)
NOTCH_FREQ = 60.0
NOTCH_Q = 30
BANDPASS_LOW = 0.5
BANDPASS_HIGH = 45.0

# ASR parameters
ASR_CALIBRATION_SEC = 20
ASR_BLOCK_SIZE = 100

# MNE channel names for Autoreject (matches Session7Challenge CHANNEL_TO_INDEX order)
MNE_CHANNELS = ["O1", "C3", "F3", "Fp1", "F4", "Fp2", "C4", "O2"]

# Marker-based epoching (neurofeedback: 3 s trials, baseline marker 2 at start)
EVENT_MARKER_EPOCH_SAMPLES = 750  # 3 s at 250 Hz (trial duration)
BASELINE_DURATION_SEC = 10.0  # baseline period at start (marker 2)
USE_MARKER2_BASELINE = True  # use global baseline from marker 2; else per-epoch -1 to 0
MARKER_EPOCH_START = -1.0
MARKER_EPOCH_END = 3.0
BASELINE_START = -1.0
BASELINE_END = 0.0

# Continuous-label epoching (matches main)
DEFAULT_WINDOW_SEC = 1.0
DEFAULT_STEP_SEC = 0.10
DEFAULT_OFFSET_SEC = 0.25
AUTO_TUNE_CONTINUOUS_WINDOWS = False
WINDOW_CANDIDATES = [
    (0.5, 0.25, 0.25),
    (0.75, 0.25, 0.25),
    (1.0, 0.25, 0.25),
    (1.0, 0.5, 0.25),
    (1.0, 0.25, 0.0),
    (1.25, 0.5, 0.0),
]

SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR.parent / "data_collection" / "data"

# Session filter: None = all sessions, or e.g. (7,) for Session07 only
SESSIONS = (7,)
# ===================================


@dataclass
class SessionData:
    file_name: str
    schema: str
    signal_data: np.ndarray  # (n_channels, n_samples)
    timestamps: np.ndarray   # (n_samples,)
    labels: np.ndarray       # marker or continuous labels


def list_session_files(data_dir: Path, sessions: tuple[int, ...] | None = None) -> list[Path]:
    """Load session files. If sessions is None, load all PietteEthan_Session*.csv files."""
    if sessions is not None:
        csv_files = []
        for sess in sessions:
            csv_files.extend(sorted(data_dir.glob(f"PietteEthan_Session{sess:02d}*.csv")))
        csv_files = sorted(csv_files)
    else:
        csv_files = sorted(data_dir.glob("PietteEthan_Session*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No session files found in {data_dir}")
    print(f"Found {len(csv_files)} file(s): {[f.name for f in csv_files]}")
    return csv_files


def detect_schema(df: pd.DataFrame) -> tuple[str, str, str]:
    """Return: (schema_name, timestamp_col, label_col)"""
    cols = set(df.columns)
    if {"lsl_timestamp", "marker"}.issubset(cols):
        return "event_marker", "lsl_timestamp", "marker"
    if {"Timestamp", "Label"}.issubset(cols):
        return "continuous_label", "Timestamp", "Label"
    raise ValueError(
        "Unsupported data schema. Expected either "
        "('lsl_timestamp','marker') or ('Timestamp','Label'). "
        f"Columns seen: {sorted(df.columns.tolist())}"
    )


def preprocess_single_session(csv_file: Path) -> SessionData:
    """Lucas denoising: notch, bandpass 0.5-45, CAR, optional ASR."""
    if csv_file.stat().st_size == 0:
        raise ValueError(f"{csv_file.name}: file is empty (0 bytes)")
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        raise ValueError(f"{csv_file.name}: {e}") from e
    schema, timestamp_col, label_col = detect_schema(df)

    for ch in CHANNELS:
        df[ch] = pd.to_numeric(df[ch], errors="coerce")
    df[timestamp_col] = pd.to_numeric(df[timestamp_col], errors="coerce")
    df[label_col] = pd.to_numeric(df[label_col], errors="coerce")

    required = CHANNELS + [timestamp_col]
    if schema == "continuous_label":
        required.append(label_col)

    df = df.dropna(subset=required).reset_index(drop=True)
    if len(df) == 0:
        raise ValueError(f"{csv_file.name} has no valid rows after cleaning.")

    timestamps = df[timestamp_col].values.astype(float)
    timestamps = timestamps - timestamps[0]

    data = df[CHANNELS].values.T.astype(float)  # (n_channels, n_samples)

    # 1) Notch at 60 Hz (optional)
    if USE_NOTCH:
        b_notch, a_notch = signal.iirnotch(NOTCH_FREQ, NOTCH_Q, SAMPLE_RATE)
        data = signal.filtfilt(b_notch, a_notch, data, axis=1)

    # 2) Bandpass (optional)
    if USE_BANDPASS:
        sos = signal.butter(
            4,
            [BANDPASS_LOW, BANDPASS_HIGH],
            btype="band",
            fs=SAMPLE_RATE,
            output="sos",
        )
        data = signal.sosfiltfilt(sos, data, axis=1)

    # 3) Common Average Referencing (optional)
    if USE_CAR:
        data = data - np.mean(data, axis=0, keepdims=True)

    # 4) ASR (optional)
    if HAS_ASR and USE_ASR:
        n_calib = min(int(ASR_CALIBRATION_SEC * SAMPLE_RATE), data.shape[1] // 2)
        calib_data = data[:, :n_calib]
        asr = meegkit_asr.ASR(sfreq=SAMPLE_RATE, blocksize=ASR_BLOCK_SIZE, method="euclid")
        asr.fit(calib_data)
        data = asr.transform(data)
    elif not USE_ASR:
        pass  # skip ASR
    # else: HAS_ASR=False, skip

    labels = df[label_col].values.astype(float)
    print(
        f"  {csv_file.name}: schema={schema}, samples={data.shape[1]}, "
        f"unique_labels={sorted(pd.Series(labels).dropna().unique().tolist())}"
    )
    return SessionData(
        file_name=csv_file.name,
        schema=schema,
        signal_data=data,
        timestamps=timestamps,
        labels=labels,
    )


def contiguous_runs(labels_int: np.ndarray) -> list[tuple[int, int, int]]:
    """Return list of (start_idx, end_idx, label), end exclusive."""
    starts = np.r_[0, np.where(np.diff(labels_int) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(labels_int)]
    return [(int(s), int(e), int(labels_int[s])) for s, e in zip(starts, ends)]


def _get_baseline_epochs_for_session(
    sess: SessionData,
    epoch_samples: int,
    baseline_duration_sec: float = BASELINE_DURATION_SEC,
) -> list[np.ndarray]:
    """
    Extract 3 baseline epochs per session from the 10 s window: 0-3s, 3-6s, 6-9s.
    Returns list of (n_channels, epoch_samples) to match MI/rest epoch length.
    """
    baseline_len = int(round(baseline_duration_sec * SAMPLE_RATE))
    if sess.signal_data.shape[1] < 9 * SAMPLE_RATE:  # need at least 9 s
        return []
    epochs = []
    for start_s in [0, 3, 6]:  # 0-3s, 3-6s, 6-9s
        start_idx = int(start_s * SAMPLE_RATE)
        end_idx = start_idx + epoch_samples
        if end_idx <= baseline_len:
            epochs.append(sess.signal_data[:, start_idx:end_idx].copy())
    return epochs


def extract_epochs_from_markers(
    session_data: Iterable[SessionData],
    t_start: float = MARKER_EPOCH_START,
    t_end: float = MARKER_EPOCH_END,
    baseline_start: float = BASELINE_START,
    baseline_end: float = BASELINE_END,
    window_after_marker_sec: float | None = None,
    epoch_samples: int | None = None,
    use_marker2_baseline: bool | None = None,
) -> tuple[dict[str, list[np.ndarray]], dict[str, list[int]]]:
    """
    Extract epochs from event markers.
    If window_after_marker_sec is set (e.g. 1.0), extract only 0 to that many seconds
    after marker. If epoch_samples is set (e.g. 750), extract that many samples from 0.
    When use_marker2_baseline=True, use marker 2 (baseline) at session start for correction.
    """
    use_m2 = use_marker2_baseline if use_marker2_baseline is not None else USE_MARKER2_BASELINE
    epoch_samples = epoch_samples or EVENT_MARKER_EPOCH_SAMPLES

    epochs = {"MI": [], "rest": [], "baseline": []}
    meta = {
        "MI_segment_ids": [],
        "rest_segment_ids": [],
        "MI_file_ids": [],
        "rest_file_ids": [],
    }

    next_segment_id = 0
    sessions_list = list(session_data)
    # Baseline: 3 epochs per session (0-3s, 3-6s, 6-9s) from 10 s window
    if use_m2:
        for sess in sessions_list:
            bl_list = _get_baseline_epochs_for_session(sess, epoch_samples)
            epochs["baseline"].extend(bl_list)

    for sess_idx, sess in enumerate(sessions_list):
        marker_positions = np.where(~np.isnan(sess.labels))[0]
        marker_values = sess.labels[marker_positions]
        if len(marker_positions) > 0:
            marker_positions = marker_positions[:-1]
            marker_values = marker_values[:-1]

        for marker_idx, marker_val in zip(marker_positions, marker_values):
            if marker_val == 2.0:
                continue  # skip baseline marker
            if marker_val not in (0.0, 1.0):
                continue

            start_idx = marker_idx
            end_idx = start_idx + epoch_samples
            if start_idx < 0 or end_idx > sess.signal_data.shape[1]:
                continue

            # Raw epoch, no baseline subtraction (baseline used for ERD in pipeline)
            epoch = sess.signal_data[:, start_idx:end_idx].copy()

            key = "MI" if marker_val == 1.0 else "rest"
            epochs[key].append(epoch)
            meta[f"{key}_segment_ids"].append(next_segment_id + sess_idx * 100000)
            meta[f"{key}_file_ids"].append(sess_idx)
            next_segment_id += 1

    return epochs, meta


def extract_windows_from_continuous(
    session_data: Iterable[SessionData],
    window_sec: float,
    step_sec: float,
    offset_sec: float,
) -> tuple[dict[str, list[np.ndarray]], dict[str, list[int]]]:
    """Slice fixed windows from contiguous label runs."""
    win = int(round(window_sec * SAMPLE_RATE))
    step = max(1, int(round(step_sec * SAMPLE_RATE)))
    offset = int(round(offset_sec * SAMPLE_RATE))

    epochs = {"MI": [], "rest": []}
    meta = {
        "MI_segment_ids": [],
        "rest_segment_ids": [],
        "MI_file_ids": [],
        "rest_file_ids": [],
    }

    segment_global = 0
    for file_idx, sess in enumerate(session_data):
        labels_int = sess.labels.astype(int)
        runs = contiguous_runs(labels_int)

        for start, end, run_label in runs:
            run_len = end - start
            if run_label not in (0, 1):
                continue
            if run_len < offset + win:
                continue

            pos = start + offset
            last_start = end - win
            used = 0
            while pos <= last_start:
                epoch = sess.signal_data[:, pos:pos + win]
                epoch = epoch - np.mean(epoch, axis=1, keepdims=True)
                key = "MI" if run_label == 1 else "rest"
                epochs[key].append(epoch)
                meta[f"{key}_segment_ids"].append(segment_global)
                meta[f"{key}_file_ids"].append(file_idx)
                used += 1
                pos += step

            if used > 0:
                segment_global += 1

    return epochs, meta


def _quick_epoch_features(epochs_array: np.ndarray) -> np.ndarray:
    """Lightweight spectral features for window-structure scoring."""
    from scipy.signal import welch

    eps = 1e-12
    mu_band = (8, 13)
    beta_band = (13, 30)

    def bandpower(sig_1d: np.ndarray, band: tuple[float, float]) -> float:
        nperseg = min(len(sig_1d), SAMPLE_RATE // 2)
        if nperseg < 16:
            return 0.0
        freqs, pxx = welch(sig_1d, fs=SAMPLE_RATE, nperseg=nperseg)
        mask = (freqs >= band[0]) & (freqs <= band[1])
        if not np.any(mask):
            return 0.0
        return float(np.trapz(pxx[mask], freqs[mask]))

    n_epochs, n_ch, _ = epochs_array.shape
    feat = np.zeros((n_epochs, n_ch * 4 + 2))
    for i in range(n_epochs):
        row = []
        mu_vals = np.zeros(n_ch)
        beta_vals = np.zeros(n_ch)
        for ch in range(n_ch):
            mu = bandpower(epochs_array[i, ch, :], mu_band)
            beta = bandpower(epochs_array[i, ch, :], beta_band)
            mu_vals[ch] = mu
            beta_vals[ch] = beta
            row.extend([
                np.log10(mu + eps),
                np.log10(beta + eps),
                np.log10((mu + eps) / (beta + eps)),
                mu / (mu + beta + eps),
            ])
        c3, c4 = 1, 6
        row.extend([
            np.log10(mu_vals[c3] + eps) - np.log10(mu_vals[c4] + eps),
            np.log10(beta_vals[c3] + eps) - np.log10(beta_vals[c4] + eps),
        ])
        feat[i, :] = np.array(row)
    return feat


def score_window_structure(
    session_data: list[SessionData],
    window_sec: float,
    step_sec: float,
    offset_sec: float,
) -> float | None:
    """Group-aware CV score for a windowing config."""
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedGroupKFold, cross_validate
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception:
        return None

    epochs, meta = extract_windows_from_continuous(
        session_data=session_data,
        window_sec=window_sec,
        step_sec=step_sec,
        offset_sec=offset_sec,
    )
    if len(epochs["MI"]) == 0 or len(epochs["rest"]) == 0:
        return None

    X = np.concatenate(
        [np.array(epochs["rest"], dtype=float), np.array(epochs["MI"], dtype=float)],
        axis=0,
    )
    y = np.concatenate(
        [np.zeros(len(epochs["rest"]), dtype=int), np.ones(len(epochs["MI"]), dtype=int)],
        axis=0,
    )
    groups = np.concatenate(
        [
            np.array(meta["rest_segment_ids"], dtype=int),
            np.array(meta["MI_segment_ids"], dtype=int),
        ],
        axis=0,
    )
    if len(X) < 30:
        return None

    unique_groups = np.unique(groups)
    group_labels = np.array([y[np.where(groups == g)[0][0]] for g in unique_groups], dtype=int)
    class_group_counts = np.bincount(group_labels, minlength=2)
    min_class_groups = int(np.min(class_group_counts))
    if min_class_groups < 3:
        return None

    n_splits = min(3, min_class_groups)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    X_feat = _quick_epoch_features(X)

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=5000,
            random_state=42,
        ),
    )
    scores = cross_validate(
        model,
        X_feat,
        y,
        groups=groups,
        cv=cv,
        scoring={"bal_acc": "balanced_accuracy"},
        n_jobs=1,
        error_score=np.nan,
    )
    mean_bal = float(np.nanmean(scores["test_bal_acc"]))
    if np.isnan(mean_bal):
        return None
    return mean_bal


def choose_window_config(session_data: list[SessionData]) -> tuple[float, float, float]:
    if not AUTO_TUNE_CONTINUOUS_WINDOWS:
        return DEFAULT_WINDOW_SEC, DEFAULT_STEP_SEC, DEFAULT_OFFSET_SEC

    ranked: list[tuple[float, float, float, float]] = []
    for win_sec, step_sec, offset_sec in WINDOW_CANDIDATES:
        score = score_window_structure(session_data, win_sec, step_sec, offset_sec)
        if score is None:
            continue
        ranked.append((score, win_sec, step_sec, offset_sec))

    if not ranked:
        print(
            "Window tuning: no valid candidates scored. "
            "Falling back to default window settings."
        )
        return DEFAULT_WINDOW_SEC, DEFAULT_STEP_SEC, DEFAULT_OFFSET_SEC

    ranked.sort(reverse=True, key=lambda t: t[0])
    print("\nWindow-structure sweep (balanced accuracy):")
    for score, win_sec, step_sec, offset_sec in ranked:
        print(
            f"  score={score:.3f} | window={win_sec:.2f}s "
            f"step={step_sec:.2f}s offset={offset_sec:.2f}s"
        )
    _, best_win, best_step, best_offset = ranked[0]
    print(
        f"\nSelected window config: window={best_win:.2f}s, "
        f"step={best_step:.2f}s, offset={best_offset:.2f}s"
    )
    return best_win, best_step, best_offset


def apply_autoreject(
    epochs: dict[str, list[np.ndarray]],
    meta: dict[str, list[int]],
    tmin: float,
) -> tuple[dict[str, list[np.ndarray]], dict[str, list[int]]]:
    """Apply Autoreject; filter epochs and meta to keep only accepted epochs."""
    if not USE_AUTOREJECT:
        return epochs, meta
    if not HAS_AUTOREJECT:
        print("Skipping Autoreject (install mne and autoreject)")
        return epochs, meta

    print("\n=== Autoreject (artifact rejection) ===")
    labels_list = []
    all_epochs = []
    for ep in epochs["MI"]:
        all_epochs.append(ep)
        labels_list.append("MI")
    for ep in epochs["rest"]:
        all_epochs.append(ep)
        labels_list.append("rest")

    if not all_epochs:
        return epochs, meta

    X = np.array(all_epochs)
    n_epochs = X.shape[0]

    info = mne.create_info(MNE_CHANNELS, SAMPLE_RATE, ch_types="eeg")
    montage = mne.channels.make_standard_montage("standard_1020")
    info.set_montage(montage)
    epochs_mne = mne.EpochsArray(X, info, tmin=tmin, verbose=False)

    ar = AutoReject(
        n_interpolate=[1, 2, 3, 4],
        random_state=42,
        verbose=False,
        thresh_method="random_search",
    )
    result = ar.fit_transform(epochs_mne, return_log=True)
    epochs_clean = result[0]
    reject_log = result[1]

    n_bad = np.sum(reject_log.bad_epochs)
    print(f"Autoreject: rejected {n_bad}/{n_epochs} bad epochs")

    mi_clean = []
    rest_clean = []
    mi_seg = []
    rest_seg = []
    mi_fid = []
    rest_fid = []
    idx = 0
    mi_idx = 0
    rest_idx = 0
    has_file_ids = "MI_file_ids" in meta
    for i, lbl in enumerate(labels_list):
        if not reject_log.bad_epochs[i]:
            ep = epochs_clean.get_data()[idx]
            if lbl == "MI":
                mi_clean.append(ep)
                mi_seg.append(meta["MI_segment_ids"][mi_idx])
                if has_file_ids:
                    mi_fid.append(meta["MI_file_ids"][mi_idx])
                mi_idx += 1
            else:
                rest_clean.append(ep)
                rest_seg.append(meta["rest_segment_ids"][rest_idx])
                if has_file_ids:
                    rest_fid.append(meta["rest_file_ids"][rest_idx])
                rest_idx += 1
            idx += 1
        else:
            if lbl == "MI":
                mi_idx += 1
            else:
                rest_idx += 1

    out_epochs = {"MI": mi_clean, "rest": rest_clean}
    if "baseline" in epochs and epochs["baseline"]:
        out_epochs["baseline"] = epochs["baseline"]
    out_meta = {"MI_segment_ids": mi_seg, "rest_segment_ids": rest_seg}
    if has_file_ids:
        out_meta["MI_file_ids"] = mi_fid
        out_meta["rest_file_ids"] = rest_fid
    return out_epochs, out_meta


def main() -> tuple[dict[str, list[np.ndarray]], dict[str, list[int]], dict[str, float | str]]:
    print("=" * 72)
    print("EEG Preprocessing and Epoching Pipeline (Lucas)")
    print("=" * 72)

    print("\n=== Loading sessions ===")
    csv_files = list_session_files(DATA_DIR, sessions=SESSIONS)
    sessions = [preprocess_single_session(csv_file) for csv_file in csv_files]
    schemas = {s.schema for s in sessions}

    if len(schemas) == 1:
        schema = next(iter(schemas))
        print(f"\nDetected schema: {schema}")
        if schema == "event_marker":
            # 750 samples (3 s) per epoch, baseline from marker 2 at session start
            epochs, meta = extract_epochs_from_markers(
                sessions, epoch_samples=EVENT_MARKER_EPOCH_SAMPLES
            )
            metadata = {
                "schema": schema,
                "sample_rate": SAMPLE_RATE,
                "epoch_start": 0.0,
                "epoch_end": EVENT_MARKER_EPOCH_SAMPLES / SAMPLE_RATE,
                "window_sec": EVENT_MARKER_EPOCH_SAMPLES / SAMPLE_RATE,
                "window_step_sec": np.nan,
                "window_offset_sec": np.nan,
            }
            epochs, meta = apply_autoreject(epochs, meta, tmin=0.0)
        else:
            epochs = {"MI": [], "rest": [], "baseline": []}
            win_sec, step_sec, offset_sec = choose_window_config(sessions)
            ep, meta = extract_windows_from_continuous(
                session_data=sessions,
                window_sec=win_sec,
                step_sec=step_sec,
                offset_sec=offset_sec,
            )
            epochs["MI"] = ep["MI"]
            epochs["rest"] = ep["rest"]
            metadata = {
                "schema": schema,
                "sample_rate": SAMPLE_RATE,
                "epoch_start": offset_sec,
                "epoch_end": offset_sec + win_sec,
                "window_sec": win_sec,
                "window_step_sec": step_sec,
                "window_offset_sec": offset_sec,
            }
            epochs, meta = apply_autoreject(epochs, meta, tmin=0.0)
    else:
        # Mixed schemas: process each group and concatenate (1 s window for compatibility)
        print(f"\nMixed schemas: {schemas}. Processing each group with 1 s window.")
        all_epochs = {"MI": [], "rest": [], "baseline": []}
        all_meta = {"MI_segment_ids": [], "rest_segment_ids": [], "MI_file_ids": [], "rest_file_ids": []}
        segment_offset = 0
        file_offset = 0

        for schema in sorted(schemas):
            group = [s for s in sessions if s.schema == schema]
            print(f"\n--- Processing {schema}: {len(group)} file(s) ---")
            if schema == "event_marker":
                ep, m = extract_epochs_from_markers(
                    group, epoch_samples=EVENT_MARKER_EPOCH_SAMPLES
                )
                ep, m = apply_autoreject(ep, m, tmin=0.0)
            else:
                win_sec, step_sec, offset_sec = choose_window_config(group)
                ep, m = extract_windows_from_continuous(
                    session_data=group,
                    window_sec=win_sec,
                    step_sec=step_sec,
                    offset_sec=offset_sec,
                )
                ep, m = apply_autoreject(ep, m, tmin=0.0)

            for key in ("MI", "rest"):
                all_epochs[key].extend(ep[key])
            if "baseline" in ep and ep["baseline"] and not all_epochs["baseline"]:
                all_epochs["baseline"] = ep["baseline"]
                all_meta[f"{key}_segment_ids"].extend(
                    seg + segment_offset for seg in m[f"{key}_segment_ids"]
                )
                if "MI_file_ids" in m:
                    all_meta[f"{key}_file_ids"].extend(
                        fid + file_offset for fid in m[f"{key}_file_ids"]
                    )
                else:
                    for _ in ep[key]:
                        all_meta[f"{key}_file_ids"].append(file_offset)
            segment_offset = (
                max(
                    max(all_meta["MI_segment_ids"], default=0),
                    max(all_meta["rest_segment_ids"], default=0),
                )
                + 1
            )
            file_offset += len(group)

        epochs = all_epochs
        meta = all_meta
        metadata = {
            "schema": "mixed",
            "sample_rate": SAMPLE_RATE,
            "epoch_start": DEFAULT_OFFSET_SEC,
            "epoch_end": DEFAULT_OFFSET_SEC + DEFAULT_WINDOW_SEC,
            "window_sec": DEFAULT_WINDOW_SEC,
            "window_step_sec": DEFAULT_STEP_SEC,
            "window_offset_sec": DEFAULT_OFFSET_SEC,
        }

    print("\n=== Final Summary ===")
    for label in ("MI", "rest", "baseline"):
        n = len(epochs.get(label, []))
        if n > 0:
            print(f"{label}: {n} epochs, each shape {epochs[label][0].shape} (channels x samples)")
        else:
            print(f"{label}: 0 epochs")
    return epochs, meta, metadata


if __name__ == "__main__":
    epochs_dict, meta_dict, metadata = main()

    # Use session-specific filename when processing a subset
    if SESSIONS is not None and len(SESSIONS) == 1:
        output_file = SCRIPT_DIR / f"preprocessed_epochs_session{SESSIONS[0]:02d}.npz"
    else:
        output_file = SCRIPT_DIR / "preprocessed_epochs.npz"
    print(f"\nSaving epochs to {output_file} ...")

    mi = np.array(epochs_dict["MI"], dtype=float) if epochs_dict["MI"] else np.empty((0, len(CHANNELS), 0))
    rest = np.array(epochs_dict["rest"], dtype=float) if epochs_dict["rest"] else np.empty((0, len(CHANNELS), 0))
    baseline = np.array(epochs_dict["baseline"], dtype=float) if epochs_dict.get("baseline") else np.empty((0, len(CHANNELS), 0))

    np.savez(
        output_file,
        MI=mi,
        rest=rest,
        baseline=baseline,
        MI_segment_ids=np.array(meta_dict.get("MI_segment_ids", []), dtype=int),
        rest_segment_ids=np.array(meta_dict.get("rest_segment_ids", []), dtype=int),
        MI_file_ids=np.array(meta_dict.get("MI_file_ids", []), dtype=int),
        rest_file_ids=np.array(meta_dict.get("rest_file_ids", []), dtype=int),
        sample_rate=float(metadata["sample_rate"]),
        epoch_start=float(metadata["epoch_start"]),
        epoch_end=float(metadata["epoch_end"]),
        window_sec=float(metadata["window_sec"]),
        window_step_sec=float(metadata["window_step_sec"]) if metadata["window_step_sec"] == metadata["window_step_sec"] else np.nan,
        window_offset_sec=float(metadata["window_offset_sec"]) if metadata["window_offset_sec"] == metadata["window_offset_sec"] else np.nan,
        schema=str(metadata["schema"]),
    )
    print("Done.")
