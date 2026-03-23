"""
Configuration for adaptive neurofeedback system.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_FOLDER = PROJECT_ROOT / "data_collection" / "data" / "EthanAdaptiveNF"
# Or use existing: DATA_FOLDER = PROJECT_ROOT / "data_collection" / "data" / "PietteEthanBCI"

SAMPLE_RATE = 250
# Window length: shorter = more sensitive/faster, longer = more stable
EPOCH_WINDOW_SEC = 0.5  # 0.5 for more sensitivity (faster response, noisier)
EPOCH_SAMPLES = int(SAMPLE_RATE * EPOCH_WINDOW_SEC)
BASELINE_DURATION_SEC = 10.0
MARKER_REST = "0"
MARKER_MI = "1"
MARKER_BASELINE = "2"
EEG_STREAM_NAME = "EEG_BCI"
MARKER_STREAM_NAME = "MotorImageryMarkers"
EEG_CHANNELS = [f"Ch{i}" for i in range(1, 9)]

# Data collection: min epochs per class before training
MIN_EPOCHS_PER_CLASS = 100
# Trial duration: random between these (seconds)
TRIAL_DURATION_MIN = 2
TRIAL_DURATION_MAX = 8
CUE_DELAY_SEC = 0.2  # delay after word flash before ball moves
INTER_TRIAL_INTERVAL = 0  # 0 = continuous, no black screen between trials

# Collection mode: "cued" = MI/Rest words, discrete trials; "continuous_nf" = NF-style ball, hold SPACE for MI
COLLECTION_MODE = "continuous_nf"  # Ball responsive to signal, data collected as it happens

# Sensitivity: lower threshold = easier to trigger MI; higher smoothing = faster response
SENSITIVITY_THRESHOLD = 0.35  # Lower = more sensitive (0.35 works better for alpha/ERD)
PREDICTOR_SMOOTHING_ALPHA = 0.4  # Higher = faster ball response (0.2–0.5)

# In-game tuning (sliders): Reference = prob value we treat as 0 (fixes saturation at 100%)
# Baseline = alpha baseline multiplier (higher = need more power drop for same ERD)

# Alpha/ERD neurofeedback (first trials, no classifier yet)
NUM_ALPHA_NF = 1  # First N neurofeedback phases use alpha power; after that use trained model
ALPHA_BAND = (8.0, 12.0)
FEEDBACK_CHANNEL = 1  # C3
ERD_GAIN = 3.5  # Higher = more sensitive to ERD (bar/ball responds to smaller power drops)
SMOOTHING_ALPHA = 0.25  # Higher = faster response to ERD changes

# Ball physics
GROUND_Y = 500
AIR_Y = 150
BALL_RADIUS = 20
GRAVITY = 0.5
LIFT_SPEED_MAX = 12  # ball speed (analogous to data_collection_neurofeedback)
RANDOM_SEED = 42
