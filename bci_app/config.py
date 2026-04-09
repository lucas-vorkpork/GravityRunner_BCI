"""
Config for adaptive BCI flow: collection → train → NF → game.
Run: python -m bci_app.run

Params aligned with adaptive_neurofeedback (0.5s window, symmetric control).
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

# --- Session data ---
ADAPTIVE_SESSION_FOLDER = PROJECT_ROOT / "data_collection" / "data" / "BIG_MOMENT1"
ADAPTIVE_SOURCE_FOLDER = PROJECT_ROOT / "data_collection" / "data" / "EthanAdaptiveNF"
ADAPTIVE_SKIP_COLLECTION_IF_SOURCE = True
ADAPTIVE_DEMO_MODE = False

# --- Epoch/window ---
SAMPLE_RATE = 250
ADAPTIVE_EPOCH_WINDOW_SEC = 0.5
ADAPTIVE_EPOCH_SAMPLES = int(SAMPLE_RATE * ADAPTIVE_EPOCH_WINDOW_SEC)  # 125

# --- Ball / NF ---
ADAPTIVE_LIFT_SPEED = 12  # NF phase & game
ADAPTIVE_COLLECTION_LIFT_SPEED = 6  # Data collection only
ADAPTIVE_SMOOTHING_ALPHA = 0.4

# --- Training ---
ADAPTIVE_MIN_EPOCHS_PER_CLASS = 100
ADAPTIVE_MODEL_CANDIDATES = ["fbcsp", "erd", "alpha"]

# --- Inference (InferenceEngine defaults) ---
FBCSP_WINDOW_SAMPLES = ADAPTIVE_EPOCH_SAMPLES
DETECTION_CONFIDENCE_THRESHOLD = 0.5
SMOOTHING_ALPHA = ADAPTIVE_SMOOTHING_ALPHA
USE_ASYMMETRIC_SMOOTHING = False
SMOOTHING_ALPHA_RISE = SMOOTHING_ALPHA
SMOOTHING_ALPHA_FALL = SMOOTHING_ALPHA

# --- Game difficulty ---
GAME_SPEED_INITIAL = 2
GAME_SPEED_INCREMENT = 0.0005
OBSTACLE_FREQUENCY_INITIAL = 3000  # ms between obstacles
OBSTACLE_FREQUENCY_MIN = 1000

# --- Pong tuning ---
# These values are passed to ui/pong_ui.py GameManager(game_params=...)
PONG_WINNING_SCORE = 7
PONG_PLAYER_FALL_SPEED = 6.0
PONG_PLAYER_LIFT_SPEED = 12.0
PONG_AI_SPEED = 3
PONG_BALL_SPEED_X = 7.0
PONG_BALL_SPEED_Y = 4.5
