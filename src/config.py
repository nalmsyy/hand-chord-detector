from pathlib import Path


# Root project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Camera
CAMERA_INDEX = 0
CAMERA_WIDTH = 960
CAMERA_HEIGHT = 540
FULLSCREEN = True

# Paths
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

ROOT_DATASET_PATH = DATA_DIR / "root_landmarks.csv"
QUALITY_DATASET_PATH = DATA_DIR / "quality_landmarks.csv"

ROOT_MODEL_PATH = MODELS_DIR / "root_model.pkl"
QUALITY_MODEL_PATH = MODELS_DIR / "quality_model.pkl"

# MediaPipe settings
MAX_NUM_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.6
MODEL_COMPLEXITY = 0


# Prediction settings
CONFIDENCE_THRESHOLD = 0.60
SMOOTHING_WINDOW = 3

# Audio settings
ENABLE_AUDIO = True
AUDIO_COOLDOWN_SECONDS = 0.3
STABLE_CHORD_FRAMES = 2

# Display
WINDOW_NAME_LANDMARK = "Hand Chord Detector - Landmark Test"
WINDOW_NAME_CHORD = "Hand Chord Detector - Realtime Chord"