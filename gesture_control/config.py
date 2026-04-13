import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
DATA_DIR         = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR     = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR    = os.path.join(DATA_DIR, "processed")
MODELS_DIR       = os.path.join(BASE_DIR, "models")
LOGS_DIR         = os.path.join(BASE_DIR, "logs")
MODEL_PATH       = os.path.join(MODELS_DIR, "gesture_classifier.pkl")
LABEL_PATH       = os.path.join(MODELS_DIR, "label_encoder.pkl")

# ─── Camera (🔥 STABILITY BOOST) ──────────────────────────────────────────────
CAMERA_INDEX     = 0

# Lower resolution = better FPS + stable tracking
FRAME_WIDTH      = 640
FRAME_HEIGHT     = 480
TARGET_FPS       = 30


# ─── MediaPipe Hand Detection (🔥 RELAXED FOR CONSISTENCY) ────────────────────
MP_MAX_HANDS              = 2     # need 2 for both-hands-up toggle gesture
MP_DETECTION_CONFIDENCE   = 0.5   # ↓ was 0.7 (too strict)
MP_TRACKING_CONFIDENCE    = 0.5   # ↓ was 0.6
MP_MODEL_COMPLEXITY       = 0     # ↓ lighter model = faster


# ─── Gesture Classification ───────────────────────────────────────────────────
PINCH_THRESHOLD       = 0.07   # slightly relaxed

# 🔥 Prevent flickering gestures
GESTURE_COOLDOWN      = 0.6
SWIPE_COOLDOWN        = 1.0
SCREENSHOT_COOLDOWN   = 2.5

SWIPE_MIN_DISPLACEMENT = 0.18


# ─── Cursor Control (🔥 SMOOTHER + LESS JITTER) ──────────────────────────────
CURSOR_SMOOTHING_ALPHA  = 0.4   # ↑ faster response
KALMAN_PROCESS_NOISE    = 5e-3  # ↑ quicker adaptation
KALMAN_MEASURE_NOISE    = 2e-1  # ↑ smoother movement

CURSOR_DEAD_ZONE        = 0.01  # ignore tiny shakes
SCREEN_MARGIN_FRAC      = 0.05


# ─── Volume Control ───────────────────────────────────────────────────────────
VOLUME_SENSITIVITY      = 2.0


# ─── Drag / Select ────────────────────────────────────────────────────────────
DRAG_COOLDOWN           = 0.0   # continuous gesture, no cooldown


# ─── UI Feedback ──────────────────────────────────────────────────────────────
SHOW_LANDMARKS          = True
SHOW_GESTURE_LABEL      = True
SHOW_FPS                = True
SHOW_MODE_INDICATOR     = True

LANDMARK_COLOUR         = (0, 255, 128)
CONNECTION_COLOUR       = (128, 255, 0)
LABEL_BG_COLOUR         = (30, 30, 30)
LABEL_TEXT_COLOUR       = (255, 255, 255)
ACTIVE_COLOUR           = (0, 220, 80)
INACTIVE_COLOUR         = (60, 60, 60)


# ─── Gesture Labels ───────────────────────────────────────────────────────────
GESTURE_LABELS = [
    "open_palm",
    "closed_fist",
    "pinch",
    "two_finger_scroll",
    "hand_rotation",
    "swipe_left",
    "swipe_right",
    "thumbs_up",
    "peace_sign",
    "both_hands_up",
    "index_point",
    "none",
]


# ─── ML Model ────────────────────────────────────────────────────────────────
NUM_LANDMARKS           = 21
LANDMARK_DIMS           = 3
FEATURE_SIZE            = NUM_LANDMARKS * LANDMARK_DIMS

ML_TEST_SIZE            = 0.2
ML_RANDOM_STATE         = 42
ML_CV_FOLDS             = 5


# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL               = "INFO"
LOG_PERFORMANCE         = True