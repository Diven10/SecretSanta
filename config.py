"""Centralized configuration for Secret Santa AR Gift."""

from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"
SFX_DIR = ASSETS_DIR / "sfx"

# MediaPipe official model URLs & local paths
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
FACE_MODEL_PATH = MODELS_DIR / "face_landmarker.task"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"

# Native 9:16 vertical canvas (Instagram Reel format)
CANVAS_WIDTH = 720
CANVAS_HEIGHT = 1280
TARGET_FPS = 30
CAMERA_INDEX = 0

# Hand tracking & pinch hysteresis thresholds
EMA_ALPHA = 0.35
PINCH_GRAB_PX = 35.0
PINCH_RELEASE_PX = 50.0

# Face tracking & smile unlock settings
SMILE_THRESHOLD = 0.42
SMILE_CHARGE_RATE = 0.55      # per second when smiling
SMILE_DECAY_RATE = 0.25       # per second when not smiling
SMILE_HOLD_SECONDS = 0.70     # hold at 100% before shattering padlock

# Gift box interaction thresholds
BOX_CENTER_X = CANVAS_WIDTH // 2
BOX_CENTER_Y = 855
RIBBON_PULL_PX = 150.0
LID_LIFT_PX = 120.0

# Gift 1: Santa Hat snap settings
HAT_SNAP_RADIUS_PX = 185.0
HAT_SCALE_MULTIPLIER = 1.92

# Gift 2: Neon Sparkler Wand settings
SPARKLER_MAX_POINTS = 140
SPARKLER_FADE_SECONDS = 4.5

# Gift 3: Gold Scratch-Off Voucher settings
VOUCHER_WIDTH = 500
VOUCHER_HEIGHT = 230
VOUCHER_CENTER = (CANVAS_WIDTH // 2, 855)
SCRATCH_BRUSH_RADIUS = 30

# Gift 4: Movie Date Invite settings
NO_REPEL_RADIUS_PX = 110.0

# Customizable copy
APP_TITLE = "SECRET SANTA AR GIFT"
VOUCHER_TEXT = "1x FREE POPCORN & SNACKS"
VOUCHER_SUBTEXT = "Redeemable on movie night • Valid forever"
DATE_PROMPT = "Movie Date This Weekend?"
CONFIRMED_TEXT = "SEAT RESERVED — DATE LOCKED IN"
CONFIRMED_SUBTEXT = "Row G • Seats 12 & 13 • Popcorn Included"

# Palette (BGR for OpenCV, RGB/RGBA tuples clearly labeled)
COLOR_GOLD_RGB = (255, 215, 102)
COLOR_CRIMSON_RGB = (220, 48, 72)
COLOR_CREAM_RGB = (255, 248, 236)
COLOR_MINT_RGB = (92, 240, 185)
COLOR_ROSE_RGB = (255, 118, 152)
COLOR_CYAN_RGB = (102, 230, 255)
COLOR_DARK_CARD_RGBA = (18, 16, 28, 215)
