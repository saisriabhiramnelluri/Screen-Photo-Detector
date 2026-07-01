"""
config.py — Central configuration for the Screen Photo Fraud Detector.

Single source of truth for all paths, hyperparameters, and feature settings.
Import this module anywhere to access configuration values.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
REAL_DIR = DATA_DIR / "real"
SCREEN_DIR = DATA_DIR / "screen"
MODELS_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "report"
FIGURES_DIR = REPORT_DIR / "figures"

# Ensure directories exist
for d in [DATA_DIR, REAL_DIR, SCREEN_DIR, MODELS_DIR, REPORT_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Serialized model artifacts
SCALER_PATH = MODELS_DIR / "scaler.pkl"
CLASSIFIER_PATH = MODELS_DIR / "classifier.pkl"
CALIBRATOR_PATH = MODELS_DIR / "calibrator.pkl"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.json"
TRAIN_CONFIG_PATH = MODELS_DIR / "train_config.json"

# Optional dataset manifest
MANIFEST_PATH = DATA_DIR / "manifest.csv"

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
IMAGE_SIZE = 512          # Resize to IMAGE_SIZE x IMAGE_SIZE
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Feature Extraction — Toggles
# ---------------------------------------------------------------------------
FEATURES_ENABLED = {
    "fft": True,
    "moire": True,
    "wavelets": True,
    "lbp": True,
    "glcm": True,
    "jpeg": True,
    "noise": True,
    "edges": True,
    "hsv": True,
    "color": True,
    "cnn": False,          # Disabled — overfits on small datasets
}

# ---------------------------------------------------------------------------
# FFT Features
# ---------------------------------------------------------------------------
FFT_RADIAL_BINS = 8       # Number of radial energy bins
FFT_PEAK_THRESHOLD = 0.3  # Threshold for peak detection (fraction of max)

# ---------------------------------------------------------------------------
# Wavelet Features
# ---------------------------------------------------------------------------
WAVELET_NAME = "haar"
WAVELET_LEVELS = 3

# ---------------------------------------------------------------------------
# LBP Features
# ---------------------------------------------------------------------------
LBP_RADII = [1, 2, 3]
LBP_METHOD = "uniform"

# ---------------------------------------------------------------------------
# GLCM Features
# ---------------------------------------------------------------------------
GLCM_DISTANCES = [1, 3]
GLCM_ANGLES = [0, 0.785398, 1.5708, 2.35619]  # 0, 45, 90, 135 degrees
GLCM_LEVELS = 64  # Quantization levels for GLCM (reduce from 256 for speed)

# ---------------------------------------------------------------------------
# JPEG Artifact Features
# ---------------------------------------------------------------------------
JPEG_QUALITY = 90  # Quality level for recompression test

# ---------------------------------------------------------------------------
# Noise Features
# ---------------------------------------------------------------------------
NOISE_MEDIAN_KERNEL = 3

# ---------------------------------------------------------------------------
# Edge Features
# ---------------------------------------------------------------------------
CANNY_LOW = 50
CANNY_HIGH = 150
EDGE_ORIENTATION_BINS = 8

# ---------------------------------------------------------------------------
# Color Features
# ---------------------------------------------------------------------------
COLOR_HIST_BINS = 16

# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
CALIBRATION_METHOD = "sigmoid"       # "isotonic" or "sigmoid" (Platt)
CALIBRATION_FRACTION = 0.2

# ---------------------------------------------------------------------------
# Dataset Splitting
# ---------------------------------------------------------------------------
VAL_FRACTION = 0.15    # Validation fraction
TEST_FRACTION = 0.20   # Test fraction

# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------
BENCHMARK_WARMUP = 5
BENCHMARK_ITERATIONS = 100

# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
LABEL_REAL = 0
LABEL_SCREEN = 1
LABEL_NAMES = {0: "real", 1: "screen"}
