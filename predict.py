"""
predict.py — Single-image inference entry point.

Usage:
    python predict.py image.jpg
    → 0.873421

The output is a single float: calibrated probability that the image is a
photo-of-a-screen (1 = screen, 0 = real).

Exit codes:
    0 — success
    1 — error (invalid input, missing model, etc.)
"""

import sys
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import joblib

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.utils import setup_logging

logger = logging.getLogger("screen_detector.predict")

# ---------------------------------------------------------------------------
# Singleton artifact cache
# ---------------------------------------------------------------------------
_artifacts_loaded = False
_classifier = None
_classifier_type = None
_fusion = None
_calibrator = None


def _load_artifacts() -> None:
    """Load all model artifacts (cached after first call)."""
    global _artifacts_loaded, _classifier, _classifier_type, _fusion, _calibrator

    if _artifacts_loaded:
        return

    from src.fusion import FeatureFusion
    from src.calibration import ProbabilityCalibrator

    # Load classifier
    if not config.CLASSIFIER_PATH.exists():
        raise FileNotFoundError(
            f"Classifier not found at {config.CLASSIFIER_PATH}. "
            "Run train.py first."
        )

    # Import ensemble class so pickle can find it
    from src.ensemble import ManualEnsemble  # noqa: F401

    clf_data = joblib.load(config.CLASSIFIER_PATH)
    _classifier_type = clf_data["type"]
    _classifier = clf_data["model"]

    # Load fusion (scaler)
    _fusion = FeatureFusion.load()

    # Load calibrator
    _calibrator = ProbabilityCalibrator.load()

    # Check if CNN was used during training
    train_config_path = config.TRAIN_CONFIG_PATH
    if train_config_path.exists():
        import json
        with open(train_config_path) as f:
            tc = json.load(f)
        config.FEATURES_ENABLED["cnn"] = tc.get("cnn_enabled", False)

    _artifacts_loaded = True
    logger.info("All model artifacts loaded successfully")


def predict(image_path: str | Path) -> float:
    """
    Predict the probability that an image is a photo-of-a-screen.

    Args:
        image_path: Path to the input image.

    Returns:
        float in [0, 1]: calibrated probability (1 = screen, 0 = real).
    """
    _load_artifacts()

    from src.preprocess import preprocess
    from src.feature_extraction import extract_all

    # 1. Preprocess
    rgb, gray = preprocess(image_path)

    # 2. Extract features (classical only)
    features, _ = extract_all(rgb, gray)

    # 3. Normalize
    features_scaled = _fusion.transform(features)

    # 4. Predict with classifier
    if _classifier_type == "lightgbm":
        raw_prob = _classifier.predict(features_scaled.reshape(1, -1))[0]
    else:  # random_forest, ensemble, catboost — all have predict_proba
        raw_prob = _classifier.predict_proba(features_scaled.reshape(1, -1))[0][1]

    # 5. Calibrate
    calibrated_prob = _calibrator.calibrate(np.array([raw_prob]))[0]

    return float(np.clip(calibrated_prob, 0.0, 1.0))


def main() -> int:
    """CLI entry point."""
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>", file=sys.stderr)
        return 1

    image_path = sys.argv[1]

    # Minimal logging for CLI use
    setup_logging(logging.WARNING)

    try:
        prob = predict(image_path)
        print(f"{prob:.6f}")
        return 0
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
