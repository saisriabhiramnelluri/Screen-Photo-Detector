"""
calibration.py — Probability calibration for the classifier.

Trains a calibration model (Platt scaling or isotonic regression) on a
held-out set so that predict.py outputs honest, calibrated probabilities.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

import config

logger = logging.getLogger("screen_detector.calibration")


class ProbabilityCalibrator:
    """
    Calibrates raw classifier probabilities to produce well-calibrated outputs.

    Supports:
        - 'isotonic': Isotonic regression (non-parametric, more flexible)
        - 'sigmoid':  Platt scaling (logistic regression on log-odds)
    """

    def __init__(self, method: str = None):
        self.method = method or config.CALIBRATION_METHOD
        self._model = None
        self._fitted = False

    def fit(self, raw_probs: np.ndarray, true_labels: np.ndarray) -> "ProbabilityCalibrator":
        """
        Fit the calibration model.

        Args:
            raw_probs:   (N,) raw probabilities from the classifier.
            true_labels: (N,) binary labels (0 or 1).

        Returns:
            self
        """
        logger.info("Fitting probability calibrator (method=%s) on %d samples",
                     self.method, len(raw_probs))

        if self.method == "isotonic":
            self._model = IsotonicRegression(
                y_min=0.0, y_max=1.0, out_of_bounds="clip"
            )
            self._model.fit(raw_probs, true_labels)

        elif self.method == "sigmoid":
            # Platt scaling: logistic regression on raw probabilities
            self._model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
            self._model.fit(raw_probs.reshape(-1, 1), true_labels)

        else:
            raise ValueError(f"Unknown calibration method: {self.method}")

        self._fitted = True
        return self

    def calibrate(self, raw_probs: np.ndarray) -> np.ndarray:
        """
        Calibrate raw probabilities.

        Args:
            raw_probs: (N,) or scalar — raw probabilities.

        Returns:
            Calibrated probabilities, same shape as input.
        """
        if not self._fitted:
            raise RuntimeError("Calibrator not fitted. Call fit() first.")

        scalar = np.isscalar(raw_probs) or (isinstance(raw_probs, np.ndarray) and raw_probs.ndim == 0)
        if scalar:
            raw_probs = np.array([float(raw_probs)])

        if self.method == "isotonic":
            calibrated = self._model.predict(raw_probs)
        elif self.method == "sigmoid":
            calibrated = self._model.predict_proba(raw_probs.reshape(-1, 1))[:, 1]
        else:
            calibrated = raw_probs

        # Clip to [0, 1] for safety
        calibrated = np.clip(calibrated, 0.0, 1.0)

        return float(calibrated[0]) if scalar else calibrated

    def save(self, path: Optional[Path] = None) -> None:
        """Save calibrator to disk."""
        path = path or config.CALIBRATOR_PATH
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump({
            "method": self.method,
            "model": self._model,
        }, path)
        logger.info("Saved calibrator to %s", path)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ProbabilityCalibrator":
        """Load calibrator from disk."""
        path = path or config.CALIBRATOR_PATH
        data = joblib.load(path)

        obj = cls(method=data["method"])
        obj._model = data["model"]
        obj._fitted = True
        logger.info("Loaded calibrator from %s (method=%s)", path, obj.method)
        return obj
