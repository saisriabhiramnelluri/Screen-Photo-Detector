"""
fusion.py — Feature concatenation, scaling, and optional selection.

Takes classical features + CNN embedding, normalizes with StandardScaler,
and optionally applies mutual-information-based feature selection.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif, SelectKBest

import config

logger = logging.getLogger("screen_detector.fusion")


class FeatureFusion:
    """
    Manages feature normalization and optional selection.

    Workflow:
        1. fit(X_train, y_train) — fit scaler (and optionally selector)
        2. transform(X) — normalize (and optionally select)
        3. save() / load() — persist/restore artifacts
    """

    def __init__(
        self,
        use_selection: bool = False,
        n_select: Optional[int] = None,
    ):
        self.use_selection = use_selection
        self.n_select = n_select
        self.scaler = StandardScaler()
        self.selector: Optional[SelectKBest] = None
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FeatureFusion":
        """
        Fit the scaler (and optional selector) on training data.

        Args:
            X: (N, D) feature matrix.
            y: (N,)   binary labels.

        Returns:
            self
        """
        logger.info("Fitting feature fusion: %d samples, %d features", *X.shape)

        # Replace NaN/Inf with 0
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)

        if self.use_selection and self.n_select and self.n_select < X.shape[1]:
            logger.info("Selecting top %d features by mutual information", self.n_select)
            self.selector = SelectKBest(
                score_func=mutual_info_classif,
                k=self.n_select,
            )
            self.selector.fit(X_scaled, y)
            logger.info("Feature selection complete")

        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply fitted normalization (and optional selection).

        Args:
            X: (N, D) or (D,) feature vector(s).

        Returns:
            Transformed feature matrix/vector.
        """
        if not self._fitted:
            raise RuntimeError("FeatureFusion not fitted. Call fit() first.")

        single = X.ndim == 1
        if single:
            X = X.reshape(1, -1)

        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        X_scaled = self.scaler.transform(X)

        if self.selector is not None:
            X_scaled = self.selector.transform(X_scaled)

        return X_scaled.flatten() if single else X_scaled

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(X, y)
        return self.transform(X)

    def save(self, directory: Optional[Path] = None) -> None:
        """Save scaler and selector to disk."""
        directory = directory or config.MODELS_DIR
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.scaler, directory / "scaler.pkl")
        logger.info("Saved scaler to %s", directory / "scaler.pkl")

        if self.selector is not None:
            joblib.dump(self.selector, directory / "selector.pkl")
            logger.info("Saved selector to %s", directory / "selector.pkl")

        # Save metadata
        meta = {
            "use_selection": self.use_selection,
            "n_select": self.n_select,
            "n_features_in": int(self.scaler.n_features_in_),
        }
        with open(directory / "fusion_meta.json", "w") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, directory: Optional[Path] = None) -> "FeatureFusion":
        """Load a fitted FeatureFusion from disk."""
        directory = directory or config.MODELS_DIR
        directory = Path(directory)

        with open(directory / "fusion_meta.json", "r") as f:
            meta = json.load(f)

        obj = cls(
            use_selection=meta.get("use_selection", False),
            n_select=meta.get("n_select"),
        )
        obj.scaler = joblib.load(directory / "scaler.pkl")

        selector_path = directory / "selector.pkl"
        if selector_path.exists():
            obj.selector = joblib.load(selector_path)

        obj._fitted = True
        logger.info("Loaded FeatureFusion from %s (%d input features)",
                     directory, meta.get("n_features_in", -1))
        return obj
