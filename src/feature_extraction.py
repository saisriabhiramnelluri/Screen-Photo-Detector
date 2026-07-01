"""
feature_extraction.py — Feature extraction orchestrator.

Calls all enabled feature modules and concatenates their outputs into a
single feature vector with named features for interpretability.
"""

import logging
import time

import numpy as np

import config
from src import (
    fft_features,
    moire,
    wavelets,
    lbp,
    glcm,
    jpeg_features,
    noise,
    edge_features,
    hsv_features,
    color_features,
)

logger = logging.getLogger("screen_detector.features")

# Registry of classical feature modules (order matters for consistency)
_CLASSICAL_MODULES = [
    ("fft", fft_features),
    ("moire", moire),
    ("wavelets", wavelets),
    ("lbp", lbp),
    ("glcm", glcm),
    ("jpeg", jpeg_features),
    ("noise", noise),
    ("edges", edge_features),
    ("hsv", hsv_features),
    ("color", color_features),
]


def extract_classical(rgb: np.ndarray, gray: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """
    Extract all enabled classical (handcrafted) features.

    Args:
        rgb:  (H, W, 3) float32 in [0, 1].
        gray: (H, W)    float32 in [0, 1].

    Returns:
        features: 1-D np.ndarray
        names:    list of feature names (same length as features)
    """
    all_features = []
    all_names = []

    for key, module in _CLASSICAL_MODULES:
        if not config.FEATURES_ENABLED.get(key, True):
            continue

        try:
            t0 = time.perf_counter()
            feats = module.extract(rgb, gray)
            elapsed = time.perf_counter() - t0
            names = module.feature_names()

            if len(feats) != len(names):
                logger.warning(
                    "Feature count mismatch in '%s': %d features vs %d names",
                    key, len(feats), len(names),
                )
                # Pad or truncate names
                if len(names) < len(feats):
                    names += [f"{key}_unnamed_{i}" for i in range(len(names), len(feats))]
                else:
                    names = names[:len(feats)]

            all_features.append(feats)
            all_names.extend(names)
            logger.debug("  %-12s: %3d features in %.1f ms", key, len(feats), elapsed * 1000)

        except Exception as exc:
            logger.error("Feature extraction failed for '%s': %s", key, exc)
            # Return zeros to maintain consistent vector length
            n = len(module.feature_names())
            all_features.append(np.zeros(n, dtype=np.float32))
            all_names.extend(module.feature_names())

    if all_features:
        features = np.concatenate(all_features)
    else:
        features = np.array([], dtype=np.float32)

    return features, all_names


def extract_all(
    rgb: np.ndarray,
    gray: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """
    Extract all features (classical only).

    Args:
        rgb:  (H, W, 3) float32 in [0, 1].
        gray: (H, W)    float32 in [0, 1].

    Returns:
        features: 1-D np.ndarray (204 features)
        names:    list of feature names
    """
    features, names = extract_classical(rgb, gray)
    logger.info("Total features extracted: %d", len(features))
    return features, names


def get_all_feature_names() -> list[str]:
    """Return the full ordered list of feature names (without extracting)."""
    names = []
    for key, module in _CLASSICAL_MODULES:
        if config.FEATURES_ENABLED.get(key, True):
            names.extend(module.feature_names())
    return names
