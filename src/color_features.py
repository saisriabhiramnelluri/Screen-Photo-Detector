"""
color_features.py — RGB color histogram features.

Normalized color histograms capture the overall color distribution.
Screen images tend to have different color gamuts and distributions
compared to real-world photos.

Features extracted (~48):
    - 16-bin normalized histogram per RGB channel (16 × 3 = 48)
"""

import numpy as np

import config


def extract(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Extract normalized RGB color histograms.

    Args:
        rgb:  (H, W, 3) float32 in [0, 1].
        gray: (H, W)    float32 — unused.

    Returns:
        1-D np.ndarray of 48 features.
    """
    n_bins = config.COLOR_HIST_BINS
    features = []

    for ch in range(3):  # R, G, B
        channel = rgb[:, :, ch].ravel()
        hist, _ = np.histogram(channel, bins=n_bins, range=(0.0, 1.0), density=True)
        # Normalize to sum to 1 (density=True gives probability density, not probability)
        hist = hist / (hist.sum() + 1e-10)
        features.extend(hist.tolist())

    return np.array(features, dtype=np.float32)


def feature_names() -> list[str]:
    n_bins = config.COLOR_HIST_BINS
    channels = ["red", "green", "blue"]
    return [f"color_{ch}_bin{b}" for ch in channels for b in range(n_bins)]
