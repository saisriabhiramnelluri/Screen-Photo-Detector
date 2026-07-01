"""
hsv_features.py — HSV color space statistical features.

Screen images have distinctive color properties: limited saturation range,
specific hue distributions from display backlighting, and unnatural value
(brightness) uniformity.

Features extracted (~15):
    - Per channel (H, S, V): mean, variance, skewness, kurtosis, entropy
"""

import numpy as np
from scipy.stats import skew, kurtosis, entropy as sp_entropy
import cv2


def _channel_stats(channel: np.ndarray) -> list[float]:
    """Compute mean, variance, skewness, kurtosis, entropy for one channel."""
    flat = channel.ravel()
    m = float(np.mean(flat))
    v = float(np.var(flat))

    # skew/kurtosis return NaN for constant channels (zero variance)
    s = float(skew(flat))
    if np.isnan(s):
        s = 0.0
    k = float(kurtosis(flat))
    if np.isnan(k):
        k = 0.0

    # Entropy from histogram
    hist, _ = np.histogram(flat, bins=64, density=True)
    hist = hist[hist > 0]
    e = float(sp_entropy(hist, base=2))

    return [m, v, s, k, e]


def extract(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Extract HSV color space statistics.

    Args:
        rgb:  (H, W, 3) float32 in [0, 1].
        gray: (H, W)    float32 — unused.

    Returns:
        1-D np.ndarray of 15 features (5 stats × 3 channels).
    """
    # Convert to HSV using OpenCV
    # cv2 expects uint8 for proper HSV conversion
    rgb_uint8 = (rgb * 255).astype(np.uint8)
    hsv = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2HSV)
    hsv_float = hsv.astype(np.float32)

    # Normalize channels to [0, 1] for consistent statistics
    # H: [0, 180] in OpenCV → normalize by 180
    # S: [0, 255] → normalize by 255
    # V: [0, 255] → normalize by 255
    h_channel = hsv_float[:, :, 0] / 180.0
    s_channel = hsv_float[:, :, 1] / 255.0
    v_channel = hsv_float[:, :, 2] / 255.0

    features = []
    features.extend(_channel_stats(h_channel))
    features.extend(_channel_stats(s_channel))
    features.extend(_channel_stats(v_channel))

    return np.array(features, dtype=np.float32)


def feature_names() -> list[str]:
    stats = ["mean", "variance", "skewness", "kurtosis", "entropy"]
    channels = ["hue", "saturation", "value"]
    return [f"hsv_{ch}_{st}" for ch in channels for st in stats]
