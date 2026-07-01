"""
noise.py — Noise estimation features.

Screen photos tend to have different noise characteristics than real photos
due to the display's light emission, pixel structure, and gamma curves.

Features extracted (~4):
    - Median filter noise variance
    - Median filter noise entropy
    - Wavelet-based noise variance (MAD of HH coefficients)
    - Wavelet-based noise entropy
"""

import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import entropy as sp_entropy
import pywt


import config


def _noise_stats(residual: np.ndarray) -> tuple[float, float]:
    """Compute variance and entropy of a noise residual."""
    variance = float(np.var(residual))

    # Entropy of the residual distribution
    hist, _ = np.histogram(residual.ravel(), bins=64, density=True)
    hist = hist[hist > 0]
    ent = float(sp_entropy(hist, base=2))

    return variance, ent


def extract(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Estimate noise characteristics using median filtering and wavelets.

    Args:
        rgb:  (H, W, 3) float32 — unused.
        gray: (H, W)    float32 — grayscale image in [0, 1].

    Returns:
        1-D np.ndarray of 4 features.
    """
    kernel = config.NOISE_MEDIAN_KERNEL

    # --- Median filter residual ---
    filtered = median_filter(gray, size=kernel)
    median_residual = gray - filtered
    med_var, med_ent = _noise_stats(median_residual)

    # --- Wavelet-based noise estimation ---
    # Use the HH (diagonal detail) coefficients at the finest scale
    coeffs = pywt.dwt2(gray, "haar")
    _, (_, _, hh) = coeffs

    # Robust noise estimation via Median Absolute Deviation
    # σ ≈ MAD / 0.6745  (for Gaussian noise)
    mad = float(np.median(np.abs(hh - np.median(hh))))
    wav_var = (mad / 0.6745) ** 2 if mad > 0 else 0.0

    wav_ent = _noise_stats(hh)[1]

    features = np.array([med_var, med_ent, wav_var, wav_ent], dtype=np.float32)
    return features


def feature_names() -> list[str]:
    return [
        "noise_median_variance", "noise_median_entropy",
        "noise_wavelet_variance", "noise_wavelet_entropy",
    ]
