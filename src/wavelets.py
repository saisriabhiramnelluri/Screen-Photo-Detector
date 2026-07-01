"""
wavelets.py — Multi-scale wavelet decomposition features.

Wavelet decomposition separates an image into approximation (LL) and detail
(LH, HL, HH) sub-bands at multiple scales. Screen images tend to have
different energy distributions across these sub-bands compared to real photos.

Features extracted (~12):
    - Energy of LL, LH, HL, HH at each decomposition level (3 levels × 4 sub-bands)
"""

import numpy as np
import pywt

import config


def extract(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Extract wavelet decomposition energy features.

    Args:
        rgb:  (H, W, 3) float32 — unused.
        gray: (H, W)    float32 — grayscale image in [0, 1].

    Returns:
        1-D np.ndarray of features (4 per level × n_levels).
    """
    wavelet = config.WAVELET_NAME
    levels = config.WAVELET_LEVELS

    # Multi-level 2D wavelet decomposition
    coeffs = pywt.wavedec2(gray, wavelet, level=levels)

    features = []

    # coeffs[0] = LL at the coarsest level
    # coeffs[i] = (LH, HL, HH) at level i (1-indexed from coarsest)
    ll_energy = float(np.mean(coeffs[0] ** 2))
    features.append(ll_energy)

    for level_idx in range(1, len(coeffs)):
        lh, hl, hh = coeffs[level_idx]
        features.append(float(np.mean(lh ** 2)))  # LH energy
        features.append(float(np.mean(hl ** 2)))  # HL energy
        features.append(float(np.mean(hh ** 2)))  # HH energy

    # Total: 1 (LL) + 3 × n_levels (LH, HL, HH per level)
    # For 3 levels: 1 + 9 = 10
    # Add ratios: HH-to-LL ratio at each level for extra discrimination
    for level_idx in range(1, len(coeffs)):
        _, _, hh = coeffs[level_idx]
        hh_energy = float(np.mean(hh ** 2))
        ratio = hh_energy / max(ll_energy, 1e-10)
        features.append(ratio)

    # Total: 10 + 3 = 13 features for 3 levels

    return np.array(features, dtype=np.float32)


def feature_names() -> list[str]:
    levels = config.WAVELET_LEVELS
    names = ["wavelet_LL_energy"]
    for lv in range(1, levels + 1):
        names.extend([
            f"wavelet_L{lv}_LH_energy",
            f"wavelet_L{lv}_HL_energy",
            f"wavelet_L{lv}_HH_energy",
        ])
    for lv in range(1, levels + 1):
        names.append(f"wavelet_L{lv}_HH_LL_ratio")
    return names
