"""
fft_features.py — Frequency-domain features via 2D FFT.

Detects periodic display structures (pixel grids, refresh lines) that appear
in photos of screens but not in real-world photos.

Features extracted (~12):
    - Radial energy profile (8 bins)
    - Peak count in magnitude spectrum
    - Dominant frequency
    - Spectral entropy
    - High-frequency energy ratio
"""

import numpy as np
from scipy import ndimage

import config


def _radial_profile(magnitude: np.ndarray, n_bins: int) -> np.ndarray:
    """Compute radial energy profile from centered magnitude spectrum."""
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2

    # Distance of each pixel from center
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)

    max_radius = min(cy, cx)
    bin_edges = np.linspace(0, max_radius, n_bins + 1)
    profile = np.zeros(n_bins, dtype=np.float64)

    for i in range(n_bins):
        mask = (dist >= bin_edges[i]) & (dist < bin_edges[i + 1])
        if mask.any():
            profile[i] = magnitude[mask].mean()

    return profile


def _spectral_entropy(magnitude: np.ndarray) -> float:
    """Shannon entropy of the normalized magnitude spectrum."""
    flat = magnitude.ravel()
    total = flat.sum()
    if total < 1e-10:
        return 0.0
    p = flat / total
    p = p[p > 0]
    return -np.sum(p * np.log2(p))


def extract(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Extract FFT-based frequency features from a grayscale image.

    Args:
        rgb:  (H, W, 3) float32 — unused, kept for interface consistency.
        gray: (H, W)    float32 — grayscale image in [0, 1].

    Returns:
        1-D np.ndarray of features.
    """
    n_bins = config.FFT_RADIAL_BINS
    peak_thresh = config.FFT_PEAK_THRESHOLD

    # 2D FFT → shift zero-frequency to center
    f_transform = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f_transform)
    magnitude = np.abs(f_shift)

    # Log transform for better dynamic range (avoid log(0))
    log_mag = np.log1p(magnitude)

    # --- Radial energy profile ---
    radial = _radial_profile(log_mag, n_bins)

    # --- Peak count ---
    # Suppress DC component
    h, w = log_mag.shape
    cy, cx = h // 2, w // 2
    log_mag_no_dc = log_mag.copy()
    log_mag_no_dc[cy - 2:cy + 3, cx - 2:cx + 3] = 0

    threshold = peak_thresh * log_mag_no_dc.max() if log_mag_no_dc.max() > 0 else 0
    # Find local maxima
    local_max = ndimage.maximum_filter(log_mag_no_dc, size=5)
    peaks = (log_mag_no_dc == local_max) & (log_mag_no_dc > threshold)
    peak_count = float(peaks.sum())

    # --- Dominant frequency ---
    # Distance of strongest peak from center
    if peak_count > 0:
        peak_coords = np.argwhere(peaks)
        distances = np.sqrt((peak_coords[:, 0] - cy) ** 2 +
                            (peak_coords[:, 1] - cx) ** 2)
        dominant_freq = float(distances.min())  # closest strong peak
    else:
        dominant_freq = 0.0

    # --- Spectral entropy ---
    entropy = _spectral_entropy(magnitude)

    # --- High-frequency energy ratio ---
    max_radius = min(cy, cx)
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    hf_mask = dist > (max_radius * 0.5)
    total_energy = magnitude.sum()
    hf_energy = magnitude[hf_mask].sum() if total_energy > 0 else 0
    hf_ratio = float(hf_energy / total_energy) if total_energy > 0 else 0.0

    features = np.concatenate([
        radial,                           # 8 values
        [peak_count],                     # 1
        [dominant_freq],                  # 1
        [entropy],                        # 1
        [hf_ratio],                       # 1
    ])  # Total: 12

    return features.astype(np.float32)


def feature_names() -> list[str]:
    """Return ordered list of feature names for interpretability."""
    n_bins = config.FFT_RADIAL_BINS
    names = [f"fft_radial_bin_{i}" for i in range(n_bins)]
    names += ["fft_peak_count", "fft_dominant_freq", "fft_spectral_entropy",
              "fft_hf_energy_ratio"]
    return names
