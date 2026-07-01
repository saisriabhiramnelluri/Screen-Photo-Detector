"""
moire.py — Moiré pattern detection via band-pass FFT filtering.

Moiré fringes arise from interference between the camera sensor grid and the
display pixel grid. They appear as periodic peaks in the frequency domain that
are absent in real-world photos.

Features extracted (~3):
    - Number of periodic peaks (in band-pass region)
    - Mean peak intensity
    - Periodicity score (ratio of peak energy to background)
"""

import numpy as np
from scipy import ndimage


def extract(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Detect moiré patterns using band-pass FFT analysis.

    Args:
        rgb:  (H, W, 3) float32 — unused.
        gray: (H, W)    float32 — grayscale image in [0, 1].

    Returns:
        1-D np.ndarray of 3 features.
    """
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    max_radius = min(cy, cx)

    # 2D FFT
    f_shift = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.abs(f_shift)
    log_mag = np.log1p(magnitude)

    # Suppress DC component
    log_mag[cy - 3:cy + 4, cx - 3:cx + 4] = 0

    # --- Band-pass mask ---
    # Moiré typically appears in mid-to-high frequencies
    # Band: 10% to 45% of max radius
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    band_mask = (dist > max_radius * 0.10) & (dist < max_radius * 0.45)

    band_spectrum = log_mag * band_mask

    # --- Detect peaks in band-pass region ---
    if band_spectrum.max() < 1e-10:
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)

    threshold = 0.4 * band_spectrum.max()
    local_max = ndimage.maximum_filter(band_spectrum, size=7)
    peaks = (band_spectrum == local_max) & (band_spectrum > threshold) & band_mask

    n_peaks = float(peaks.sum())

    # --- Mean peak intensity ---
    if n_peaks > 0:
        mean_peak_intensity = float(band_spectrum[peaks].mean())
    else:
        mean_peak_intensity = 0.0

    # --- Periodicity score ---
    # Ratio of peak energy to mean background energy in the band
    band_values = band_spectrum[band_mask]
    background_mean = float(band_values.mean()) if band_values.size > 0 else 1e-10
    periodicity_score = mean_peak_intensity / max(background_mean, 1e-10)

    features = np.array([
        n_peaks,
        mean_peak_intensity,
        periodicity_score,
    ], dtype=np.float32)

    return features


def feature_names() -> list[str]:
    return ["moire_n_peaks", "moire_mean_peak_intensity", "moire_periodicity_score"]
