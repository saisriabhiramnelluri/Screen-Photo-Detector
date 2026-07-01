"""
lbp.py — Local Binary Pattern texture features.

LBP captures micro-texture patterns. Screen photos exhibit highly regular,
repeating textures from the pixel grid, which produce distinctive LBP
histogram shapes compared to natural textures.

Features extracted (~78):
    - Normalized LBP histogram at radii {1, 2, 3} (26 uniform bins each)
"""

import numpy as np
from skimage.feature import local_binary_pattern

import config


def extract(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Extract LBP histogram features at multiple radii.

    Args:
        rgb:  (H, W, 3) float32 — unused.
        gray: (H, W)    float32 — grayscale image in [0, 1].

    Returns:
        1-D np.ndarray of concatenated normalized histograms.
    """
    radii = config.LBP_RADII
    method = config.LBP_METHOD

    # Convert to uint8 for skimage LBP
    gray_uint8 = (gray * 255).astype(np.uint8)

    all_hists = []

    for radius in radii:
        n_points = 8 * radius  # Standard: 8 points per unit radius

        lbp = local_binary_pattern(gray_uint8, n_points, radius, method=method)

        # For 'uniform' method, number of bins = n_points + 2
        n_bins = n_points + 2
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins),
                               density=True)
        all_hists.append(hist)

    features = np.concatenate(all_hists).astype(np.float32)
    return features


def feature_names() -> list[str]:
    names = []
    for radius in config.LBP_RADII:
        n_points = 8 * radius
        n_bins = n_points + 2
        for b in range(n_bins):
            names.append(f"lbp_r{radius}_bin{b}")
    return names
