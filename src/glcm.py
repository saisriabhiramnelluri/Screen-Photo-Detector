"""
glcm.py — Gray-Level Co-occurrence Matrix texture features.

GLCM captures spatial relationships between pixel intensities. Screen photos
have different co-occurrence statistics due to the regular pixel grid structure.

Features extracted (~40):
    - Contrast, energy, correlation, homogeneity, dissimilarity
    - At distances {1, 3} and angles {0°, 45°, 90°, 135°}
"""

import numpy as np
from skimage.feature import graycomatrix, graycoprops

import config


def extract(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Extract GLCM texture features.

    Args:
        rgb:  (H, W, 3) float32 — unused.
        gray: (H, W)    float32 — grayscale image in [0, 1].

    Returns:
        1-D np.ndarray of GLCM features.
    """
    distances = config.GLCM_DISTANCES
    angles = config.GLCM_ANGLES
    levels = config.GLCM_LEVELS
    properties = ["contrast", "energy", "correlation", "homogeneity", "dissimilarity"]

    # Quantize to fewer gray levels for speed and robustness
    gray_quantized = (gray * (levels - 1)).astype(np.uint8)

    # Compute GLCM
    glcm = graycomatrix(
        gray_quantized,
        distances=distances,
        angles=angles,
        levels=levels,
        symmetric=True,
        normed=True,
    )

    features = []
    for prop in properties:
        values = graycoprops(glcm, prop)  # shape: (n_distances, n_angles)
        features.extend(values.ravel().tolist())

    return np.array(features, dtype=np.float32)


def feature_names() -> list[str]:
    distances = config.GLCM_DISTANCES
    angles_deg = [0, 45, 90, 135]
    properties = ["contrast", "energy", "correlation", "homogeneity", "dissimilarity"]
    names = []
    for prop in properties:
        for d in distances:
            for a in angles_deg:
                names.append(f"glcm_{prop}_d{d}_a{a}")
    return names
