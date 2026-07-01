"""
edge_features.py — Edge density and orientation features.

Screen images may exhibit different edge characteristics due to the display
bezel, screen glare boundaries, and the pixel grid structure.

Features extracted (~12):
    - Edge density (fraction of edge pixels)
    - Horizontal edge ratio
    - Vertical edge ratio
    - Laplacian variance (sharpness measure)
    - Edge orientation histogram (8 bins)
"""

import numpy as np
import cv2

import config


def extract(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Extract edge-based features.

    Args:
        rgb:  (H, W, 3) float32 — unused.
        gray: (H, W)    float32 — grayscale image in [0, 1].

    Returns:
        1-D np.ndarray of features.
    """
    low = config.CANNY_LOW
    high = config.CANNY_HIGH
    n_orient_bins = config.EDGE_ORIENTATION_BINS

    # Convert to uint8 for OpenCV
    gray_uint8 = (gray * 255).astype(np.uint8)

    # --- Canny edge detection ---
    edges = cv2.Canny(gray_uint8, low, high)
    total_pixels = gray.shape[0] * gray.shape[1]
    edge_pixels = np.count_nonzero(edges)
    edge_density = float(edge_pixels / total_pixels)

    # --- Sobel gradients for orientation analysis ---
    sobel_x = cv2.Sobel(gray_uint8, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_uint8, cv2.CV_64F, 0, 1, ksize=3)

    magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    orientation = np.arctan2(sobel_y, sobel_x)  # Range: [-π, π]

    # Only consider pixels with significant gradient
    mag_threshold = magnitude.mean() + magnitude.std()
    strong_mask = magnitude > mag_threshold

    if strong_mask.any():
        strong_x = np.abs(sobel_x[strong_mask])
        strong_y = np.abs(sobel_y[strong_mask])

        # Horizontal edges: strong vertical gradient
        h_ratio = float(np.sum(strong_y > strong_x) / strong_mask.sum())
        # Vertical edges: strong horizontal gradient
        v_ratio = float(np.sum(strong_x > strong_y) / strong_mask.sum())
    else:
        h_ratio = 0.0
        v_ratio = 0.0

    # --- Orientation histogram ---
    # Shift to [0, π] since edges are undirected
    orient_abs = np.abs(orientation[strong_mask]) if strong_mask.any() else np.array([0.0])
    hist, _ = np.histogram(orient_abs, bins=n_orient_bins, range=(0, np.pi), density=True)
    hist = hist.astype(np.float32)

    # --- Laplacian variance (sharpness) ---
    laplacian = cv2.Laplacian(gray_uint8, cv2.CV_64F)
    laplacian_var = float(laplacian.var())

    features = np.concatenate([
        [edge_density],         # 1
        [h_ratio],              # 1
        [v_ratio],              # 1
        [laplacian_var],        # 1
        hist,                   # 8
    ])  # Total: 12

    return features.astype(np.float32)


def feature_names() -> list[str]:
    n_bins = config.EDGE_ORIENTATION_BINS
    names = ["edge_density", "edge_h_ratio", "edge_v_ratio", "laplacian_variance"]
    names += [f"edge_orient_bin_{i}" for i in range(n_bins)]
    return names
