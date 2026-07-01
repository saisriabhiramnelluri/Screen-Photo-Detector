"""
jpeg_features.py — JPEG double-compression artifact detection.

When a screen image is photographed, it may go through multiple compression
stages. Comparing the original image with a recompressed version reveals
double-compression artifacts as increased error.

Features extracted (~3):
    - Mean squared error between original and recompressed
    - Variance of the error
    - Maximum block-level error (8×8 DCT blocks)
"""

import io
import numpy as np
from PIL import Image

import config


def extract(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Detect double-compression artifacts by recompressing and comparing.

    Args:
        rgb:  (H, W, 3) float32 in [0, 1].
        gray: (H, W)    float32 — unused.

    Returns:
        1-D np.ndarray of 3 features.
    """
    quality = config.JPEG_QUALITY

    # Convert to uint8 PIL image
    img_uint8 = (rgb * 255).astype(np.uint8)
    pil_img = Image.fromarray(img_uint8, mode="RGB")

    # Compress to JPEG in memory
    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)

    # Decompress
    recompressed = Image.open(buffer)
    recompressed.load()
    recomp_arr = np.asarray(recompressed, dtype=np.float32) / 255.0

    # Ensure same shape (JPEG may change dimensions slightly in edge cases)
    min_h = min(rgb.shape[0], recomp_arr.shape[0])
    min_w = min(rgb.shape[1], recomp_arr.shape[1])
    orig = rgb[:min_h, :min_w, :]
    recomp = recomp_arr[:min_h, :min_w, :]

    # Error map
    error = np.abs(orig - recomp)

    mse = float(np.mean(error ** 2))
    error_variance = float(np.var(error))

    # Block-level analysis (8×8 blocks, matching JPEG DCT block size)
    block_size = 8
    block_errors = []
    for i in range(0, min_h - block_size + 1, block_size):
        for j in range(0, min_w - block_size + 1, block_size):
            block = error[i:i + block_size, j:j + block_size, :]
            block_errors.append(float(np.mean(block ** 2)))

    max_block_error = float(max(block_errors)) if block_errors else 0.0

    features = np.array([mse, error_variance, max_block_error], dtype=np.float32)
    return features


def feature_names() -> list[str]:
    return ["jpeg_mse", "jpeg_error_variance", "jpeg_max_block_error"]
