"""
preprocess.py — Image preprocessing pipeline.

Converts a raw image path into normalized arrays ready for feature extraction.

Pipeline:
    Load → EXIF fix → RGB → Resize 512×512 (LANCZOS) → float32 [0,1] → grayscale copy

No denoising. No histogram equalization. Minimal and consistent.
"""

import numpy as np
from PIL import Image
from pathlib import Path
from typing import Union

from src.utils import load_image

# Import from config at module level for fast access
import config


def preprocess(
    image_input: Union[str, Path, Image.Image],
    target_size: int = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Full preprocessing pipeline for a single image.

    Args:
        image_input: File path (str/Path) or a PIL Image already loaded.
        target_size: Override image size (default: config.IMAGE_SIZE = 512).

    Returns:
        rgb:  np.ndarray of shape (H, W, 3), dtype float32, range [0, 1].
        gray: np.ndarray of shape (H, W),    dtype float32, range [0, 1].
    """
    size = target_size or config.IMAGE_SIZE

    # --- Load ---
    if isinstance(image_input, (str, Path)):
        img = load_image(image_input)
    elif isinstance(image_input, Image.Image):
        img = image_input
        if img.mode != "RGB":
            img = img.convert("RGB")
    else:
        raise TypeError(f"Expected path or PIL Image, got {type(image_input)}")

    # --- Resize ---
    img = img.resize((size, size), Image.LANCZOS)

    # --- To float32 array [0, 1] ---
    rgb = np.asarray(img, dtype=np.float32) / 255.0

    # --- Grayscale copy ---
    # Standard luminance weights: 0.2989 R + 0.5870 G + 0.1140 B
    gray = np.dot(rgb[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.float32)

    return rgb, gray
