"""
utils.py — Shared utilities for the Screen Photo Fraud Detector.

Provides:
    - EXIF orientation fix
    - Image loading with error handling
    - Reproducibility (seed fixing)
    - Logging setup
"""

import logging
import random
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ExifTags, ImageOps

logger = logging.getLogger("screen_detector")

# ---------------------------------------------------------------------------
# Supported image extensions
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def setup_logging(level: int = logging.INFO) -> None:
    """Configure structured console logging."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.setLevel(level)
    # Avoid duplicate handlers on repeated calls
    if not root.handlers:
        root.addHandler(handler)


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility across numpy, random, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass  # torch not installed — skip


def fix_exif_orientation(img: Image.Image) -> Image.Image:
    """
    Apply EXIF orientation tag and return a correctly oriented image.

    Handles all 8 EXIF orientation cases. If no EXIF data is present or the
    tag is missing, the image is returned unchanged.
    """
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        # Corrupt or missing EXIF — return as-is
        pass
    return img


def load_image(path: str | Path) -> Image.Image:
    """
    Load an image from disk with full error handling.

    Steps:
        1. Verify the file exists and has a supported extension.
        2. Open with Pillow.
        3. Apply EXIF orientation fix.
        4. Convert to RGB (handles grayscale, RGBA, palette modes).

    Returns:
        PIL.Image.Image in RGB mode.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the file extension is unsupported.
        IOError: If the image cannot be decoded.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format '{path.suffix}'. "
            f"Supported: {SUPPORTED_EXTENSIONS}"
        )

    try:
        img = Image.open(path)
        img.load()  # Force full decode to catch corrupt files early
    except Exception as exc:
        raise IOError(f"Cannot decode image '{path}': {exc}") from exc

    # EXIF orientation
    img = fix_exif_orientation(img)

    # Convert to RGB
    if img.mode != "RGB":
        img = img.convert("RGB")

    return img


def is_valid_image(path: str | Path) -> bool:
    """Quick check whether a file is a loadable image."""
    try:
        load_image(path)
        return True
    except Exception:
        return False


def get_image_paths(directory: str | Path, recursive: bool = False) -> list[Path]:
    """
    Collect all valid image paths from a directory.

    Args:
        directory: Path to scan.
        recursive: If True, scan subdirectories recursively.

    Returns:
        Sorted list of Path objects.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    pattern = "**/*" if recursive else "*"
    paths = [
        p for p in sorted(directory.glob(pattern))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return paths
