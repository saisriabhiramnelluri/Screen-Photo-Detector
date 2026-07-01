"""
test_features.py — Unit tests for all feature extractors.

Tests each module with synthetic images to verify:
    - Output shape is correct and matches feature_names()
    - Output dtype is float32
    - No NaN or Inf values
    - Deterministic outputs for the same input
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


# ---------------------------------------------------------------------------
# Synthetic test images
# ---------------------------------------------------------------------------

def make_white_image():
    """512×512 white image."""
    rgb = np.ones((config.IMAGE_SIZE, config.IMAGE_SIZE, 3), dtype=np.float32)
    gray = np.ones((config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=np.float32)
    return rgb, gray


def make_gradient_image():
    """512×512 horizontal gradient."""
    g = np.linspace(0, 1, config.IMAGE_SIZE, dtype=np.float32)
    gray = np.tile(g, (config.IMAGE_SIZE, 1))
    rgb = np.stack([gray, gray, gray], axis=-1)
    return rgb, gray


def make_checkerboard_image(block_size=16):
    """512×512 checkerboard pattern (mimics screen pixel grid)."""
    size = config.IMAGE_SIZE
    gray = np.zeros((size, size), dtype=np.float32)
    for i in range(0, size, block_size):
        for j in range(0, size, block_size):
            if ((i // block_size) + (j // block_size)) % 2 == 0:
                gray[i:i + block_size, j:j + block_size] = 1.0
    rgb = np.stack([gray, gray, gray], axis=-1)
    return rgb, gray


def make_random_image(seed=42):
    """512×512 random noise image."""
    rng = np.random.RandomState(seed)
    rgb = rng.rand(config.IMAGE_SIZE, config.IMAGE_SIZE, 3).astype(np.float32)
    gray = np.dot(rgb, [0.2989, 0.5870, 0.1140]).astype(np.float32)
    return rgb, gray


# All test images
TEST_IMAGES = [
    ("white", make_white_image),
    ("gradient", make_gradient_image),
    ("checkerboard", make_checkerboard_image),
    ("random", make_random_image),
]


# ---------------------------------------------------------------------------
# Test each feature module
# ---------------------------------------------------------------------------

FEATURE_MODULES = [
    ("fft_features", "src.fft_features"),
    ("moire", "src.moire"),
    ("wavelets", "src.wavelets"),
    ("lbp", "src.lbp"),
    ("glcm", "src.glcm"),
    ("jpeg_features", "src.jpeg_features"),
    ("noise", "src.noise"),
    ("edge_features", "src.edge_features"),
    ("hsv_features", "src.hsv_features"),
    ("color_features", "src.color_features"),
]


@pytest.fixture(params=FEATURE_MODULES, ids=[m[0] for m in FEATURE_MODULES])
def feature_module(request):
    """Parametrized fixture that yields each feature module."""
    import importlib
    name, module_path = request.param
    module = importlib.import_module(module_path)
    return name, module


@pytest.fixture(params=TEST_IMAGES, ids=[t[0] for t in TEST_IMAGES])
def test_image(request):
    """Parametrized fixture that yields each synthetic image."""
    name, factory = request.param
    rgb, gray = factory()
    return name, rgb, gray


class TestFeatureExtractors:
    """Tests for all feature extractor modules."""

    def test_output_shape_matches_names(self, feature_module, test_image):
        """Feature vector length must match feature_names() length."""
        mod_name, module = feature_module
        img_name, rgb, gray = test_image

        features = module.extract(rgb, gray)
        names = module.feature_names()

        assert len(features) == len(names), (
            f"{mod_name} on {img_name}: "
            f"extract() returned {len(features)} features "
            f"but feature_names() has {len(names)} names"
        )

    def test_output_dtype(self, feature_module, test_image):
        """Features should be float32."""
        _, module = feature_module
        _, rgb, gray = test_image

        features = module.extract(rgb, gray)
        assert features.dtype == np.float32

    def test_no_nan_inf(self, feature_module, test_image):
        """No NaN or Inf values in output."""
        mod_name, module = feature_module
        img_name, rgb, gray = test_image

        features = module.extract(rgb, gray)
        assert not np.any(np.isnan(features)), (
            f"{mod_name} on {img_name}: output contains NaN"
        )
        assert not np.any(np.isinf(features)), (
            f"{mod_name} on {img_name}: output contains Inf"
        )

    def test_deterministic(self, feature_module):
        """Same input should produce same output."""
        _, module = feature_module
        rgb, gray = make_random_image(seed=123)

        features1 = module.extract(rgb, gray)
        features2 = module.extract(rgb, gray)

        np.testing.assert_array_equal(features1, features2)

    def test_1d_output(self, feature_module, test_image):
        """Output should be 1-D."""
        _, module = feature_module
        _, rgb, gray = test_image

        features = module.extract(rgb, gray)
        assert features.ndim == 1


class TestPreprocessing:
    """Tests for the preprocessing module."""

    def test_preprocess_output_shape(self):
        """Preprocessed output should have correct shape."""
        from src.preprocess import preprocess
        from PIL import Image

        # Create a dummy image
        img = Image.new("RGB", (640, 480), color=(128, 128, 128))
        rgb, gray = preprocess(img)

        assert rgb.shape == (config.IMAGE_SIZE, config.IMAGE_SIZE, 3)
        assert gray.shape == (config.IMAGE_SIZE, config.IMAGE_SIZE)

    def test_preprocess_output_range(self):
        """Output should be in [0, 1]."""
        from src.preprocess import preprocess
        from PIL import Image

        img = Image.new("RGB", (640, 480), color=(255, 0, 128))
        rgb, gray = preprocess(img)

        assert rgb.min() >= 0.0
        assert rgb.max() <= 1.0
        assert gray.min() >= 0.0
        assert gray.max() <= 1.0

    def test_preprocess_dtype(self):
        """Output should be float32."""
        from src.preprocess import preprocess
        from PIL import Image

        img = Image.new("RGB", (100, 100), color=(0, 0, 0))
        rgb, gray = preprocess(img)

        assert rgb.dtype == np.float32
        assert gray.dtype == np.float32

    def test_preprocess_rgba(self):
        """Should handle RGBA images."""
        from src.preprocess import preprocess
        from PIL import Image

        img = Image.new("RGBA", (100, 100), color=(128, 128, 128, 128))
        rgb, gray = preprocess(img)
        assert rgb.shape[2] == 3  # Alpha stripped

    def test_preprocess_grayscale(self):
        """Should handle grayscale images."""
        from src.preprocess import preprocess
        from PIL import Image

        img = Image.new("L", (100, 100), color=128)
        rgb, gray = preprocess(img)
        assert rgb.shape[2] == 3  # Converted to RGB


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
