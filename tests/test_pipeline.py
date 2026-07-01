"""
test_pipeline.py — Integration / smoke tests for the full prediction pipeline.

Tests that the end-to-end pipeline (preprocess → features → predict) works
without errors on synthetic images. Does NOT test accuracy (no trained model
needed for the feature extraction tests).
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


class TestFeatureExtractionPipeline:
    """Test the full feature extraction pipeline (no model needed)."""

    def _make_temp_image(self, suffix=".jpg"):
        """Create a temporary test image file."""
        img = Image.new("RGB", (640, 480), color=(100, 150, 200))
        # Add some texture
        pixels = np.array(img)
        rng = np.random.RandomState(42)
        noise = rng.randint(-20, 20, pixels.shape, dtype=np.int16)
        pixels = np.clip(pixels.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(pixels)

        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        img.save(tmp.name)
        tmp.close()
        return tmp.name

    def test_full_feature_extraction(self):
        """Extract all features from a test image — should not error."""
        from src.preprocess import preprocess
        from src.feature_extraction import extract_classical, get_all_feature_names

        tmp_path = self._make_temp_image()
        try:
            rgb, gray = preprocess(tmp_path)
            features, names = extract_classical(rgb, gray)

            assert features.ndim == 1
            assert len(features) == len(names)
            assert len(features) > 0
            assert not np.any(np.isnan(features))
            assert not np.any(np.isinf(features))
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_feature_names_consistency(self):
        """get_all_feature_names() should return the right count."""
        from src.feature_extraction import get_all_feature_names

        names = get_all_feature_names()
        assert len(names) > 100  # Should be ~200+ classical + 1280 CNN
        assert all(isinstance(n, str) for n in names)

    def test_preprocess_from_file(self):
        """Preprocessing from file should work."""
        from src.preprocess import preprocess

        tmp_path = self._make_temp_image()
        try:
            rgb, gray = preprocess(tmp_path)
            assert rgb.shape == (config.IMAGE_SIZE, config.IMAGE_SIZE, 3)
            assert gray.shape == (config.IMAGE_SIZE, config.IMAGE_SIZE)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_preprocess_different_formats(self):
        """Should handle PNG and BMP too."""
        from src.preprocess import preprocess

        for ext in [".png", ".bmp"]:
            tmp_path = self._make_temp_image(suffix=ext)
            try:
                rgb, gray = preprocess(tmp_path)
                assert rgb.shape[2] == 3
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    def test_utils_load_image(self):
        """utils.load_image should return RGB PIL Image."""
        from src.utils import load_image

        tmp_path = self._make_temp_image()
        try:
            img = load_image(tmp_path)
            assert img.mode == "RGB"
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_utils_invalid_path(self):
        """Should raise FileNotFoundError for missing files."""
        from src.utils import load_image

        with pytest.raises(FileNotFoundError):
            load_image("/nonexistent/image.jpg")


class TestPredictPipeline:
    """
    Smoke test for predict.py.

    NOTE: These tests require trained model artifacts in models/.
    They will be skipped if no model is found.
    """

    @pytest.fixture(autouse=True)
    def check_model_exists(self):
        if not config.CLASSIFIER_PATH.exists():
            pytest.skip("No trained model found — run train.py first")

    def test_predict_returns_float(self):
        """predict() should return a float in [0, 1]."""
        from predict import predict

        img = Image.new("RGB", (640, 480), color=(100, 150, 200))
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
        img.save(tmp.name)
        tmp.close()

        try:
            prob = predict(tmp.name)
            assert isinstance(prob, float)
            assert 0.0 <= prob <= 1.0
        finally:
            Path(tmp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
