# Screen Photo Fraud Detector

Detects whether an image is a **real photograph** or a **photo of a screen** (re-photographed/recaptured).

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train the model (extracts features + trains ensemble)
python train.py

# Predict on a single image (outputs probability 0-1)
python predict.py path/to/image.jpg
# → 0.237436  (close to 0 = real, close to 1 = screen)

# Evaluate and generate plots
python evaluate.py

# Benchmark latency
python benchmark.py --image path/to/image.jpg
```

## Results

| Metric | Value |
|--------|-------|
| **5-fold CV Accuracy** | **95.0%** (±3.1%) |
| 5-fold CV ROC-AUC | 0.987 |
| Precision (real / screen) | 0.93 / 0.97 |
| Recall (real / screen) | 0.97 / 0.93 |
| Latency | ~684 ms/image (CPU) |
| Cost per 1M images | $9.50 (cloud) |

## Architecture

```
image → preprocess (512×512) → 10 feature modules → 204 features → ensemble → probability
                                     │
                                     ├── FFT frequency analysis (12)
                                     ├── Moiré detection (3)
                                     ├── Wavelet decomposition (13)
                                     ├── LBP texture (78)
                                     ├── GLCM co-occurrence (40)
                                     ├── JPEG artifacts (3)
                                     ├── Noise estimation (4)
                                     ├── Edge analysis (12)
                                     ├── HSV statistics (15)
                                     └── Color histograms (48)
```

**Classifier**: Soft-voting ensemble of Random Forest + Extra Trees + LightGBM

## Project Structure

```
├── config.py              # All hyperparameters and paths
├── train.py               # Training pipeline with 5-fold CV
├── predict.py             # Single-image inference
├── evaluate.py            # Evaluation with plots
├── benchmark.py           # Latency benchmarking
├── requirements.txt       # Python dependencies
├── src/
│   ├── ensemble.py        # ManualEnsemble classifier
│   ├── feature_extraction.py  # Feature orchestrator
│   ├── preprocess.py      # Image preprocessing
│   ├── fusion.py          # Feature normalization (StandardScaler)
│   ├── calibration.py     # Probability calibration
│   ├── dataset.py         # Dataset loading
│   ├── fft_features.py    # FFT frequency features
│   ├── moire.py           # Moiré pattern detection
│   ├── wavelets.py        # Wavelet decomposition
│   ├── lbp.py             # Local Binary Patterns
│   ├── glcm.py            # Gray-Level Co-occurrence
│   ├── jpeg_features.py   # JPEG artifact features
│   ├── noise.py           # Noise estimation
│   ├── edge_features.py   # Edge analysis
│   ├── hsv_features.py    # HSV color statistics
│   ├── color_features.py  # Color histograms
│   └── utils.py           # Shared utilities
├── data/
│   ├── real/              # Real photographs
│   └── screen/            # Photos of screens
├── models/                # Trained model artifacts
├── report/
│   ├── report.md          # Written report
│   └── figures/           # Evaluation plots
└── tests/                 # Unit tests
```

## Data Format

Place images in:
- `data/real/<device_name>/` — real photos (label 0)
- `data/screen/<device_name>/` — screen photos (label 1)

Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tiff`, `.webp`
