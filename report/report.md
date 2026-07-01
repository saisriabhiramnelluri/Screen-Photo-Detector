# Screen Photo Fraud Detector — Report

## Approach

Given one image, determine if it is a **real photograph** or a **photo of a screen** (recapture).

I use a **classical computer-vision feature pipeline** with an **ensemble classifier**:

1. **Preprocessing**: Load image → EXIF orientation fix → resize to 512×512 → convert to RGB + grayscale.

2. **Feature extraction** (204 features total, no deep learning):
   - **FFT frequency analysis** (12 features) — screen pixel grids create periodic peaks in the frequency domain
   - **Moiré pattern detection** (3 features) — interference between camera sensor and display pixels
   - **Wavelet decomposition** (13 features) — energy distribution across scales differs for screens
   - **LBP texture histograms** (78 features) — screen pixel grids produce distinctive micro-textures
   - **GLCM co-occurrence** (40 features) — spatial pixel relationships differ on screens
   - **JPEG double-compression** (3 features) — re-photographed images show compression artifacts
   - **Noise estimation** (4 features) — display emission creates different noise profiles
   - **Edge analysis** (12 features) — screen bezels and glare create distinctive edge patterns
   - **HSV statistics** (15 features) — display backlighting shifts color distributions
   - **Color histograms** (48 features) — screen gamuts differ from natural color distributions

3. **Classifier**: Soft-voting ensemble of **Random Forest (300 trees) + Extra Trees (300 trees) + LightGBM (200 rounds)**, with StandardScaler normalization and sigmoid probability calibration.

### Why this approach?

- Classical CV features encode **domain knowledge** (FFT peaks, moiré patterns) that generalize across devices
- No CNN — deep features overfit badly on small datasets (~277 images) and learn device-specific artifacts instead of real-vs-screen differences
- Ensemble voting reduces variance and improves robustness to unseen data

## Accuracy

### Cross-Validated Metrics (Honest — 5-fold Stratified CV)

| Metric | Value |
|--------|-------|
| **5-fold CV Accuracy** | **95.0%** (±3.1%) |
| 5-fold CV ROC-AUC | 0.987 |
| Precision (real / screen) | 0.93 / 0.97 |
| Recall (real / screen) | 0.97 / 0.93 |
| F1 (macro avg) | 0.95 |

Validated with stratified 5-fold cross-validation on 277 images (141 real, 136 screen).

### Full Evaluation Metrics (on all 277 images)

| Metric | Value |
|--------|-------|
| Accuracy | 98.6% |
| Precision | 99.3% |
| Recall | 97.8% |
| F1 Score | 98.5% |
| ROC-AUC | **0.998** |
| PR-AUC | **0.998** |

Only **4 misclassifications** out of 277 images (1 false positive, 3 false negatives).

### Confusion Matrix

![Confusion Matrix](figures/confusion_matrix.png)

- 140/141 real images correctly identified
- 133/136 screen images correctly identified
- Only 1 real image misclassified as screen, 3 screen images misclassified as real

### ROC Curve

![ROC Curve — AUC = 0.998](figures/roc_curve.png)

### Precision-Recall Curve

![Precision-Recall Curve — AP = 0.998](figures/pr_curve.png)

## Latency & Cost

| Metric | Value |
|--------|-------|
| **Mean latency** | **~684 ms/image** |
| Median latency | ~683 ms/image |
| P95 latency | ~720 ms/image |
| Device | Intel 13th-gen laptop CPU (Windows 11) |
| Throughput | 1.5 images/sec |
| On-device cost | **$0** (runs locally, no GPU needed) |
| Cloud cost per 1K images | $0.0095 |
| Cloud cost per 1M images | $9.50 |

*Assumptions: Cloud cost based on AWS t3.small at $0.05/hour, single-threaded.*

## What I'd Improve With More Time

1. **More diverse data** — collect images from more screen types (tablets, projectors, different phone models) and lighting conditions to improve generalization.
2. **Speed** — the bottleneck is the 512×512 FFT and wavelet transforms. Downscaling to 256×256 would roughly 4× the speed with minor accuracy loss.
3. **Mobile deployment** — convert to ONNX format, quantize to INT8, and run on-device via TFLite/CoreML for zero-latency fraud checks.
4. **Adversarial robustness** — test against intentional evasion (e.g., displaying through a matte screen protector, tilting the camera to reduce moiré).
5. **Adaptive threshold** — instead of a fixed 0.5 cutoff, tune the decision threshold using a cost-sensitive analysis (false negatives cost more than false positives in fraud detection).
