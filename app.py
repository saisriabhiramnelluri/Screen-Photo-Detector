"""
app.py — Streamlit app for the Screen Photo Fraud Detector.

Usage:
    streamlit run app.py

Features:
    - Upload an image
    - See prediction with confidence bar
    - View FFT spectrum (optional)
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import config


def plot_fft_spectrum(gray: np.ndarray) -> plt.Figure:
    """Generate FFT magnitude spectrum visualization."""
    f_transform = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f_transform)
    magnitude = np.log1p(np.abs(f_shift))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(magnitude, cmap="inferno")
    ax.set_title("FFT Magnitude Spectrum")
    ax.axis("off")
    fig.tight_layout()
    return fig


def main():
    st.set_page_config(
        page_title="Screen Photo Detector",
        layout="centered",
    )

    st.title("Screen Photo Fraud Detector")
    st.markdown(
        "Upload an image to determine if it's a **real photo** or a "
        "**photo of a screen** (re-photographed)."
    )

    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
    )

    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

        # Predict
        with st.spinner("Analyzing image..."):
            try:
                from predict import predict as run_predict
                from src.preprocess import preprocess

                # Save temp file for predict
                import tempfile, os
                suffix = Path(uploaded_file.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name

                prob = run_predict(tmp_path)

                # Also get preprocessed arrays for visualization
                rgb, gray = preprocess(tmp_path)

                os.unlink(tmp_path)

            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                return

        # Results
        st.markdown("---")

        label = "Photo of a Screen" if prob >= 0.5 else "Real Photo"
        confidence = prob if prob >= 0.5 else (1 - prob)

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Prediction", label)
        with col2:
            st.metric("Confidence", f"{confidence:.1%}")

        # Confidence bar
        st.progress(prob, text=f"Screen probability: {prob:.4f}")

        if prob >= 0.5:
            st.warning(f"This image appears to be a **photo of a screen** "
                       f"(probability: {prob:.4f})")
        else:
            st.success(f"This image appears to be a **real photo** "
                       f"(screen probability: {prob:.4f})")

        # FFT spectrum
        with st.expander("FFT Spectrum Analysis"):
            fig = plot_fft_spectrum(gray)
            st.pyplot(fig)
            st.caption(
                "The FFT spectrum reveals periodic patterns. Screen photos often "
                "show distinctive peaks from the display pixel grid."
            )


if __name__ == "__main__":
    main()
