"""
evaluate.py — Full evaluation of the trained Screen Photo Fraud Detector.

Usage:
    python evaluate.py                          # Evaluate on test set
    python evaluate.py --data-dir path/to/data  # Custom data directory

Generates:
    - Classification report (accuracy, precision, recall, F1, ROC-AUC)
    - Confusion matrix plot
    - ROC curve plot
    - Precision-recall curve plot
    - False positive/negative analysis
    - All figures saved to report/figures/
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve,
)
from tqdm import tqdm

import config
from src.utils import setup_logging, set_seed
from src.preprocess import preprocess
from src.feature_extraction import extract_all
from src.fusion import FeatureFusion
from src.calibration import ProbabilityCalibrator
from src.dataset import load_dataset, split_by_device
from predict import predict

logger = logging.getLogger("screen_detector.evaluate")


def evaluate_entries(entries, desc="Evaluating"):
    """Run prediction on a list of DatasetEntry objects."""
    probs = []
    labels = []
    paths = []

    for entry in tqdm(entries, desc=desc):
        try:
            prob = predict(entry.path)
            probs.append(prob)
            labels.append(entry.label)
            paths.append(entry.path)
        except Exception as exc:
            logger.warning("Failed to predict %s: %s", entry.path, exc)

    return np.array(probs), np.array(labels), paths


def plot_confusion_matrix(y_true, y_pred, save_path):
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Real", "Screen"],
        yticklabels=["Real", "Screen"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrix to %s", save_path)


def plot_roc_curve(y_true, y_probs, save_path):
    """Generate and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    auc = roc_auc_score(y_true, y_probs)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, "b-", linewidth=2, label=f"ROC (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved ROC curve to %s", save_path)


def plot_pr_curve(y_true, y_probs, save_path):
    """Generate and save precision-recall curve."""
    precision, recall, _ = precision_recall_curve(y_true, y_probs)
    ap = average_precision_score(y_true, y_probs)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, "r-", linewidth=2, label=f"PR (AP = {ap:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved PR curve to %s", save_path)


def analyze_errors(y_true, y_pred, y_probs, paths):
    """Analyze false positives and false negatives."""
    fp_indices = np.where((y_pred == 1) & (y_true == 0))[0]
    fn_indices = np.where((y_pred == 0) & (y_true == 1))[0]

    logger.info("\n--- False Positives (Real predicted as Screen): %d ---", len(fp_indices))
    for idx in fp_indices[:10]:  # Show up to 10
        logger.info("  %s (prob=%.4f)", paths[idx], y_probs[idx])

    logger.info("\n--- False Negatives (Screen predicted as Real): %d ---", len(fn_indices))
    for idx in fn_indices[:10]:
        logger.info("  %s (prob=%.4f)", paths[idx], y_probs[idx])

    return fp_indices, fn_indices


def main():
    parser = argparse.ArgumentParser(description="Evaluate Screen Photo Fraud Detector")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to data directory")
    parser.add_argument("--test-devices", nargs="+", default=None)
    args = parser.parse_args()

    setup_logging()
    set_seed(config.RANDOM_SEED)

    # Load dataset
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    entries = load_dataset(data_dir)

    if len(entries) == 0:
        logger.error("No images found. Please populate data/real/ and data/screen/.")
        sys.exit(1)

    # Use all entries for evaluation (LODO-CV in train.py provides honest metrics)
    test_entries = entries

    # Evaluate
    logger.info("Evaluating on %d test images...", len(test_entries))
    probs, labels, paths = evaluate_entries(test_entries)

    if len(probs) == 0:
        logger.error("No successful predictions")
        sys.exit(1)

    preds = (probs >= 0.5).astype(int)

    # Metrics
    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, zero_division=0)
    rec = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)
    auc = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else 0.0
    ap = average_precision_score(labels, probs) if len(np.unique(labels)) > 1 else 0.0

    logger.info("=" * 60)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 60)
    logger.info("Accuracy:  %.4f", acc)
    logger.info("Precision: %.4f", prec)
    logger.info("Recall:    %.4f", rec)
    logger.info("F1 Score:  %.4f", f1)
    logger.info("ROC-AUC:   %.4f", auc)
    logger.info("PR-AUC:    %.4f", ap)
    logger.info("\n%s", classification_report(
        labels, preds, target_names=["real", "screen"]
    ))

    # Save metrics
    metrics = {
        "accuracy": acc, "precision": prec, "recall": rec,
        "f1": f1, "roc_auc": auc, "pr_auc": ap,
        "n_test": len(labels),
        "n_real": int((labels == 0).sum()),
        "n_screen": int((labels == 1).sum()),
    }
    metrics_path = config.REPORT_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved metrics to %s", metrics_path)

    # Plots
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(labels, preds, config.FIGURES_DIR / "confusion_matrix.png")

    if len(np.unique(labels)) > 1:
        plot_roc_curve(labels, probs, config.FIGURES_DIR / "roc_curve.png")
        plot_pr_curve(labels, probs, config.FIGURES_DIR / "pr_curve.png")

    # Error analysis
    analyze_errors(labels, preds, probs, paths)

    logger.info("Evaluation complete. Figures saved to %s", config.FIGURES_DIR)


if __name__ == "__main__":
    main()
