"""
train.py — Training pipeline for the Screen Photo Fraud Detector.

Usage:
    python train.py                           # Train with default settings
    python train.py --data-dir path/to/data   # Custom data directory

Workflow:
    1. Load dataset from data/real/ and data/screen/
    2. Extract classical features (FFT, moiré, wavelets, LBP, GLCM, etc.)
    3. Run stratified 5-fold cross-validation for honest accuracy
    4. Train final model on ALL data
    5. Save all artifacts to models/
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import joblib
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from src.ensemble import ManualEnsemble

import config
from src.utils import setup_logging, set_seed
from src.preprocess import preprocess
from src.feature_extraction import extract_all, get_all_feature_names
from src.fusion import FeatureFusion
from src.calibration import ProbabilityCalibrator
from src.dataset import load_dataset, DatasetEntry

logger = logging.getLogger("screen_detector.train")


def extract_features_for_entries(entries, desc="Extracting features"):
    """Extract features for a list of DatasetEntry objects with progress bar."""
    features_list = []
    labels = []
    failed = []

    for entry in tqdm(entries, desc=desc):
        try:
            rgb, gray = preprocess(entry.path)
            feats, _ = extract_all(rgb, gray)
            features_list.append(feats)
            labels.append(entry.label)
        except Exception as exc:
            logger.warning("Failed to process %s: %s", entry.path, exc)
            failed.append(entry.path)

    if failed:
        logger.warning("Failed to process %d images", len(failed))

    X = np.vstack(features_list) if features_list else np.array([])
    y = np.array(labels, dtype=np.int32)

    return X, y




def train_ensemble(X_train, y_train):
    """Train the ensemble classifier."""
    logger.info("Training ensemble (RF + ExtraTrees + LightGBM)...")
    model = ManualEnsemble()
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    logger.info("Ensemble training accuracy: %.4f", train_acc)
    return model


def cross_validate(X, y, n_splits=5):
    """
    Stratified k-fold cross-validation for honest accuracy estimation.
    Returns per-fold metrics and overall predictions.
    """
    logger.info("Running %d-fold stratified cross-validation...", n_splits)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_SEED)
    all_preds = np.zeros(len(y))
    all_probs = np.zeros(len(y))

    fold_accs = []
    fold_aucs = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]

        # Scale features for this fold
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        # Train ensemble for each fold
        ensemble = ManualEnsemble()
        ensemble.fit(X_tr_s, y_tr)

        probs = ensemble.predict_proba(X_te_s)[:, 1]
        preds = ensemble.predict(X_te_s)

        all_preds[test_idx] = preds
        all_probs[test_idx] = probs

        acc = accuracy_score(y_te, preds)
        auc = roc_auc_score(y_te, probs) if len(np.unique(y_te)) > 1 else 0
        fold_accs.append(acc)
        fold_aucs.append(auc)

        logger.info("  Fold %d: accuracy=%.4f, AUC=%.4f (%d train, %d test)",
                     fold_idx + 1, acc, auc, len(y_tr), len(y_te))

    overall_acc = accuracy_score(y, all_preds)
    overall_auc = roc_auc_score(y, all_probs) if len(np.unique(y)) > 1 else 0

    logger.info("  CV Overall: accuracy=%.4f (±%.4f), AUC=%.4f (±%.4f)",
                overall_acc, np.std(fold_accs), overall_auc, np.std(fold_aucs))
    logger.info("\n%s", classification_report(y, all_preds, target_names=["real", "screen"]))

    return overall_acc, overall_auc, np.std(fold_accs)


def main():
    parser = argparse.ArgumentParser(description="Train Screen Photo Fraud Detector")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to data directory")
    args = parser.parse_args()

    setup_logging()
    set_seed(config.RANDOM_SEED)

    # -----------------------------------------------------------------------
    # 1. Load dataset
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 1: Loading dataset")
    logger.info("=" * 60)

    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    entries = load_dataset(data_dir)

    if len(entries) == 0:
        logger.error("No images found in %s. Please add images to data/real/ and data/screen/.", data_dir)
        sys.exit(1)

    # -----------------------------------------------------------------------
    # 2. Extract features
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 2: Extracting features for all %d images", len(entries))
    logger.info("=" * 60)

    X_all, y_all = extract_features_for_entries(entries, "Extracting features")
    feature_names = get_all_feature_names()
    logger.info("Feature vector length: %d", X_all.shape[1])
    logger.info("Dataset: %d real, %d screen",
                (y_all == 0).sum(), (y_all == 1).sum())

    # -----------------------------------------------------------------------
    # 3. Cross-validation (honest metrics)
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 3: Stratified 5-fold cross-validation")
    logger.info("=" * 60)

    cv_acc, cv_auc, cv_std = cross_validate(X_all, y_all, n_splits=5)

    # -----------------------------------------------------------------------
    # 4. Train final model on ALL data
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 4: Training final model on ALL data")
    logger.info("=" * 60)

    # Split for validation (used for LightGBM early stopping + calibration)
    indices = np.arange(len(y_all))
    train_idx, val_idx = train_test_split(
        indices, test_size=0.15, stratify=y_all, random_state=config.RANDOM_SEED
    )

    X_train_raw, y_train = X_all[train_idx], y_all[train_idx]
    X_val_raw, y_val = X_all[val_idx], y_all[val_idx]

    logger.info("Train: %d  Val: %d", len(y_train), len(y_val))

    # -----------------------------------------------------------------------
    # 5. Feature normalization (no selection — classical features are compact)
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 5: Feature normalization")
    logger.info("=" * 60)

    fusion = FeatureFusion(use_selection=False)
    X_train_scaled = fusion.fit_transform(X_train_raw, y_train)
    X_val_scaled = fusion.transform(X_val_raw)
    fusion.save()

    logger.info("Features after normalization: %d", X_train_scaled.shape[1])

    # -----------------------------------------------------------------------
    # 6. Train ensemble
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 6: Training ensemble classifier")
    logger.info("=" * 60)

    best_model = train_ensemble(X_train_scaled, y_train)
    best_model_type = "ensemble"

    val_probs = best_model.predict_proba(X_val_scaled)[:, 1]
    val_acc_raw = accuracy_score(y_val, best_model.predict(X_val_scaled))
    best_auc = roc_auc_score(y_val, val_probs)
    logger.info("Ensemble validation: accuracy=%.4f, AUC=%.4f", val_acc_raw, best_auc)

    # -----------------------------------------------------------------------
    # 7. Probability calibration
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 7: Probability calibration")
    logger.info("=" * 60)

    val_raw_probs = best_model.predict_proba(X_val_scaled)[:, 1]

    # Use sigmoid (Platt) calibration — more stable on small datasets
    calibrator = ProbabilityCalibrator(method="sigmoid")
    calibrator.fit(val_raw_probs, y_val)
    calibrator.save()

    # -----------------------------------------------------------------------
    # 8. Save all artifacts
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 8: Saving artifacts")
    logger.info("=" * 60)

    joblib.dump({"type": "ensemble", "model": best_model}, config.CLASSIFIER_PATH)
    logger.info("Saved classifier to %s", config.CLASSIFIER_PATH)

    # Save feature names
    with open(config.FEATURE_NAMES_PATH, "w") as f:
        json.dump(feature_names, f, indent=2)

    # Save training config
    train_config = {
        "model_type": best_model_type,
        "best_val_auc": float(best_auc),
        "cv_accuracy": float(cv_acc),
        "cv_auc": float(cv_auc),
        "cv_accuracy_std": float(cv_std),
        "n_total": len(y_all),
        "n_train": len(y_train),
        "n_val": len(y_val),
        "n_features": X_all.shape[1],
        "cnn_enabled": config.FEATURES_ENABLED.get("cnn", False),
        "calibration_method": "sigmoid",
        "image_size": config.IMAGE_SIZE,
        "random_seed": config.RANDOM_SEED,
    }
    with open(config.TRAIN_CONFIG_PATH, "w") as f:
        json.dump(train_config, f, indent=2)

    logger.info("Saved training config to %s", config.TRAIN_CONFIG_PATH)

    # -----------------------------------------------------------------------
    # 9. Final evaluation
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 9: Final evaluation")
    logger.info("=" * 60)

    val_raw_probs = best_model.predict_proba(X_val_scaled)[:, 1]
    val_cal_probs = calibrator.calibrate(val_raw_probs)
    val_preds = (val_cal_probs >= 0.5).astype(int)

    val_acc = accuracy_score(y_val, val_preds)
    val_auc_final = roc_auc_score(y_val, val_cal_probs)

    logger.info("Validation Accuracy: %.4f", val_acc)
    logger.info("Validation ROC-AUC:  %.4f", val_auc_final)
    logger.info("\n%s", classification_report(
        y_val, val_preds, target_names=["real", "screen"]
    ))

    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info("  CV Accuracy (5-fold stratified):   %.4f (±%.4f)", cv_acc, cv_std)
    logger.info("  CV AUC     (5-fold stratified):    %.4f", cv_auc)
    logger.info("  Validation Accuracy:               %.4f", val_acc)
    logger.info("  Validation AUC:                    %.4f", val_auc_final)
    logger.info("  Model type: %s", best_model_type)
    logger.info("  Features: %d (classical only, no CNN)", X_all.shape[1])
    logger.info("=" * 60)
    logger.info("Training complete! All artifacts saved to %s", config.MODELS_DIR)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

