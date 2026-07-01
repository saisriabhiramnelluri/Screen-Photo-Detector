"""
dataset.py — Dataset loading and device-based splitting.

Supports two modes:
    1. Manifest-based: CSV with columns (filename, label, device, ...)
       → split by device to avoid learning device-specific artifacts.
    2. Folder-based: data/real/ and data/screen/ folders
       → stratified random split (with a warning about potential leakage).
"""

import csv
import logging
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.model_selection import train_test_split

import config
from src.utils import get_image_paths

logger = logging.getLogger("screen_detector.dataset")


class DatasetEntry:
    """A single dataset entry: image path + label + optional metadata."""

    __slots__ = ("path", "label", "device", "metadata")

    def __init__(self, path: Path, label: int, device: str = "unknown",
                 metadata: Optional[dict] = None):
        self.path = path
        self.label = label
        self.device = device
        self.metadata = metadata or {}

    def __repr__(self):
        return f"DatasetEntry({self.path.name}, label={self.label}, device={self.device})"


def load_from_folders(
    data_dir: Optional[Path] = None,
) -> list[DatasetEntry]:
    """
    Load dataset from real/ and screen/ subdirectories.

    Args:
        data_dir: Root data directory (default: config.DATA_DIR).

    Returns:
        List of DatasetEntry objects.
    """
    data_dir = Path(data_dir or config.DATA_DIR)
    real_dir = data_dir / "real"
    screen_dir = data_dir / "screen"

    entries = []

    if real_dir.is_dir():
        real_paths = get_image_paths(real_dir, recursive=True)
        for p in real_paths:
            # Use the immediate parent folder name as a rough device proxy
            device = p.parent.name if p.parent != real_dir else "default"
            entries.append(DatasetEntry(p, config.LABEL_REAL, device=device))
        logger.info("Loaded %d real images from %s", len(real_paths), real_dir)
    else:
        logger.warning("Real image directory not found: %s", real_dir)

    if screen_dir.is_dir():
        screen_paths = get_image_paths(screen_dir, recursive=True)
        for p in screen_paths:
            device = p.parent.name if p.parent != screen_dir else "default"
            entries.append(DatasetEntry(p, config.LABEL_SCREEN, device=device))
        logger.info("Loaded %d screen images from %s", len(screen_paths), screen_dir)
    else:
        logger.warning("Screen image directory not found: %s", screen_dir)

    logger.info("Total dataset: %d images (%d real, %d screen)",
                len(entries),
                sum(1 for e in entries if e.label == config.LABEL_REAL),
                sum(1 for e in entries if e.label == config.LABEL_SCREEN))

    return entries


def load_from_manifest(
    manifest_path: Optional[Path] = None,
    data_dir: Optional[Path] = None,
) -> list[DatasetEntry]:
    """
    Load dataset from a CSV manifest.

    Expected CSV columns: filename, label, device (optional extra columns)

    Args:
        manifest_path: Path to CSV manifest.
        data_dir: Root data directory for resolving relative filenames.

    Returns:
        List of DatasetEntry objects.
    """
    manifest_path = Path(manifest_path or config.MANIFEST_PATH)
    data_dir = Path(data_dir or config.DATA_DIR)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    entries = []
    with open(manifest_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = row["filename"]
            label_str = row["label"].strip().lower()
            label = config.LABEL_SCREEN if label_str in ("screen", "1") else config.LABEL_REAL
            device = row.get("device", "unknown").strip()

            # Resolve path
            path = data_dir / filename
            if not path.exists():
                # Try under real/ or screen/
                alt = data_dir / ("screen" if label == config.LABEL_SCREEN else "real") / filename
                if alt.exists():
                    path = alt
                else:
                    logger.warning("Image not found: %s (skipping)", path)
                    continue

            entries.append(DatasetEntry(path, label, device=device,
                                        metadata=dict(row)))

    logger.info("Loaded %d entries from manifest %s", len(entries), manifest_path)
    return entries


def load_dataset(
    data_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
) -> list[DatasetEntry]:
    """
    Load dataset — tries manifest first, falls back to folder-based loading.

    Args:
        data_dir: Root data directory.
        manifest_path: Path to CSV manifest (optional).

    Returns:
        List of DatasetEntry objects.
    """
    manifest = Path(manifest_path or config.MANIFEST_PATH)
    if manifest.exists():
        logger.info("Using manifest: %s", manifest)
        return load_from_manifest(manifest, data_dir)
    else:
        logger.info("No manifest found, loading from folders")
        return load_from_folders(data_dir)


def split_by_device(
    entries: list[DatasetEntry],
    test_devices: Optional[list[str]] = None,
    seed: int = None,
) -> tuple[list[DatasetEntry], list[DatasetEntry], list[DatasetEntry]]:
    """
    Split dataset by device to avoid data leakage.

    If test_devices is specified, those devices go to the test set and
    the rest are split into train/val.

    If test_devices is None, devices are split automatically:
    roughly TEST_FRACTION of devices go to test.

    Args:
        entries: Full dataset.
        test_devices: List of device names for the test set.
        seed: Random seed for reproducibility.

    Returns:
        (train_entries, val_entries, test_entries)
    """
    seed = seed or config.RANDOM_SEED
    rng = np.random.RandomState(seed)

    # Group entries by device
    device_groups: dict[str, list[DatasetEntry]] = {}
    for entry in entries:
        device_groups.setdefault(entry.device, []).append(entry)

    devices = sorted(device_groups.keys())
    logger.info("Found %d unique devices: %s", len(devices), devices)

    if len(devices) < 2:
        logger.warning(
            "Only %d device(s) found — falling back to random stratified split. "
            "This may cause data leakage if the same device is in both train and test.",
            len(devices),
        )
        return _stratified_split(entries, seed)

    if test_devices:
        test_devs = set(test_devices)
        train_devs = [d for d in devices if d not in test_devs]
    else:
        # Auto-split: put ~TEST_FRACTION of devices in test
        n_test = max(1, int(len(devices) * config.TEST_FRACTION))
        rng.shuffle(devices)
        test_devs = set(devices[:n_test])
        train_devs = devices[n_test:]

    test_entries = []
    train_val_entries = []
    for d in devices:
        if d in test_devs:
            test_entries.extend(device_groups[d])
        else:
            train_val_entries.extend(device_groups[d])

    # Split train_val into train and val
    if len(train_val_entries) > 0:
        labels = [e.label for e in train_val_entries]
        train_entries, val_entries = train_test_split(
            train_val_entries,
            test_size=config.VAL_FRACTION,
            stratify=labels,
            random_state=seed,
        )
    else:
        train_entries, val_entries = [], []

    logger.info(
        "Split: %d train, %d val, %d test (test devices: %s)",
        len(train_entries), len(val_entries), len(test_entries), test_devs,
    )

    return train_entries, val_entries, test_entries


def _stratified_split(
    entries: list[DatasetEntry],
    seed: int,
) -> tuple[list[DatasetEntry], list[DatasetEntry], list[DatasetEntry]]:
    """Fallback: stratified random split without device awareness."""
    labels = [e.label for e in entries]

    train_val, test = train_test_split(
        entries, test_size=config.TEST_FRACTION, stratify=labels, random_state=seed,
    )

    tv_labels = [e.label for e in train_val]
    train, val = train_test_split(
        train_val, test_size=config.VAL_FRACTION, stratify=tv_labels, random_state=seed,
    )

    logger.info("Stratified split: %d train, %d val, %d test", len(train), len(val), len(test))
    return train, val, test
