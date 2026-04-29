"""
dataset.py — TORGO mel-spectrogram dataset with speaker-independent splitting.
"""
import os
import re
from collections import defaultdict

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import config


# ──────────────────────────────────────────────
# Transforms
# ──────────────────────────────────────────────
def get_train_transforms():
    """Augmented transforms for training."""
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


def get_eval_transforms():
    """Deterministic transforms for validation / test."""
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


# ──────────────────────────────────────────────
# Dataset class
# ──────────────────────────────────────────────
class TORGODataset(Dataset):
    """Custom PyTorch dataset for TORGO mel spectrograms."""

    def __init__(self, file_list, label_list, transform=None):
        """
        Args:
            file_list: list of absolute image paths
            label_list: list of int labels (0=Control, 1=Dysarthric)
            transform: torchvision transform pipeline
        """
        self.file_list = file_list
        self.label_list = label_list
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        img_path = self.file_list[idx]
        label = self.label_list[idx]

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        return image, label


# ──────────────────────────────────────────────
# Speaker ID extraction
# ──────────────────────────────────────────────
_SPEAKER_RE = re.compile(r"^([A-Z]+\d+)_")


def extract_speaker_id(filename: str) -> str:
    """Extract speaker ID from filename, e.g. 'FC01' from 'FC01_Session1_wav_headMic_0001.png'."""
    m = _SPEAKER_RE.match(filename)
    if m:
        return m.group(1)
    raise ValueError(f"Cannot parse speaker ID from filename: {filename}")


# ──────────────────────────────────────────────
# Build splits
# ──────────────────────────────────────────────
def _scan_all_files():
    """Walk the data directory and return (path, label, speaker_id) for every image."""
    records = []
    for folder in config.DYSARTHRIC_FOLDERS + config.CONTROL_FOLDERS:
        folder_path = os.path.join(config.DATA_DIR, folder)
        if not os.path.isdir(folder_path):
            print(f"[WARN] Folder not found: {folder_path}")
            continue

        label = 1 if folder in config.DYSARTHRIC_FOLDERS else 0

        for fname in os.listdir(folder_path):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            speaker_id = extract_speaker_id(fname)
            full_path = os.path.join(folder_path, fname)
            records.append((full_path, label, speaker_id))

    return records


def get_speaker_independent_splits():
    """
    Split the dataset by speaker identity.

    Returns:
        train_dataset, val_dataset, test_dataset  (TORGODataset instances)
        plus a stats dict for reporting
    """
    records = _scan_all_files()
    print(f"[INFO] Total images found: {len(records)}")

    # Bucket by speaker
    speaker_buckets = defaultdict(list)
    for path, label, spk in records:
        speaker_buckets[spk].append((path, label))

    # Assign to splits
    train_files, train_labels = [], []
    val_files, val_labels = [], []
    test_files, test_labels = [], []

    train_speakers, val_speakers_actual, test_speakers_actual = [], [], []

    for spk, items in sorted(speaker_buckets.items()):
        paths = [p for p, _ in items]
        labels = [l for _, l in items]

        if spk in config.TEST_SPEAKERS:
            test_files.extend(paths)
            test_labels.extend(labels)
            test_speakers_actual.append(spk)
        elif spk in config.VAL_SPEAKERS:
            val_files.extend(paths)
            val_labels.extend(labels)
            val_speakers_actual.append(spk)
        else:
            train_files.extend(paths)
            train_labels.extend(labels)
            train_speakers.append(spk)

    stats = {
        "train_speakers": train_speakers,
        "val_speakers": val_speakers_actual,
        "test_speakers": test_speakers_actual,
        "train_total": len(train_files),
        "val_total": len(val_files),
        "test_total": len(test_files),
        "train_class_dist": {c: train_labels.count(c) for c in set(train_labels)},
        "val_class_dist": {c: val_labels.count(c) for c in set(val_labels)},
        "test_class_dist": {c: test_labels.count(c) for c in set(test_labels)},
    }

    train_ds = TORGODataset(train_files, train_labels, transform=get_train_transforms())
    val_ds = TORGODataset(val_files, val_labels, transform=get_eval_transforms())
    test_ds = TORGODataset(test_files, test_labels, transform=get_eval_transforms())

    return train_ds, val_ds, test_ds, stats


def get_dataloaders(train_ds, val_ds, test_ds):
    """Create DataLoaders with GPU-optimized settings."""
    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )
    return train_loader, val_loader, test_loader
