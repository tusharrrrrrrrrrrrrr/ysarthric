"""
main.py — Driver script for the dysarthric speech detection pipeline.

Sequentially trains ResNet50, EfficientNet-B0, and MobileNetV2 on TORGO
mel spectrograms with speaker-independent splitting, then generates
per-model plots, classification reports, and a comparison CSV.

Usage:
    python main.py
"""
import os
import sys
import time

import torch

import config
from dataset import get_speaker_independent_splits, get_dataloaders
from models import get_model
from train import train_model, evaluate
from visualize import (
    plot_training_curves,
    plot_confusion_matrix,
    print_classification_report,
    save_comparison_csv,
)


def print_gpu_info():
    """Print GPU and environment details."""
    print("=" * 60)
    print("  DYSARTHRIC SPEECH DETECTION — GPU PIPELINE")
    print("=" * 60)
    print(f"  PyTorch version : {torch.__version__}")
    print(f"  CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU device      : {torch.cuda.get_device_name(0)}")
        mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"  GPU memory      : {mem:.1f} GB")
        print(f"  CUDA version    : {torch.version.cuda}")
    else:
        print("  ⚠ WARNING: No GPU detected — training will be very slow!")
    print(f"  Device selected : {config.DEVICE}")
    print(f"  Mixed precision : {'Enabled' if config.USE_AMP else 'Disabled'}")
    print("=" * 60)


def print_split_stats(stats):
    """Print dataset split statistics."""
    print("\n" + "=" * 60)
    print("  DATASET SPLIT STATISTICS")
    print("=" * 60)
    for split in ["train", "val", "test"]:
        speakers = stats[f"{split}_speakers"]
        total = stats[f"{split}_total"]
        dist = stats[f"{split}_class_dist"]
        ctrl = dist.get(0, 0)
        dys = dist.get(1, 0)
        print(f"  {split.upper():5s} | {total:5d} samples | "
              f"Control: {ctrl:4d}, Dysarthric: {dys:4d} | "
              f"Speakers: {', '.join(speakers)}")
    print("=" * 60)


def main():
    """Orchestrate the full training pipeline."""
    t_start = time.time()

    # ── 0. Setup ──
    print_gpu_info()
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    torch.backends.cudnn.benchmark = True

    # ── 1. Load data ──
    print("\n[1/3] Loading dataset with speaker-independent splits...")
    train_ds, val_ds, test_ds, stats = get_speaker_independent_splits()
    print_split_stats(stats)
    train_loader, val_loader, test_loader = get_dataloaders(train_ds, val_ds, test_ds)

    # ── 2. Train each model ──
    all_results = {}
    criterion = torch.nn.CrossEntropyLoss()

    for i, model_name in enumerate(config.MODEL_NAMES, 1):
        print(f"\n{'#' * 60}")
        print(f"  [{i}/{len(config.MODEL_NAMES)}]  Training: {model_name}")
        print(f"{'#' * 60}")

        # Build model
        model = get_model(model_name)
        total_params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Total parameters    : {total_params:,}")
        print(f"  Trainable (initial) : {trainable:,}")

        # Train
        model, history = train_model(model, train_loader, val_loader, model_name)

        # Evaluate on test set
        print(f"\n  Evaluating {model_name} on TEST set...")
        test_loss, test_acc, y_pred, y_true = evaluate(
            model, test_loader, criterion, config.DEVICE
        )
        print(f"  Test Loss: {test_loss:.4f}  |  Test Accuracy: {test_acc:.4f}")

        # Visualizations
        plot_training_curves(history, model_name)
        plot_confusion_matrix(y_true, y_pred, model_name)
        report_dict = print_classification_report(y_true, y_pred, model_name)
        all_results[model_name] = report_dict

        # Free GPU memory before next model
        del model
        torch.cuda.empty_cache()

    # ── 3. Comparison ──
    print("\n[3/3] Generating comparison table...")
    save_comparison_csv(all_results)

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE  —  Total time: {elapsed/60:.1f} minutes")
    print(f"  All outputs saved to: {config.OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
