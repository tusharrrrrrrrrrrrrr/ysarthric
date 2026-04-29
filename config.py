"""
config.py — Centralized configuration for the dysarthric speech detection pipeline.
"""
import os
import torch

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "mel_spectrograms")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# ──────────────────────────────────────────────
# Class mapping
# ──────────────────────────────────────────────
# Folders F, M → Dysarthric (1)
# Folders FC, MC → Control (0)
DYSARTHRIC_FOLDERS = ["F", "M"]
CONTROL_FOLDERS = ["FC", "MC"]
CLASS_NAMES = ["Control", "Dysarthric"]
NUM_CLASSES = 2

# ──────────────────────────────────────────────
# Speaker-independent split assignments
# ──────────────────────────────────────────────
TEST_SPEAKERS = ["F04", "M05", "FC01", "MC02"]
VAL_SPEAKERS = ["F01", "MC01"]
# All remaining speakers go to TRAIN automatically

# ──────────────────────────────────────────────
# Training hyperparameters
# ──────────────────────────────────────────────
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 4

# Phase 1: Frozen backbone
PHASE1_EPOCHS = 5
PHASE1_LR = 1e-3

# Phase 2: Full fine-tuning
PHASE2_EPOCHS = 25          # total additional epochs after phase 1
PHASE2_LR = 1e-4

TOTAL_EPOCHS = PHASE1_EPOCHS + PHASE2_EPOCHS  # 30

WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 7

# ──────────────────────────────────────────────
# GPU / performance
# ──────────────────────────────────────────────
if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected! Aborting. Check your CUDA drivers or environment.")
DEVICE = torch.device("cuda")

USE_AMP = True                # Mixed-precision for RTX 3050 (6 GB)
PIN_MEMORY = True

# ImageNet normalization constants (for pretrained backbones)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Model list to train sequentially
MODEL_NAMES = ["MobileNetV2"]
