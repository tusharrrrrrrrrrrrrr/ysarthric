"""
train.py — Two-phase training engine with AMP, early stopping, and checkpoint saving.
"""
import os
import time
import copy

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

import config
from models import freeze_backbone, unfreeze_all


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    """Train for one epoch with optional AMP."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="  Train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", enabled=config.USE_AMP):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate model; returns loss, accuracy, predictions, labels."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for images, labels in tqdm(loader, desc="  Eval ", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=config.USE_AMP):
            outputs = model(images)
            loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc, all_preds, all_labels


def train_model(model, train_loader, val_loader, model_name):
    """
    Two-phase training:
        Phase 1 — frozen backbone, high LR, classifier-only
        Phase 2 — unfrozen, low LR, full fine-tuning
    Returns best model and training history.
    """
    device = config.DEVICE
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(device="cuda", enabled=config.USE_AMP)

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
    }

    best_val_loss = float("inf")
    best_model_wts = copy.deepcopy(model.state_dict())
    patience_counter = 0
    save_path = os.path.join(config.OUTPUT_DIR, f"{model_name}_best.pth")

    # ── Phase 1: Frozen backbone ──
    print(f"\n{'='*60}")
    print(f"  Phase 1: Classifier-only ({config.PHASE1_EPOCHS} epochs, LR={config.PHASE1_LR})")
    print(f"{'='*60}")
    freeze_backbone(model)
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.PHASE1_LR, weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    for epoch in range(1, config.PHASE1_EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device
        )
        vl_loss, vl_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(vl_loss)
        dt = time.time() - t0

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        print(
            f"  Epoch {epoch:02d}/{config.PHASE1_EPOCHS} | "
            f"Train L:{tr_loss:.4f} A:{tr_acc:.4f} | "
            f"Val L:{vl_loss:.4f} A:{vl_acc:.4f} | {dt:.1f}s"
        )

        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

    # ── Phase 2: Full fine-tuning ──
    print(f"\n{'='*60}")
    print(f"  Phase 2: Full Fine-Tuning ({config.PHASE2_EPOCHS} epochs, LR={config.PHASE2_LR})")
    print(f"{'='*60}")
    unfreeze_all(model)
    optimizer = Adam(model.parameters(), lr=config.PHASE2_LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    patience_counter = 0

    for epoch in range(1, config.PHASE2_EPOCHS + 1):
        global_epoch = config.PHASE1_EPOCHS + epoch
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device
        )
        vl_loss, vl_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(vl_loss)
        dt = time.time() - t0

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        print(
            f"  Epoch {global_epoch:02d}/{config.TOTAL_EPOCHS} | "
            f"Train L:{tr_loss:.4f} A:{tr_acc:.4f} | "
            f"Val L:{vl_loss:.4f} A:{vl_acc:.4f} | {dt:.1f}s"
        )

        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                print(f"  >> Early stopping at epoch {global_epoch}")
                break

    # Restore best and save
    model.load_state_dict(best_model_wts)
    torch.save(best_model_wts, save_path)
    print(f"  >> Best model saved: {save_path} (val_loss={best_val_loss:.4f})")

    return model, history
