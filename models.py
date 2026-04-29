"""
models.py — Transfer-learning model factory for ResNet50, EfficientNet-B0, MobileNetV2.
"""
import torch.nn as nn
from torchvision import models

import config


def _freeze_backbone(model):
    """Freeze all parameters except the final classifier head."""
    for param in model.parameters():
        param.requires_grad = False
    # Unfreeze the classifier (last layer) — differs per architecture
    for param in _get_classifier(model).parameters():
        param.requires_grad = True


def _unfreeze_all(model):
    """Unfreeze every parameter for full fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True


def _get_classifier(model):
    """Return the classifier module (for freezing/unfreezing)."""
    if hasattr(model, "fc"):          # ResNet
        return model.fc
    elif hasattr(model, "classifier"):  # EfficientNet, MobileNet
        return model.classifier
    raise AttributeError("Unknown classifier attribute")


def get_model(name: str, num_classes: int = config.NUM_CLASSES):
    """
    Build a pretrained model with a replaced classification head.

    Args:
        name: one of 'ResNet50', 'EfficientNet-B0', 'MobileNetV2'
        num_classes: number of output classes

    Returns:
        model (nn.Module)
    """
    name_lower = name.lower().replace("-", "")

    if name_lower == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )

    elif name_lower == "efficientnetb0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )

    elif name_lower == "mobilenetv2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V2
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )

    else:
        raise ValueError(f"Unknown model name: {name}")

    return model


def freeze_backbone(model):
    """Public wrapper."""
    _freeze_backbone(model)


def unfreeze_all(model):
    """Public wrapper."""
    _unfreeze_all(model)
