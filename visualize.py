"""
visualize.py — Plotting and reporting utilities.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

import config


def plot_training_curves(history, model_name):
    """Save individual accuracy and loss plots."""
    epochs = range(1, len(history["train_loss"]) + 1)
    out = config.OUTPUT_DIR

    # ── Accuracy plot ──
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train_acc"], "o-", label="Train Accuracy", linewidth=2)
    ax.plot(epochs, history["val_acc"], "s-", label="Val Accuracy", linewidth=2)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title(f"{model_name} — Accuracy over Epochs", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    phase1_end = config.PHASE1_EPOCHS
    ax.axvline(x=phase1_end + 0.5, color="gray", linestyle="--", alpha=0.6, label="Phase boundary")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"{model_name}_accuracy.png"), dpi=150)
    plt.close(fig)

    # ── Loss plot ──
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train_loss"], "o-", label="Train Loss", linewidth=2, color="tab:red")
    ax.plot(epochs, history["val_loss"], "s-", label="Val Loss", linewidth=2, color="tab:orange")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title(f"{model_name} — Loss over Epochs", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.axvline(x=phase1_end + 0.5, color="gray", linestyle="--", alpha=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"{model_name}_loss.png"), dpi=150)
    plt.close(fig)

    print(f"  ✓ Plots saved → {model_name}_accuracy.png, {model_name}_loss.png")


def plot_confusion_matrix(y_true, y_pred, model_name):
    """Save confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"{model_name} — Confusion Matrix", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(config.OUTPUT_DIR, f"{model_name}_confusion_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Confusion matrix saved → {model_name}_confusion_matrix.png")


def print_classification_report(y_true, y_pred, model_name):
    """Print sklearn classification report to console."""
    print(f"\n{'─'*60}")
    print(f"  Classification Report — {model_name}")
    print(f"{'─'*60}")
    report = classification_report(y_true, y_pred, target_names=config.CLASS_NAMES, digits=4)
    print(report)
    return classification_report(y_true, y_pred, target_names=config.CLASS_NAMES, output_dict=True)


def save_comparison_csv(all_results):
    """Save comparison CSV with metrics from all models."""
    rows = []
    for model_name, report_dict in all_results.items():
        rows.append({
            "Model": model_name,
            "Accuracy": round(report_dict["accuracy"], 4),
            "Control_Precision": round(report_dict["Control"]["precision"], 4),
            "Control_Recall": round(report_dict["Control"]["recall"], 4),
            "Control_F1": round(report_dict["Control"]["f1-score"], 4),
            "Dysarthric_Precision": round(report_dict["Dysarthric"]["precision"], 4),
            "Dysarthric_Recall": round(report_dict["Dysarthric"]["recall"], 4),
            "Dysarthric_F1": round(report_dict["Dysarthric"]["f1-score"], 4),
            "Macro_F1": round(report_dict["macro avg"]["f1-score"], 4),
            "Weighted_F1": round(report_dict["weighted avg"]["f1-score"], 4),
        })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(config.OUTPUT_DIR, "model_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n  ✓ Comparison CSV saved → {csv_path}")

    # Also print the table
    print(f"\n{'='*80}")
    print("  MODEL COMPARISON TABLE")
    print(f"{'='*80}")
    print(df.to_string(index=False))
    print()

    return df
