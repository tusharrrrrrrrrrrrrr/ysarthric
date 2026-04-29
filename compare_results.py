"""
compare_results.py — Standalone script to load trained models, run on test set,
and generate publication-quality comparison graphs.

Run independently:
    python compare_results.py

Outputs (all saved to outputs/comparison/):
    1. bar_comparison.png         — Accuracy / F1 / Precision / Recall bars
    2. confusion_matrices.png     — Side-by-side confusion matrices
    3. roc_curves.png             — ROC curves with AUC for all 3 models
    4. radar_chart.png            — Spider/radar chart of all metrics
    5. metrics_table.png          — Visual metrics table
    6. full_report.png            — Combined single-figure summary
"""

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
import pandas as pd

import torch
import torch.nn as nn
from torch.nn.functional import softmax
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve,
)
from tqdm import tqdm

# ── Import project modules ────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from models import get_model
from dataset import get_speaker_independent_splits, get_dataloaders

# ── Output directory ──────────────────────────────────────────────────
COMP_DIR = os.path.join(config.OUTPUT_DIR, "comparison")
os.makedirs(COMP_DIR, exist_ok=True)

# ── Model .pth file mapping ───────────────────────────────────────────
PTH_MAP = {
    "ResNet50":       os.path.join(config.OUTPUT_DIR, "ResNet50_best.pth"),
    "EfficientNet-B0": os.path.join(config.OUTPUT_DIR, "EfficientNet-B0_best.pth"),
    "MobileNetV2":    os.path.join(config.OUTPUT_DIR, "MobileNetV2_best.pth"),
}

# ── Aesthetic settings ────────────────────────────────────────────────
MODEL_COLORS = {
    "ResNet50":       "#2196F3",   # Blue
    "EfficientNet-B0": "#4CAF50",  # Green
    "MobileNetV2":    "#FF5722",   # Deep orange
}
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "figure.dpi":       150,
    "savefig.dpi":      150,
    "savefig.bbox":     "tight",
})


# ══════════════════════════════════════════════════════════════════════
# 1.  Load & evaluate models
# ══════════════════════════════════════════════════════════════════════

def load_model(name: str) -> nn.Module:
    """Load a trained model from its .pth checkpoint."""
    pth = PTH_MAP[name]
    if not os.path.exists(pth):
        raise FileNotFoundError(f"Checkpoint not found: {pth}")
    model = get_model(name)
    state = torch.load(pth, map_location=config.DEVICE)
    model.load_state_dict(state)
    model.to(config.DEVICE)
    model.eval()
    print(f"  ✓ Loaded {name} from {pth}")
    return model


@torch.no_grad()
def run_inference(model: nn.Module, loader):
    """Return true labels, predicted labels, and class probabilities."""
    all_labels, all_preds, all_probs = [], [], []
    criterion = nn.CrossEntropyLoss()
    total_loss, total_correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="    Infer", leave=False):
        images = images.to(config.DEVICE, non_blocking=True)
        labels = labels.to(config.DEVICE, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=config.USE_AMP):
            outputs = model(images)
            loss = criterion(outputs, labels)

        probs = softmax(outputs, dim=1).cpu().numpy()
        preds = outputs.argmax(dim=1)

        total_loss   += loss.item() * images.size(0)
        total_correct += preds.eq(labels).sum().item()
        total        += labels.size(0)

        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_probs.extend(probs.tolist())

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
        total_loss / total,
        total_correct / total,
    )


def collect_all_results(test_loader):
    """Evaluate all three models and collect metrics."""
    results = {}
    for name in PTH_MAP:
        print(f"\n  Evaluating {name}...")
        model = load_model(name)
        y_true, y_pred, y_probs, loss, acc = run_inference(model, test_loader)
        report = classification_report(
            y_true, y_pred,
            target_names=config.CLASS_NAMES,
            output_dict=True,
        )
        results[name] = {
            "y_true":  y_true,
            "y_pred":  y_pred,
            "y_probs": y_probs,
            "loss":    loss,
            "acc":     acc,
            "report":  report,
            "cm":      confusion_matrix(y_true, y_pred),
        }
        del model
        torch.cuda.empty_cache()
    return results


# ══════════════════════════════════════════════════════════════════════
# 2.  Individual plots
# ══════════════════════════════════════════════════════════════════════

def plot_bar_comparison(results: dict):
    """Grouped bar chart: Accuracy, Macro-F1, Macro-Precision, Macro-Recall."""
    metrics = ["Accuracy", "Macro F1", "Macro Precision", "Macro Recall"]
    model_names = list(results.keys())

    def get_vals(name):
        r = results[name]["report"]
        return [
            results[name]["acc"],
            r["macro avg"]["f1-score"],
            r["macro avg"]["precision"],
            r["macro avg"]["recall"],
        ]

    data = {name: get_vals(name) for name in model_names}

    x = np.arange(len(metrics))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11, 6))

    for i, name in enumerate(model_names):
        bars = ax.bar(
            x + i * width, data[name], width,
            label=name,
            color=MODEL_COLORS[name],
            alpha=0.88,
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, val in zip(bars, data[name]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            )

    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance Comparison — Key Metrics", fontsize=15, fontweight="bold", pad=14)
    ax.legend(fontsize=11, framealpha=0.3)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    fig.tight_layout()
    path = os.path.join(COMP_DIR, "bar_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ Saved: bar_comparison.png")


def plot_confusion_matrices(results: dict):
    """Side-by-side confusion matrices for all models."""
    model_names = list(results.keys())
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Confusion Matrices — All Models", fontsize=16, fontweight="bold", y=1.02)

    for ax, name in zip(axes, model_names):
        cm = results[name]["cm"]
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        sns.heatmap(
            cm_norm, annot=False, fmt="", cmap="Blues",
            xticklabels=config.CLASS_NAMES,
            yticklabels=config.CLASS_NAMES,
            ax=ax, cbar=False, linewidths=0.5,
        )
        # Annotate with count + percentage
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(
                    j + 0.5, i + 0.4,
                    f"{cm[i, j]}",
                    ha="center", va="center", fontsize=14,
                    fontweight="bold", color=color,
                )
                ax.text(
                    j + 0.5, i + 0.65,
                    f"({cm_norm[i, j]*100:.1f}%)",
                    ha="center", va="center", fontsize=9, color=color,
                )

        acc = results[name]["acc"]
        ax.set_title(f"{name}\nAcc: {acc:.3f}", fontsize=12, fontweight="bold",
                     color=MODEL_COLORS[name])
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("Actual", fontsize=10)

    fig.tight_layout()
    path = os.path.join(COMP_DIR, "confusion_matrices.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: confusion_matrices.png")


def plot_roc_curves(results: dict):
    """ROC curves with AUC for binary or multi-class."""
    fig, ax = plt.subplots(figsize=(8, 7))

    # Diagonal reference
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1.2, label="Random (AUC=0.50)")

    for name in results:
        y_true  = results[name]["y_true"]
        y_probs = results[name]["y_probs"]

        if config.NUM_CLASSES == 2:
            # Binary: use probability of positive class
            fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=MODEL_COLORS[name], linewidth=2.2,
                    label=f"{name}  (AUC = {roc_auc:.4f})")
        else:
            # Macro-average for multi-class
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(y_true, classes=list(range(config.NUM_CLASSES)))
            fpr_all, tpr_all = [], []
            for c in range(config.NUM_CLASSES):
                fpr_c, tpr_c, _ = roc_curve(y_bin[:, c], y_probs[:, c])
                fpr_all.append(fpr_c)
                tpr_all.append(tpr_c)
            all_fpr = np.unique(np.concatenate(fpr_all))
            mean_tpr = np.zeros_like(all_fpr)
            for fpr_c, tpr_c in zip(fpr_all, tpr_all):
                mean_tpr += np.interp(all_fpr, fpr_c, tpr_c)
            mean_tpr /= config.NUM_CLASSES
            roc_auc = auc(all_fpr, mean_tpr)
            ax.plot(all_fpr, mean_tpr, color=MODEL_COLORS[name], linewidth=2.2,
                    label=f"{name}  (Macro AUC = {roc_auc:.4f})")

    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — All Models", fontsize=15, fontweight="bold", pad=12)
    ax.legend(fontsize=11, loc="lower right", framealpha=0.3)
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    path = os.path.join(COMP_DIR, "roc_curves.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ Saved: roc_curves.png")


def plot_radar_chart(results: dict):
    """Radar / spider chart comparing all metrics per model."""
    categories = ["Accuracy", "Macro F1", "Macro\nPrecision", "Macro\nRecall",
                  "Dysarthric\nF1", "Control\nF1"]
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=7, color="grey")
    ax.grid(color="grey", linestyle="--", linewidth=0.5, alpha=0.5)

    for name in results:
        r = results[name]["report"]
        cls_names = config.CLASS_NAMES
        # Dysarthric = class index 1, Control = class index 0
        dys_name = cls_names[1] if len(cls_names) > 1 else cls_names[0]
        ctrl_name = cls_names[0]

        values = [
            results[name]["acc"],
            r["macro avg"]["f1-score"],
            r["macro avg"]["precision"],
            r["macro avg"]["recall"],
            r.get(dys_name, {}).get("f1-score", 0),
            r.get(ctrl_name, {}).get("f1-score", 0),
        ]
        values += values[:1]

        ax.plot(angles, values, linewidth=2.2, linestyle="solid",
                color=MODEL_COLORS[name], label=name)
        ax.fill(angles, values, alpha=0.12, color=MODEL_COLORS[name])

    ax.set_title("Model Metrics — Radar Chart", fontsize=15, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=11)

    fig.tight_layout()
    path = os.path.join(COMP_DIR, "radar_chart.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: radar_chart.png")


def plot_metrics_table(results: dict):
    """Styled metrics table as an image."""
    rows = []
    for name in results:
        r = results[name]["report"]
        cls = config.CLASS_NAMES
        row = {
            "Model": name,
            "Accuracy": f"{results[name]['acc']:.4f}",
            "Loss":     f"{results[name]['loss']:.4f}",
        }
        for c in cls:
            row[f"{c} Prec"] = f"{r.get(c, {}).get('precision', 0):.4f}"
            row[f"{c} Rec"]  = f"{r.get(c, {}).get('recall', 0):.4f}"
            row[f"{c} F1"]   = f"{r.get(c, {}).get('f1-score', 0):.4f}"
        row["Macro F1"]    = f"{r['macro avg']['f1-score']:.4f}"
        row["Weighted F1"] = f"{r['weighted avg']['f1-score']:.4f}"
        rows.append(row)

    df = pd.DataFrame(rows)

    # Save CSV
    csv_path = os.path.join(COMP_DIR, "full_metrics.csv")
    df.to_csv(csv_path, index=False)
    print(f"  ✓ Saved: full_metrics.csv")

    # Visual table
    fig, ax = plt.subplots(figsize=(max(14, len(df.columns) * 1.3), 3))
    ax.axis("off")

    col_labels = list(df.columns)
    cell_text  = df.values.tolist()
    colors     = []
    row_colors = [MODEL_COLORS["ResNet50"] + "22",
                  MODEL_COLORS["EfficientNet-B0"] + "22",
                  MODEL_COLORS["MobileNetV2"] + "22"]

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.2)

    # Header style
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#263238")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Row colors
    for i, color in enumerate(row_colors[:len(rows)]):
        for j in range(len(col_labels)):
            table[i + 1, j].set_facecolor(color)

    ax.set_title("Complete Metrics Table", fontsize=14, fontweight="bold", pad=10, y=0.85)
    fig.tight_layout()
    path = os.path.join(COMP_DIR, "metrics_table.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: metrics_table.png")

    return df


def plot_class_wise_f1(results: dict):
    """Per-class F1 score comparison grouped by class."""
    cls_names = config.CLASS_NAMES
    model_names = list(results.keys())
    n_classes = len(cls_names)

    x = np.arange(n_classes)
    width = 0.22
    fig, ax = plt.subplots(figsize=(9, 6))

    for i, name in enumerate(model_names):
        f1_vals = [results[name]["report"].get(c, {}).get("f1-score", 0) for c in cls_names]
        bars = ax.bar(
            x + i * width, f1_vals, width,
            label=name, color=MODEL_COLORS[name],
            alpha=0.88, edgecolor="white", linewidth=0.8,
        )
        for bar, val in zip(bars, f1_vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom",
                    fontsize=8.5, fontweight="bold")

    ax.set_xticks(x + width)
    ax.set_xticklabels(cls_names, fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1-Score", fontsize=12)
    ax.set_title("Per-Class F1-Score Comparison", fontsize=15, fontweight="bold", pad=12)
    ax.legend(fontsize=11, framealpha=0.3)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    fig.tight_layout()
    path = os.path.join(COMP_DIR, "classwise_f1.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ Saved: classwise_f1.png")


def plot_full_summary(results: dict, df_table: pd.DataFrame):
    """
    Combined publication-quality summary figure:
        [Confusion matrices across top]
        [Bar chart | ROC | Radar] across bottom
    """
    fig = plt.figure(figsize=(22, 14))
    fig.patch.set_facecolor("#FAFAFA")

    gs = gridspec.GridSpec(
        2, 3, figure=fig,
        hspace=0.38, wspace=0.32,
        top=0.92, bottom=0.06, left=0.05, right=0.97,
    )

    model_names = list(results.keys())

    # ── Row 0: Confusion matrices ──────────────────────────────────
    cm_axes = [fig.add_subplot(gs[0, j]) for j in range(3)]
    for ax, name in zip(cm_axes, model_names):
        cm      = results[name]["cm"]
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        sns.heatmap(cm_norm, annot=False, fmt="", cmap="Blues",
                    xticklabels=config.CLASS_NAMES,
                    yticklabels=config.CLASS_NAMES,
                    ax=ax, cbar=False, linewidths=0.5)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(j + 0.5, i + 0.38, f"{cm[i, j]}",
                        ha="center", va="center", fontsize=13,
                        fontweight="bold", color=color)
                ax.text(j + 0.5, i + 0.65, f"({cm_norm[i, j]*100:.1f}%)",
                        ha="center", va="center", fontsize=9, color=color)
        ax.set_title(f"{name}  (Acc: {results[name]['acc']:.3f})",
                     fontsize=11, fontweight="bold", color=MODEL_COLORS[name])
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("Actual", fontsize=9)

    # ── Row 1 col 0: Bar comparison ───────────────────────────────
    ax_bar = fig.add_subplot(gs[1, 0])
    metrics  = ["Accuracy", "Macro F1", "Precision", "Recall"]
    x        = np.arange(len(metrics))
    width    = 0.25
    for i, name in enumerate(model_names):
        r    = results[name]["report"]
        vals = [results[name]["acc"], r["macro avg"]["f1-score"],
                r["macro avg"]["precision"], r["macro avg"]["recall"]]
        bars = ax_bar.bar(x + i * width, vals, width, label=name,
                          color=MODEL_COLORS[name], alpha=0.88, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax_bar.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.006,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax_bar.set_xticks(x + width)
    ax_bar.set_xticklabels(metrics, fontsize=9)
    ax_bar.set_ylim(0, 1.15)
    ax_bar.set_title("Key Metrics", fontsize=12, fontweight="bold")
    ax_bar.legend(fontsize=8, framealpha=0.3)
    ax_bar.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax_bar.set_axisbelow(True)

    # ── Row 1 col 1: ROC ─────────────────────────────────────────
    ax_roc = fig.add_subplot(gs[1, 1])
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1.2, label="Random")
    for name in model_names:
        y_true  = results[name]["y_true"]
        y_probs = results[name]["y_probs"]
        if config.NUM_CLASSES == 2:
            fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
            roc_auc = auc(fpr, tpr)
            ax_roc.plot(fpr, tpr, color=MODEL_COLORS[name], linewidth=2,
                        label=f"{name} ({roc_auc:.3f})")
        else:
            from sklearn.preprocessing import label_binarize
            y_bin  = label_binarize(y_true, classes=list(range(config.NUM_CLASSES)))
            fpr_all, tpr_all = [], []
            for c in range(config.NUM_CLASSES):
                fc, tc, _ = roc_curve(y_bin[:, c], y_probs[:, c])
                fpr_all.append(fc); tpr_all.append(tc)
            all_fpr = np.unique(np.concatenate(fpr_all))
            mean_tpr = sum(np.interp(all_fpr, f, t) for f, t in zip(fpr_all, tpr_all)) / config.NUM_CLASSES
            roc_auc = auc(all_fpr, mean_tpr)
            ax_roc.plot(all_fpr, mean_tpr, color=MODEL_COLORS[name], linewidth=2,
                        label=f"{name} ({roc_auc:.3f})")
    ax_roc.set_xlim([-0.01, 1.01])
    ax_roc.set_ylim([-0.01, 1.05])
    ax_roc.set_xlabel("FPR", fontsize=9); ax_roc.set_ylabel("TPR", fontsize=9)
    ax_roc.set_title("ROC Curves (AUC)", fontsize=12, fontweight="bold")
    ax_roc.legend(fontsize=8, loc="lower right", framealpha=0.3)
    ax_roc.grid(True, linestyle="--", alpha=0.3)

    # ── Row 1 col 2: Radar ───────────────────────────────────────
    ax_rad = fig.add_subplot(gs[1, 2], polar=True)
    categories = ["Accuracy", "Macro F1", "Macro\nPrec", "Macro\nRec", "Dys F1", "Ctrl F1"]
    N      = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)] + [0]
    ax_rad.set_theta_offset(np.pi / 2); ax_rad.set_theta_direction(-1)
    ax_rad.set_xticks(angles[:-1]); ax_rad.set_xticklabels(categories, fontsize=8)
    ax_rad.set_ylim(0, 1); ax_rad.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_rad.set_yticklabels(["0.4", "0.6", "0.8", "1.0"], fontsize=6, color="grey")
    for name in model_names:
        r   = results[name]["report"]
        cls = config.CLASS_NAMES
        vals = [
            results[name]["acc"],
            r["macro avg"]["f1-score"],
            r["macro avg"]["precision"],
            r["macro avg"]["recall"],
            r.get(cls[1] if len(cls) > 1 else cls[0], {}).get("f1-score", 0),
            r.get(cls[0], {}).get("f1-score", 0),
        ] + [results[name]["acc"]]
        ax_rad.plot(angles, vals, linewidth=2, color=MODEL_COLORS[name], label=name)
        ax_rad.fill(angles, vals, alpha=0.1, color=MODEL_COLORS[name])
    ax_rad.set_title("Radar Chart", fontsize=12, fontweight="bold", pad=15)
    ax_rad.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=8)

    # ── Main title ────────────────────────────────────────────────
    fig.suptitle(
        "Dysarthric Speech Detection — Model Comparison Report",
        fontsize=18, fontweight="bold", y=0.97,
    )

    path = os.path.join(COMP_DIR, "full_report.png")
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓ Saved: full_report.png")


# ══════════════════════════════════════════════════════════════════════
# 3.  Main
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  MODEL COMPARISON PIPELINE")
    print("=" * 65)
    print(f"  Device  : {config.DEVICE}")
    print(f"  Classes : {config.CLASS_NAMES}")
    print(f"  Output  : {COMP_DIR}")
    print("=" * 65)

    # Load test split (same deterministic split as training)
    print("\n[1/3] Building test dataset...")
    _, _, test_ds, stats = get_speaker_independent_splits()
    _, _, test_loader = get_dataloaders(
        # Dummy train/val datasets (not used)
        test_ds, test_ds, test_ds
    )
    # Use only the third loader (test)
    from dataset import get_dataloaders as _gdl
    import torch.utils.data as D
    test_loader = D.DataLoader(
        test_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )
    print(f"  Test samples : {len(test_ds)}")

    # Evaluate all models
    print("\n[2/3] Running inference on all models...")
    results = collect_all_results(test_loader)

    # Generate all plots
    print("\n[3/3] Generating comparison plots...")
    plot_bar_comparison(results)
    plot_confusion_matrices(results)
    plot_roc_curves(results)
    plot_radar_chart(results)
    df_table = plot_metrics_table(results)
    plot_class_wise_f1(results)
    plot_full_summary(results, df_table)

    print(f"\n{'='*65}")
    print(f"  ALL DONE — outputs saved to: {COMP_DIR}")
    print(f"{'='*65}")
    print("\n  Files generated:")
    for f in sorted(os.listdir(COMP_DIR)):
        print(f"    • {f}")


if __name__ == "__main__":
    main()