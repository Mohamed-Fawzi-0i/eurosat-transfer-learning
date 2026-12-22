"""Figures for the README. Written to PNG so they render on GitHub."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")  # no display in Colab/Docker/CI
import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_training_curves(history: Dict[str, Dict[str, List[float]]], out_path: Path) -> None:
    """Accuracy per epoch for each experiment that trains epoch by epoch."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, curve in history.items():
        epochs = range(1, len(curve["val_accuracy"]) + 1)
        ax.plot(epochs, curve["val_accuracy"], marker="o", label=f"{name} (val)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy")
    ax.set_title("Validation accuracy while training")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_confusion_matrix(confusion: np.ndarray, class_names: Sequence[str], out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(confusion, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)

    total = confusion.sum()
    for i in range(confusion.shape[0]):
        for j in range(confusion.shape[1]):
            value = confusion[i, j]
            if value:
                share = value / total * 100
                ax.text(
                    j, i, f"{value}\n{share:.1f}%", ha="center", va="center", fontsize=7,
                    color="white" if value > confusion.max() * 0.5 else "black",
                )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_predictions(
    images: torch.Tensor,
    true_labels: Sequence[int],
    pred_labels: Sequence[int],
    class_names: Sequence[str],
    mean: Sequence[float],
    std: Sequence[float],
    out_path: Path,
    columns: int = 4,
) -> None:
    """A grid of test images with true vs predicted class."""
    n = len(images)
    rows = int(np.ceil(n / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.6, rows * 2.9))
    axes = np.atleast_2d(axes)

    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)

    for idx in range(rows * columns):
        ax = axes[idx // columns, idx % columns]
        ax.axis("off")
        if idx >= n:
            continue
        img = (images[idx] * std_t + mean_t).clamp(0, 1).permute(1, 2, 0).numpy()
        ax.imshow(img)
        true_name = class_names[true_labels[idx]]
        pred_name = class_names[pred_labels[idx]]
        correct = true_name == pred_name
        ax.set_title(
            f"true: {true_name}\npred: {pred_name}",
            fontsize=7,
            color="#1a7f37" if correct else "#b3261e",
        )
    fig.suptitle("Fine-tuned ResNet18 on held-out test images", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
