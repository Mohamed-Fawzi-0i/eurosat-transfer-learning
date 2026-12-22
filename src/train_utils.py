"""Training loop, evaluation and metrics.

Deliberately plain PyTorch: no trainer library, so every line can be
explained in an interview.
"""
from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """One pass over the training set. Returns (mean loss, accuracy)."""
    model.train()
    running_loss, correct, seen = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)

    return running_loss / seen, correct / seen


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Return (mean loss, predictions, true labels) without touching gradients."""
    model.eval()
    running_loss, seen = 0.0, 0
    preds: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        running_loss += loss.item() * labels.size(0)
        seen += labels.size(0)
        preds.append(logits.argmax(dim=1).cpu().numpy())
        labels_all.append(labels.cpu().numpy())

    return running_loss / seen, np.concatenate(preds), np.concatenate(labels_all)


@torch.no_grad()
def extract_features(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run the frozen backbone once and keep its 512-d output per image.

    This is the whole trick behind feature extraction: the expensive part runs
    exactly once, then a tiny classifier trains on the cached vectors.
    """
    model.eval()
    features, labels_all = [], []
    for images, labels in loader:
        images = images.to(device)
        feats = model(images)
        features.append(feats.cpu())
        labels_all.append(labels)
    return torch.cat(features), torch.cat(labels_all)


def classification_metrics(preds: np.ndarray, labels: np.ndarray, class_names: List[str]) -> Dict:
    """Accuracy, macro-F1 and a per-class breakdown (no scikit-learn needed)."""
    n_classes = len(class_names)
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    for true, pred in zip(labels, preds):
        confusion[int(true), int(pred)] += 1

    accuracy = float((preds == labels).mean())

    per_class = {}
    f1_scores = []
    for idx, name in enumerate(class_names):
        tp = int(confusion[idx, idx])
        fp = int(confusion[:, idx].sum() - tp)
        fn = int(confusion[idx, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        f1_scores.append(f1)
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": int(confusion[idx, :].sum()),
        }

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(float(np.mean(f1_scores)), 4),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class Timer:
    """Tiny context manager so every experiment records its own wall time."""

    def __init__(self) -> None:
        self.seconds = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.time()
        return self

    def __exit__(self, *exc) -> None:
        self.seconds = round(time.time() - self._start, 1)
