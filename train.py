"""Train three models on EuroSAT and write the numbers the README quotes.

    python train.py --data-dir data/eurosat

Experiments, in the order they run:

1. scratch       - a small CNN trained from random weights (the control group)
2. feature_extract - frozen ImageNet ResNet18 + a linear classifier on its
                     cached features (transfer learning, cheapest form)
3. fine_tune     - the same ResNet18 with the last block unfrozen

Everything lands in artifacts/ (checkpoint + metrics.json) and docs/figures/.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    DATA_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    SEED,
    SPLIT_SIZES,
)
from src.data import EuroSATSubset, build_splits, build_transforms
from src.model import SmallCNN, build_resnet18, freeze_all, unfreeze_last_block
from src.plots import plot_confusion_matrix, plot_predictions, plot_training_curves
from src.train_utils import (
    Timer,
    classification_metrics,
    count_parameters,
    evaluate,
    extract_features,
    train_one_epoch,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loaders(data_dir: Path, batch_size: int, workers: int) -> Dict[str, DataLoader]:
    splits = build_splits(data_dir, CLASS_NAMES)
    for name, items in splits.items():
        print(f"  {name}: {len(items)} images", flush=True)

    loaders = {
        "train": DataLoader(
            EuroSATSubset(splits["train"], train=True),
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
        ),
        # Evaluation loaders never shuffle and never augment.
        "val": DataLoader(
            EuroSATSubset(splits["val"], train=False), batch_size=batch_size, shuffle=False
        ),
        "test": DataLoader(
            EuroSATSubset(splits["test"], train=False), batch_size=batch_size, shuffle=False
        ),
    }
    return loaders


def run_scratch(loaders, device, epochs: int, batch_size: int, results: Dict) -> Dict:
    """Experiment 1: no pretraining at all."""
    print("\n[1/3] small CNN trained from scratch", flush=True)
    set_seed(SEED)
    model = SmallCNN(len(CLASS_NAMES)).to(device)
    print(f"  trainable parameters: {count_parameters(model):,}", flush=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = {"val_accuracy": [], "train_accuracy": []}

    with Timer() as timer:
        for epoch in range(1, epochs + 1):
            train_loss, train_acc = train_one_epoch(model, loaders["train"], optimizer, criterion, device)
            _, val_preds, val_labels = evaluate(model, loaders["val"], criterion, device)
            val_acc = float((val_preds == val_labels).mean())
            history["train_accuracy"].append(round(train_acc, 4))
            history["val_accuracy"].append(round(val_acc, 4))
            print(
                f"  epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
                f"train_acc={train_acc:.4f} val_acc={val_acc:.4f}",
                flush=True,
            )
        _, test_preds, test_labels = evaluate(model, loaders["test"], criterion, device)

    metrics = classification_metrics(test_preds, test_labels, CLASS_NAMES)
    results["scratch"] = {
        "description": "SmallCNN (1.1M params) trained from random weights",
        "trainable_parameters": count_parameters(model),
        "epochs": epochs,
        "seconds": timer.seconds,
        "test": metrics,
    }
    print(f"  test accuracy {metrics['accuracy']:.4f}  macro-F1 {metrics['macro_f1']:.4f}  ({timer.seconds}s)", flush=True)
    return {"history": history, "metrics": metrics}


def run_feature_extraction(loaders, device, epochs: int, results: Dict) -> Dict:
    """Experiment 2: frozen backbone, train only a linear head."""
    print("\n[2/3] frozen ResNet18 + linear classifier on cached features", flush=True)
    set_seed(SEED)
    backbone = build_resnet18(len(CLASS_NAMES), pretrained=True).to(device)
    freeze_all(backbone)
    backbone.fc = nn.Identity()  # output the 512-d pooled features, not logits

    # Same images, no augmentation: we only pass through the network once.
    feature_loaders = {
        name: DataLoader(
            EuroSATSubset(loaders[name].dataset.items, train=False),
            batch_size=loaders[name].batch_size,
            shuffle=False,
        )
        for name in ("train", "val", "test")
    }

    history = {"val_accuracy": [], "train_accuracy": []}
    with Timer() as timer:
        train_x, train_y = extract_features(backbone, feature_loaders["train"], device)
        val_x, val_y = extract_features(backbone, feature_loaders["val"], device)
        test_x, test_y = extract_features(backbone, feature_loaders["test"], device)
        print(f"  features: train {tuple(train_x.shape)} val {tuple(val_x.shape)} test {tuple(test_x.shape)}", flush=True)

        head = nn.Linear(train_x.shape[1], len(CLASS_NAMES)).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
        train_ds = TensorDataset(train_x, train_y)

        best_val, best_state = -1.0, None
        for epoch in range(1, epochs + 1):
            head.train()
            perm = torch.randperm(len(train_ds))
            for start in range(0, len(train_ds), 256):
                idx = perm[start : start + 256]
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(head(train_x[idx].to(device)), train_y[idx].to(device))
                loss.backward()
                optimizer.step()

            head.eval()
            with torch.no_grad():
                train_preds = head(train_x.to(device)).argmax(1).cpu().numpy()
                val_preds = head(val_x.to(device)).argmax(1).cpu().numpy()
            train_acc = float((train_preds == train_y.numpy()).mean())
            val_acc = float((val_preds == val_y.numpy()).mean())
            history["train_accuracy"].append(round(train_acc, 4))
            history["val_accuracy"].append(round(val_acc, 4))
            if val_acc > best_val:
                best_val, best_state = val_acc, {k: v.clone() for k, v in head.state_dict().items()}
            print(f"  epoch {epoch}/{epochs} train_acc={train_acc:.4f} val_acc={val_acc:.4f}", flush=True)

        head.load_state_dict(best_state)
        with torch.no_grad():
            test_preds = head(test_x.to(device)).argmax(1).cpu().numpy()

    metrics = classification_metrics(test_preds, test_y.numpy(), CLASS_NAMES)
    results["feature_extraction"] = {
        "description": "Frozen ImageNet ResNet18 + linear head (512-d features)",
        "trainable_parameters": sum(p.numel() for p in head.parameters()),
        "epochs": epochs,
        "seconds": timer.seconds,
        "best_val_accuracy": round(best_val, 4),
        "test": metrics,
    }
    print(f"  test accuracy {metrics['accuracy']:.4f}  macro-F1 {metrics['macro_f1']:.4f}  ({timer.seconds}s)", flush=True)
    return {"history": history, "metrics": metrics}


def run_fine_tune(loaders, device, epochs: int, results: Dict):
    """Experiment 3: unfreeze the last residual block and train it too."""
    print("\n[3/3] fine-tune ResNet18 (layer4 + classifier trainable)", flush=True)
    set_seed(SEED)
    model = build_resnet18(len(CLASS_NAMES), pretrained=True).to(device)
    unfreeze_last_block(model)
    print(f"  trainable parameters: {count_parameters(model):,} of {sum(p.numel() for p in model.parameters()):,}", flush=True)

    criterion = nn.CrossEntropyLoss()
    # The pretrained block moves slowly; the fresh classifier can move fast.
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4.parameters(), "lr": 1e-4},
            {"params": model.fc.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )

    history = {"val_accuracy": [], "train_accuracy": []}
    best_val, best_state = -1.0, None

    with Timer() as timer:
        for epoch in range(1, epochs + 1):
            train_loss, train_acc = train_one_epoch(model, loaders["train"], optimizer, criterion, device)
            _, val_preds, val_labels = evaluate(model, loaders["val"], criterion, device)
            val_acc = float((val_preds == val_labels).mean())
            history["train_accuracy"].append(round(train_acc, 4))
            history["val_accuracy"].append(round(val_acc, 4))
            if val_acc > best_val:
                best_val = val_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            print(
                f"  epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
                f"train_acc={train_acc:.4f} val_acc={val_acc:.4f}",
                flush=True,
            )

        model.load_state_dict(best_state)
        _, test_preds, test_labels = evaluate(model, loaders["test"], criterion, device)
        # Keep a batch of raw test images for the "predictions" figure.
        sample_images, sample_labels = next(iter(DataLoader(loaders["test"].dataset, batch_size=12, shuffle=False)))
        model.eval()
        with torch.no_grad():
            sample_preds = model(sample_images.to(device)).argmax(1).cpu()

    metrics = classification_metrics(test_preds, test_labels, CLASS_NAMES)
    results["fine_tune"] = {
        "description": "ResNet18 with layer4 + classifier fine-tuned (differential learning rates)",
        "trainable_parameters": count_parameters(model),
        "epochs": epochs,
        "seconds": timer.seconds,
        "best_val_accuracy": round(best_val, 4),
        "test": metrics,
    }
    print(f"  test accuracy {metrics['accuracy']:.4f}  macro-F1 {metrics['macro_f1']:.4f}  ({timer.seconds}s)", flush=True)
    return {"history": history, "metrics": metrics, "model": model, "sample": (sample_images, sample_labels, sample_preds)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="folder with one sub-folder per class")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--epochs-scratch", type=int, default=4)
    parser.add_argument("--epochs-head", type=int, default=40, help="epochs for the linear head on cached features")
    parser.add_argument("--epochs-finetune", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    print(f"torch {torch.__version__} | threads {torch.get_num_threads()}", flush=True)
    print(f"image size: {IMG_SIZE} | splits: {SPLIT_SIZES}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    print("\nloading data from", args.data_dir, flush=True)
    loaders = make_loaders(args.data_dir, args.batch_size, args.workers)

    results: Dict = {
        "config": {
            "image_size": IMG_SIZE,
            "class_names": CLASS_NAMES,
            "split_sizes": SPLIT_SIZES,
            "seed": SEED,
            "batch_size": args.batch_size,
            "device": str(device),
            "torch": torch.__version__,
        }
    }

    scratch = run_scratch(loaders, device, args.epochs_scratch, args.batch_size, results)
    feature = run_feature_extraction(loaders, device, args.epochs_head, results)
    fine = run_fine_tune(loaders, device, args.epochs_finetune, results)

    # ---- figures -------------------------------------------------------
    plot_training_curves(
        {
            "from scratch": scratch["history"],
            "fine-tune": fine["history"],
        },
        args.figures_dir / "training_curves.png",
    )
    plot_confusion_matrix(
        np.array(fine["metrics"]["confusion_matrix"]),
        CLASS_NAMES,
        args.figures_dir / "confusion_matrix.png",
        title=f"Fine-tuned ResNet18, test accuracy {fine['metrics']['accuracy']:.2%}",
    )
    images, labels, preds = fine["sample"]
    plot_predictions(
        images, labels.tolist(), preds.tolist(), CLASS_NAMES,
        IMAGENET_MEAN, IMAGENET_STD, args.figures_dir / "sample_predictions.png",
    )

    # ---- checkpoint + metrics ------------------------------------------
    model = fine["model"]
    checkpoint = {
        "arch": "resnet18",
        "state_dict": model.state_dict(),
        "class_names": CLASS_NAMES,
        "class_names_ar": __import__("src.config", fromlist=["CLASS_NAMES_AR"]).CLASS_NAMES_AR,
        "img_size": IMG_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "val_accuracy": fine["metrics"]["accuracy"],
        "test_accuracy": fine["metrics"]["accuracy"],
    }
    torch.save(checkpoint, args.out_dir / "model.pt")

    results["checkpoint"] = str(args.out_dir / "model.pt")
    results["dataset"] = {
        "name": "EuroSAT (RGB)",
        "source": "https://zenodo.org/records/7711810",
        "licence": "MIT (dataset repository); imagery derived from ESA Copernicus Sentinel-2 open data",
        "citation": "Helber et al., EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification, IEEE JSTARS 2019",
    }
    with open(args.out_dir / "metrics.json", "w") as handle:
        json.dump(results, handle, indent=2)

    print("\n=== summary (test set) ===", flush=True)
    for key in ("scratch", "feature_extraction", "fine_tune"):
        m = results[key]["test"]
        print(f"{key:20s} accuracy={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} time={results[key]['seconds']}s", flush=True)
    print(f"\nwrote {args.out_dir/'model.pt'} and {args.out_dir/'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
