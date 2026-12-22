"""Load the trained checkpoint and turn an uploaded image into a prediction."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torchvision import transforms

from src.config import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE
from src.model import build_resnet18


class LandUseClassifier:
    """Wraps the checkpoint in the exact preprocessing used at evaluation time."""

    def __init__(self, checkpoint_path: str | Path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.class_names: List[str] = checkpoint["class_names"]
        self.class_names_ar: Dict[str, str] = checkpoint.get("class_names_ar", {})
        self.img_size: int = checkpoint.get("img_size", IMG_SIZE)
        self.version = f"resnet18-eurosat@{Path(checkpoint_path).stat().st_mtime_ns}"

        self.model = build_resnet18(len(self.class_names), pretrained=False)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

        # Must match src.data.build_transforms(train=False).
        self.transform = transforms.Compose(
            [
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    checkpoint.get("mean", IMAGENET_MEAN), checkpoint.get("std", IMAGENET_STD)
                ),
            ]
        )

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 3) -> Tuple[dict, List[dict], float]:
        """Return (best prediction, top-k list, milliseconds spent in the model)."""
        tensor = self.transform(image.convert("RGB")).unsqueeze(0)
        started = time.perf_counter()
        probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        latency_ms = (time.perf_counter() - started) * 1000

        top = torch.topk(probabilities, k=min(top_k, len(self.class_names)))
        results = [
            {
                "label": self.class_names[idx],
                "label_ar": self.class_names_ar.get(self.class_names[idx], ""),
                "probability": round(float(prob), 4),
            }
            for prob, idx in zip(top.values.tolist(), top.indices.tolist())
        ]
        return results[0], results, round(latency_ms, 2)
