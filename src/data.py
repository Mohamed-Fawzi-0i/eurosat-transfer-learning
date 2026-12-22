"""Dataset and split helpers.

EuroSAT ships as 10 class folders of JPEGs. We build our own deterministic
stratified split (same seed -> same split on any machine) so the numbers in
the README can be reproduced.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, SEED, SPLIT_SIZES

Item = Tuple[Path, int]


def list_items(data_dir: Path, class_names: Sequence[str]) -> Dict[str, List[Path]]:
    """Group every image file by class folder."""
    by_class: Dict[str, List[Path]] = {}
    for idx, name in enumerate(class_names):
        folder = Path(data_dir) / name
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not files:
            raise FileNotFoundError(f"No images found in {folder}")
        by_class[name] = files
    return by_class


def build_splits(
    data_dir: Path,
    class_names: Sequence[str],
    split_sizes: Dict[str, int] = SPLIT_SIZES,
    seed: int = SEED,
) -> Dict[str, List[Item]]:
    """Stratified split: every class contributes the same number of images."""
    by_class = list_items(data_dir, class_names)
    rng = random.Random(seed)
    splits: Dict[str, List[Item]] = {name: [] for name in split_sizes}

    for label, name in enumerate(class_names):
        files = list(by_class[name])
        rng.shuffle(files)
        cursor = 0
        for split_name, size in split_sizes.items():
            chunk = files[cursor : cursor + size]
            cursor += size
            splits[split_name].extend((path, label) for path in chunk)

    for name in splits:
        rng.shuffle(splits[name])
    return splits


def build_transforms(train: bool) -> transforms.Compose:
    """Augmentation for training, plain resize for evaluation.

    Both paths end with the same ImageNet normalisation, because the frozen
    backbone was trained with it.
    """
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),  # satellite images have no "up"
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class EuroSATSubset(Dataset):
    """A list of (image path, label) pairs with a transform applied on the fly."""

    def __init__(self, items: Sequence[Item], train: bool = False):
        self.items = list(items)
        self.transform = build_transforms(train)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, label = self.items[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label
