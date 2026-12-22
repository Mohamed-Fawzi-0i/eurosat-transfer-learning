"""Constants shared by training and by the API.

Keeping them in one place is the reason the API can never disagree with
training about image size, class order or normalisation.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "eurosat"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# ImageFolder sorts class folders alphabetically; we keep the same order so a
# label index means the same thing in training, in metrics and in the API.
CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

CLASS_NAMES_AR = {
    "AnnualCrop": "محاصيل موسمية",
    "Forest": "غابة",
    "HerbaceousVegetation": "نباتات عشبية",
    "Highway": "طريق سريع",
    "Industrial": "منطقة صناعية",
    "Pasture": "مراعى",
    "PermanentCrop": "محاصيل دائمة",
    "Residential": "منطقة سكنية",
    "River": "نهر",
    "SeaLake": "بحر/بحيرة",
}

# EuroSAT images are 64x64. We upscale to 128 so the ImageNet features have
# something to work with (see README: "why 128 and not 224").
IMG_SIZE = 128

# The statistics the pretrained weights were trained with. Using different
# numbers here is one of the classic transfer-learning mistakes.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SEED = 42

# How many images per class go into each split (700 per class are available).
SPLIT_SIZES = {"train": 450, "val": 125, "test": 125}
