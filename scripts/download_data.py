"""Download EuroSAT (RGB) and unpack the 10 class folders.

    python scripts/download_data.py            # -> data/eurosat/<ClassName>/*.jpg

EuroSAT is released under the MIT licence by its authors; the imagery comes
from ESA's Copernicus Sentinel-2 open data. Citation is in the README.
"""
from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip"
CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/eurosat"))
    parser.add_argument("--per-class", type=int, default=0, help="keep only the first N images per class (0 = all)")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out.parent / "EuroSAT_RGB.zip"

    if not archive.exists():
        print(f"downloading {URL} -> {archive}")
        urllib.request.urlretrieve(URL, archive)
    print(f"archive: {archive} ({archive.stat().st_size/1e6:.0f} MB)")

    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".jpg")]
        print(f"{len(members)} images in the archive")
        counts: dict[str, int] = {}
        for member in members:
            parts = member.split("/")
            if len(parts) < 2:
                continue
            class_name, filename = parts[-2], parts[-1]
            if class_name not in CLASSES:
                continue
            if args.per_class and counts.get(class_name, 0) >= args.per_class:
                continue
            target = args.out / class_name / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as dst:
                dst.write(src.read())
            counts[class_name] = counts.get(class_name, 0) + 1

    for name in CLASSES:
        print(f"  {name:22s} {counts.get(name, 0)} images")


if __name__ == "__main__":
    main()
