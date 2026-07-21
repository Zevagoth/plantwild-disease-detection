"""PlantWild dataset loader."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

MIN_SAMPLES_PER_CLASS = 5
VALID_EXT = {".jpg", ".jpeg", ".png"}


def collect_manifest(root: Path) -> pd.DataFrame:
    """Walk class directories and collect (path, class_name) records.

    Expected layout after unzipping plantwild.zip:
      <root>/images/<class_name>/*.jpg
    """
    rows = []
    images_dir = root / "images" if (root / "images").is_dir() else root
    if not images_dir.is_dir():
        return pd.DataFrame(rows)
    for cls_dir in sorted(images_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        for f in cls_dir.iterdir():
            if f.is_file() and f.suffix.lower() in VALID_EXT:
                rows.append({
                    "path": str(f),
                    "class_name": cls_dir.name.strip(),
                })
    return pd.DataFrame(rows)


def filter_small_classes(df: pd.DataFrame, min_count: int = MIN_SAMPLES_PER_CLASS) -> pd.DataFrame:
    counts = df["class_name"].value_counts()
    keep = counts[counts >= min_count].index
    return df[df["class_name"].isin(keep)].reset_index(drop=True)


def make_label_encoding(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    classes = sorted(df["class_name"].unique().tolist())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    df = df.copy()
    df["label"] = df["class_name"].map(cls_to_idx)
    return df.reset_index(drop=True), classes


class PlantWildDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row["path"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(row["label"])
