"""
Dataset loading, auto-splitting, and Kaggle-format detection utilities.
"""

import csv
import os
import platform
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from config import IMAGENET_MEAN, IMAGENET_STD

# Windows DataLoader workers cause issues with the default 'spawn' start method
# when the loader is not created inside if __name__ == "__main__". Use 0 on Windows.
_NUM_WORKERS = 0 if platform.system() == "Windows" else 4


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

def get_transforms(img_size: int, is_train: bool) -> transforms.Compose:
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# Subset wrapper — applies per-split transforms without touching the filesystem
# ---------------------------------------------------------------------------

class SubsetWithTransform(Dataset):
    """Wrap an ImageFolder so each split gets its own transform pipeline."""

    def __init__(self, base: datasets.ImageFolder, indices: List[int], transform):
        self.base = base
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        path, label = self.base.samples[self.indices[idx]]
        image = self.base.loader(path)        # returns a PIL Image
        if self.transform:
            image = self.transform(image)
        return image, label


# ---------------------------------------------------------------------------
# Stratified split
# ---------------------------------------------------------------------------

def _stratified_split(
    dataset: datasets.ImageFolder,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Return (train_indices, val_indices, test_indices) with per-class balance."""
    rng = random.Random(seed)
    class_buckets: Dict[int, List[int]] = defaultdict(list)
    for idx, (_, label) in enumerate(dataset.samples):
        class_buckets[label].append(idx)

    train_idx, val_idx, test_idx = [], [], []
    for indices in class_buckets.values():
        rng.shuffle(indices)
        n = len(indices)
        n_test = max(1, int(n * test_ratio))
        n_val  = max(1, int(n * val_ratio))
        test_idx.extend(indices[:n_test])
        val_idx.extend(indices[n_test: n_test + n_val])
        train_idx.extend(indices[n_test + n_val:])

    return train_idx, val_idx, test_idx


def _split_from_source(
    source_dir: str,
    img_size: int,
    seed: int,
) -> Tuple[Dataset, Dataset, Optional[Dataset], Dict[int, str]]:
    """Load source_dir as ImageFolder and return in-memory train/val/test splits."""
    base_ds = datasets.ImageFolder(source_dir)
    if len(base_ds) == 0:
        raise ValueError(f"No valid images found in: {source_dir}")

    print(f"Auto-split: {len(base_ds)} images | {len(base_ds.classes)} classes | source='{source_dir}'")
    train_idx, val_idx, test_idx = _stratified_split(base_ds, 0.15, 0.15, seed)

    class_names = {v: k for k, v in base_ds.class_to_idx.items()}

    train_ds = SubsetWithTransform(base_ds, train_idx, get_transforms(img_size, True))
    val_ds   = SubsetWithTransform(base_ds, val_idx,   get_transforms(img_size, False))
    test_ds  = SubsetWithTransform(base_ds, test_idx,  get_transforms(img_size, False)) if test_idx else None

    print(f"  train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds) if test_ds else 0}")
    return train_ds, val_ds, test_ds, class_names


# ---------------------------------------------------------------------------
# Kaggle CSV → ImageFolder organizer
# ---------------------------------------------------------------------------

def _organize_from_csv(train_dir: str, labels_csv: str, output_dir: str) -> None:
    """
    Convert Kaggle flat-image + CSV format into an ImageFolder tree.
    Copies (not moves) images so the original dataset is preserved.
    """
    organized_train = os.path.join(output_dir, "train")
    total, skipped = 0, 0

    with open(labels_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Organizing {len(rows)} labeled images into breed subdirectories ...")
    for i, row in enumerate(rows, 1):
        breed    = row["breed"].strip()
        image_id = row["id"].strip()
        src = os.path.join(train_dir, f"{image_id}.jpg")

        if not os.path.isfile(src):
            skipped += 1
            continue

        dest_dir = os.path.join(organized_train, breed)
        os.makedirs(dest_dir, exist_ok=True)
        shutil.copy2(src, os.path.join(dest_dir, f"{image_id}.jpg"))
        total += 1

        if i % 2000 == 0:
            print(f"  {i}/{len(rows)} ...")

    if skipped:
        print(f"  Warning: {skipped} image(s) not found and skipped.")
    print(f"Organized {total} images across {len(os.listdir(organized_train))} breeds -> {output_dir}")


def detect_and_prepare_data(data_dir: str) -> str:
    """
    Detect dataset format and return the directory suitable for ImageFolder loading.

    Handled formats
    ---------------
    1. Standard ImageFolder  — data_dir/train/breed/  (used as-is)
    2. Kaggle CSV format     — data_dir/train/ (flat) + data_dir/labels.csv
       → copies files to data_dir/_organized/train/breed/
    3. Flat breed folders    — data_dir/breed_1/, data_dir/breed_2/
       → returned as-is; auto-split handles it
    """
    train_dir   = os.path.join(data_dir, "train")
    labels_csv  = os.path.join(data_dir, "labels.csv")
    organized   = os.path.join(data_dir, "_organized")
    done_marker = os.path.join(organized, ".done")

    # Case 1: train/ exists — check whether it already has breed sub-dirs
    if os.path.isdir(train_dir):
        subdirs = [
            f for f in os.listdir(train_dir)
            if os.path.isdir(os.path.join(train_dir, f))
        ]
        if subdirs:
            return data_dir   # already in ImageFolder format

        # Case 2: flat train/ + labels.csv → Kaggle format
        if os.path.isfile(labels_csv):
            if not os.path.isfile(done_marker):
                _organize_from_csv(train_dir, labels_csv, organized)
                Path(done_marker).touch()
            else:
                print(f"Using cached organized dataset at: {organized}")
            return organized

    # Case 3: flat breed folders directly inside data_dir
    return data_dir


# ---------------------------------------------------------------------------
# Public DataLoader builders
# ---------------------------------------------------------------------------

def _make_loader(dataset, batch_size, shuffle, num_workers, seed=None):
    pin = torch.cuda.is_available()
    kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=(num_workers > 0),
    )
    if shuffle and seed is not None:
        kwargs["generator"] = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, **kwargs)


def get_dataloaders(
    data_dir: str,
    batch_size: int,
    img_size: int,
    seed: int,
    num_workers: int = _NUM_WORKERS,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader], Dict[int, str]]:
    """
    Return (train_loader, val_loader, test_loader_or_None, class_names).

    - If data_dir/train/ and data_dir/val/ both exist → load pre-split directories.
    - Otherwise → stratified in-memory split (deterministic by seed).
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    train_dir = os.path.join(data_dir, "train")
    val_dir   = os.path.join(data_dir, "val")
    test_dir  = os.path.join(data_dir, "test")

    if os.path.isdir(train_dir) and os.path.isdir(val_dir):
        train_ds = datasets.ImageFolder(train_dir, transform=get_transforms(img_size, True))
        val_ds   = datasets.ImageFolder(val_dir,   transform=get_transforms(img_size, False))
        test_ds  = (
            datasets.ImageFolder(test_dir, transform=get_transforms(img_size, False))
            if os.path.isdir(test_dir) else None
        )
        class_names = {v: k for k, v in train_ds.class_to_idx.items()}
    else:
        source = train_dir if os.path.isdir(train_dir) else data_dir
        train_ds, val_ds, test_ds, class_names = _split_from_source(source, img_size, seed)

    if len(train_ds) == 0:
        raise ValueError("Training set is empty — check your dataset directory.")
    if len(val_ds) == 0:
        raise ValueError("Validation set is empty.")

    train_loader = _make_loader(train_ds, batch_size, shuffle=True,  num_workers=num_workers, seed=seed)
    val_loader   = _make_loader(val_ds,   batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = (
        _make_loader(test_ds, batch_size, shuffle=False, num_workers=num_workers)
        if test_ds and len(test_ds) > 0 else None
    )

    return train_loader, val_loader, test_loader, class_names


def get_test_loader(
    data_dir: str,
    batch_size: int,
    img_size: int,
    seed: int,
    num_workers: int = _NUM_WORKERS,
) -> Tuple[DataLoader, Dict[int, str]]:
    """
    Return (test_loader, class_names).

    Looks for data_dir/test/ first.  If absent, reproduces the in-memory
    auto-split using the same seed so evaluate.py works without extra flags.
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    test_dir = os.path.join(data_dir, "test")
    if os.path.isdir(test_dir):
        test_ds = datasets.ImageFolder(test_dir, transform=get_transforms(img_size, False))
        class_names = {v: k for k, v in test_ds.class_to_idx.items()}
    else:
        source = os.path.join(data_dir, "train") if os.path.isdir(os.path.join(data_dir, "train")) else data_dir
        _, _, test_ds, class_names = _split_from_source(source, img_size, seed)

    if test_ds is None or len(test_ds) == 0:
        raise ValueError(
            "No test data available.  Either add a 'test/' folder to your dataset "
            "or pass the same --seed used during training so the split is reproduced."
        )

    loader = _make_loader(test_ds, batch_size, shuffle=False, num_workers=num_workers)
    return loader, class_names
