"""
dataset.py
----------
GTSRB (German Traffic Sign Recognition Benchmark) dataset loading and splitting.

Real-world question this project answers:
  "Can a lightweight CNN recognise German traffic signs accurately enough
   for real-time deployment on a mobile robot navigating urban environments?"

The GTSRB dataset contains 43 classes, ~51 839 images (training) and
~12 630 images (test), collected under varying lighting and weather conditions –
realistic constraints for a robotic perception module.
"""

from __future__ import annotations

import os
import csv
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets, transforms


# ─────────────────────────────────────────────────────────────────────────────
# Class map – 43 GTSRB categories (index → human-readable name)
# ─────────────────────────────────────────────────────────────────────────────
CLASS_NAMES = [
    "Speed limit 20",    "Speed limit 30",    "Speed limit 50",
    "Speed limit 60",    "Speed limit 70",    "Speed limit 80",
    "End speed limit 80","Speed limit 100",   "Speed limit 120",
    "No passing",        "No passing >3.5t",  "Right-of-way next intersection",
    "Priority road",     "Yield",             "Stop",
    "No vehicles",       "Vehicles >3.5t prohibited","No entry",
    "General caution",   "Dangerous curve left","Dangerous curve right",
    "Double curve",      "Bumpy road",        "Slippery road",
    "Road narrows right","Road work",         "Traffic signals",
    "Pedestrians",       "Children crossing", "Bicycles crossing",
    "Beware ice/snow",   "Wild animals crossing","End restrictions",
    "Turn right ahead",  "Turn left ahead",   "Ahead only",
    "Go straight or right","Go straight or left","Keep right",
    "Keep left",         "Roundabout mandatory","End no passing",
    "End no passing >3.5t",
]

NUM_CLASSES = len(CLASS_NAMES)  # 43


# ─────────────────────────────────────────────────────────────────────────────
# Dataset wrapper
# ─────────────────────────────────────────────────────────────────────────────
class GTSRBDataset(Dataset):
    """
    Thin wrapper around torchvision's GTSRB that exposes class_names and
    supports optional transforms injection for easy augmentation experiments.

    Usage
    -----
    >>> ds = GTSRBDataset(root="data/raw", split="train", transform=my_transform)
    >>> img, label = ds[0]
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        transform: Optional[Callable] = None,
        download: bool = True,
    ) -> None:
        assert split in {"train", "test"}, "split must be 'train' or 'test'"
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.class_names = CLASS_NAMES

        # torchvision handles downloading (~230 MB)
        self._inner = datasets.GTSRB(
            root=str(self.root),
            split=split,
            transform=transform,
            download=download,
        )

    def __len__(self) -> int:
        return len(self._inner)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self._inner[idx]

    @property
    def targets(self) -> list[int]:
        """Return list of integer labels (needed for stratified splits)."""
        return [sample[1] for sample in self._inner._samples]


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────
def get_dataloaders(
    data_root: str | Path = "data/raw",
    img_size: int = 32,
    batch_size: int = 64,
    val_fraction: float = 0.15,
    num_workers: int = 4,
    augment: bool = True,
    seed: int = 42,
) -> dict[str, DataLoader]:
    """
    Return train / val / test DataLoaders.

    Design decisions (interview-ready)
    -----------------------------------
    - Resize to 32×32: keeps computation mobile-robot-friendly (similar to
      CIFAR), while preserving enough detail for sign shapes.
    - Normalisation uses ImageNet statistics because MobileNetV2 was pretrained
      on ImageNet; we reuse them for both models for a fair comparison.
    - Augmentation is applied only to the training set to prevent data leakage.
    - val_fraction=0.15 gives ~7 700 validation samples from 51 839 training
      images – large enough for stable metric estimates.

    Parameters
    ----------
    augment : bool
        If True, applies random horizontal flip and colour jitter to training
        images to improve generalisation and model robustness.
    """
    mean = [0.3337, 0.3064, 0.3171]  # GTSRB-specific channel means
    std  = [0.2672, 0.2564, 0.2629]  # GTSRB-specific channel stds

    base_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    aug_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]) if augment else base_tf

    # Full training set (will be split into train + val)
    full_train = GTSRBDataset(root=data_root, split="train", transform=aug_tf)
    test_ds    = GTSRBDataset(root=data_root, split="test",  transform=base_tf)

    n_val   = int(len(full_train) * val_fraction)
    n_train = len(full_train) - n_val
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full_train, [n_train, n_val], generator=generator)

    # Val should use base (non-augmented) transforms – patch after splitting
    val_ds.dataset = GTSRBDataset(root=data_root, split="train", transform=base_tf)

    return {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, pin_memory=True),
        "val":   DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True),
        "test":  DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True),
    }
