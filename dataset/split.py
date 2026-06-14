from __future__ import annotations

import random
from pathlib import Path

from .base import PairedDataset, SubsetDataset
from .transforms import (
    make_paired_random_crop,
    paired_no_augment,
)


def split_dataset(
    root: str | Path,
    ratios: tuple[float, float, float] = (0.75, 0.15, 0.10),
    seed: int = 42,
    lq_dir: str = "lq",
    hq_dir: str = "hq",
    crop_size: int = 256,
    augment: bool = False,
) -> tuple[SubsetDataset, SubsetDataset, SubsetDataset]:
    """Split a PairedDataset into train/val/test by ratios."""
    train_transform = make_paired_random_crop(crop_size, augment=augment)
    full = PairedDataset(root, lq_dir=lq_dir, hq_dir=hq_dir, transform=train_transform)
    n = len(full)
    n_train = round(n * ratios[0])
    n_val = round(n * ratios[1])
    n_test = n - n_train - n_val

    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)

    train_ds = SubsetDataset(full, indices[:n_train], transform=train_transform)
    val_ds = SubsetDataset(full, indices[n_train:n_train + n_val], transform=paired_no_augment)
    test_ds = SubsetDataset(full, indices[n_train + n_val:], transform=paired_no_augment)
    return train_ds, val_ds, test_ds
