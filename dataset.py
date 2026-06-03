from __future__ import annotations

import random
from math import ceil, floor
from pathlib import Path
from typing import Callable, Optional

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset


ImageTransform = Callable[[Image.Image, Image.Image], tuple[Tensor, Tensor]]


def make_paired_random_crop(crop_size: int) -> ImageTransform:
    def transform(lq: Image.Image, hq: Image.Image) -> tuple[Tensor, Tensor]:
        return paired_random_crop(lq, hq, crop_size=crop_size)

    return transform


def paired_random_crop(
    lq: Image.Image,
    hq: Image.Image,
    crop_size: int = 256,
) -> tuple[Tensor, Tensor]:
    """Random crop lq/hq to the same patch, convert to tensors."""
    w, h = lq.size  # PIL: (width, height)
    if w < crop_size or h < crop_size:
        lq = lq.resize((max(w, crop_size), max(h, crop_size)), Image.BICUBIC)
        hq = hq.resize((max(w, crop_size), max(h, crop_size)), Image.BICUBIC)
        w, h = lq.size

    top = random.randint(0, h - crop_size)
    left = random.randint(0, w - crop_size)
    lq = lq.crop((left, top, left + crop_size, top + crop_size))
    hq = hq.crop((left, top, left + crop_size, top + crop_size))

    return _pil_pair_to_tensor(lq, hq)


def paired_no_augment(
    lq: Image.Image,
    hq: Image.Image,
) -> tuple[Tensor, Tensor]:
    """No augmentation, just convert to tensors (for validation)."""
    return _pil_pair_to_tensor(lq, hq)


def split_dataset(
    root: str | Path,
    ratios: tuple[float, float, float] = (0.75, 0.15, 0.10),
    seed: int = 42,
    lq_dir: str = "lq",
    hq_dir: str = "hq",
    crop_size: int = 256,
) -> tuple[PairedDataset, PairedDataset, PairedDataset]:
    """Split a PairedDataset into train/val/test by ratios."""
    train_transform = make_paired_random_crop(crop_size)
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


class SubsetDataset(Dataset):
    """Wraps a PairedDataset with a subset of indices and its own transform."""

    def __init__(
        self,
        source: PairedDataset,
        indices: list[int],
        transform: Optional[ImageTransform] = None,
    ):
        self.source = source
        self.indices = indices
        self.transform = transform or paired_random_crop

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Tensor | str]:
        real_idx = self.indices[idx]
        lq_path, hq_path = self.source.pairs[real_idx]
        with Image.open(lq_path) as lq_img, Image.open(hq_path) as hq_img:
            lq, hq = self.transform(lq_img, hq_img)
        return {"lq": lq, "hq": hq, "name": lq_path.stem}


def _pil_pair_to_tensor(lq: Image.Image, hq: Image.Image) -> tuple[Tensor, Tensor]:
    if lq.mode != "RGB":
        lq = lq.convert("RGB")
    if hq.mode != "RGB":
        hq = hq.convert("RGB")
    lq_t = torch.frombuffer(bytearray(lq.tobytes()), dtype=torch.uint8)
    lq_t = lq_t.view(lq.height, lq.width, 3).permute(2, 0, 1).float().div(255.0)
    hq_t = torch.frombuffer(bytearray(hq.tobytes()), dtype=torch.uint8)
    hq_t = hq_t.view(hq.height, hq.width, 3).permute(2, 0, 1).float().div(255.0)
    return lq_t, hq_t


class PairedDataset(Dataset):
    """
    Generic paired image dataset.

    Expected layout:
        root/
          lq/          (low-quality / degraded images)
            xxx.png
          hq/          (high-quality / clean images)
            xxx.png

    Adjust lq_dir, hq_dir, or _make_pairs() for your dataset structure.
    """

    def __init__(
        self,
        root: str | Path,
        lq_dir: str = "lq",
        hq_dir: str = "hq",
        transform: Optional[ImageTransform] = None,
    ):
        self.root = Path(root)
        self.lq_root = self.root / lq_dir
        self.hq_root = self.root / hq_dir
        self.transform = transform or paired_random_crop
        self.pairs = self._make_pairs()

        if not self.pairs:
            raise RuntimeError(
                f"No pairs found under {self.root}. "
                "Adjust lq_dir, hq_dir, or _make_pairs() for your dataset."
            )

    def _make_pairs(self) -> list[tuple[Path, Path]]:
        suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        lq_paths = sorted(p for p in self.lq_root.iterdir() if p.suffix.lower() in suffixes)
        pairs = []
        for lq_path in lq_paths:
            # rain-XXX.png -> norain-XXX.png
            hq_name = lq_path.name.replace("rain-", "norain-")
            hq_path = self.hq_root / hq_name
            if hq_path.exists():
                pairs.append((lq_path, hq_path))
        return pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index) -> dict[str, Tensor | str]:
        lq_path, hq_path = self.pairs[index]
        with Image.open(lq_path) as lq_img, Image.open(hq_path) as hq_img:
            lq, hq = self.transform(lq_img, hq_img)
        return {
            "lq": lq,
            "hq": hq,
            "name": lq_path.stem,
        }
