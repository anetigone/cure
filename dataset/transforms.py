from __future__ import annotations

import random
from typing import Callable

import torch
from PIL import Image
from torch import Tensor


ImageTransform = Callable[[Image.Image, Image.Image], tuple[Tensor, Tensor]]


def make_paired_random_crop(crop_size: int, augment: bool = False) -> ImageTransform:
    def transform(lq: Image.Image, hq: Image.Image) -> tuple[Tensor, Tensor]:
        return paired_random_crop(lq, hq, crop_size=crop_size, augment=augment)

    return transform


def paired_random_crop(
    lq: Image.Image,
    hq: Image.Image,
    crop_size: int = 256,
    augment: bool = False,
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

    lq_t, hq_t = _pil_pair_to_tensor(lq, hq)
    if augment:
        lq_t, hq_t = _paired_random_flip_rotate(lq_t, hq_t)
    return lq_t, hq_t


def paired_no_augment(
    lq: Image.Image,
    hq: Image.Image,
) -> tuple[Tensor, Tensor]:
    """No augmentation, just convert to tensors (for validation)."""
    return _pil_pair_to_tensor(lq, hq)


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


def _paired_random_flip_rotate(lq: Tensor, hq: Tensor) -> tuple[Tensor, Tensor]:
    mode = random.randint(0, 7)
    if mode == 0:
        return lq, hq
    if mode == 1:
        return lq.flip(1), hq.flip(1)
    if mode == 2:
        return lq.flip(2), hq.flip(2)
    if mode == 3:
        return torch.rot90(lq, dims=(1, 2)), torch.rot90(hq, dims=(1, 2))
    if mode == 4:
        return torch.rot90(lq, k=2, dims=(1, 2)), torch.rot90(hq, k=2, dims=(1, 2))
    if mode == 5:
        return torch.rot90(lq, k=3, dims=(1, 2)), torch.rot90(hq, k=3, dims=(1, 2))
    if mode == 6:
        return torch.rot90(lq.flip(1), dims=(1, 2)), torch.rot90(hq.flip(1), dims=(1, 2))
    return torch.rot90(lq.flip(2), dims=(1, 2)), torch.rot90(hq.flip(2), dims=(1, 2))
