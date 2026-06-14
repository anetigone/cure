from __future__ import annotations

import random
from typing import Callable

import torch
from PIL import Image
from torch import Tensor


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
