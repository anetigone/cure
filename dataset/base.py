from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .transforms import (
    ImageTransform,
    paired_no_augment,
    paired_random_crop,
)


class SubsetDataset(Dataset):
    """Wraps a PairedDataset with a subset of indices and its own transform."""

    def __init__(
        self,
        source: "PairedDataset",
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
