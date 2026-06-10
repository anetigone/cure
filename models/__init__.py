from __future__ import annotations

from typing import Any

from torch import nn

from .cure import CURESAMUNet
from .dgunet import DGUNet


MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "dgunet": DGUNet,
    "cure_sam_unet": CURESAMUNet,
}


def register_model(name: str, cls: type[nn.Module]) -> None:
    if name in MODEL_REGISTRY:
        raise KeyError(f"Model already registered: {name}")
    MODEL_REGISTRY[name] = cls


def build_model(config: dict[str, Any]) -> nn.Module:
    name = config.get("name")
    if not name:
        raise ValueError("Model config must include a 'name' field.")
    if name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(f"Unknown model '{name}'. Available models: {available}")
    args = config.get("args", {})
    return MODEL_REGISTRY[name](**args)


__all__ = [
    "CURESAMUNet",
    "DGUNet",
    "MODEL_REGISTRY",
    "build_model",
    "register_model",
]
