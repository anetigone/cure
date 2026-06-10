from __future__ import annotations

from typing import Any

from torch import nn

from .dgunet import DGUNet
from .cure import CURE, CUREDUN, CURESAMLite, CURESAMUNet
from .shared_ssm import SharedDUN, SharedFiLM, SharedSSM


MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "dgunet": DGUNet,
    "cure": CURE,
    "cure_dun": CUREDUN,
    "cure_sam_lite": CURESAMLite,
    "cure_sam_unet": CURESAMUNet,
    "shared_ssm": SharedSSM,
    "shared_film": SharedFiLM,
    "shared_dun": SharedDUN,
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
    "CURE",
    "CUREDUN",
    "CURESAMLite",
    "CURESAMUNet",
    "DGUNet",
    "SharedDUN",
    "SharedFiLM",
    "SharedSSM",
    "MODEL_REGISTRY",
    "build_model",
    "register_model",
]
