from __future__ import annotations

from typing import Any

from torch import nn

from .dgunet import DGUNet
from .minimal_cure import MinimalCURE, MinimalCUREDUN
from .minimal_cure_shared_ssm import SharedMinimalCURE, SharedMinimalCUREFiLM, SharedMinimalCUREDUN


MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "dgunet": DGUNet,
    "minimal_cure": MinimalCURE,
    "minimal_cure_dun": MinimalCUREDUN,
    "minimal_cure_shared_ssm": SharedMinimalCURE,
    "minimal_cure_shared_film": SharedMinimalCUREFiLM,
    "minimal_cure_shared_dun": SharedMinimalCUREDUN,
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
    "DGUNet",
    "MinimalCURE",
    "MinimalCUREDUN",
    "SharedMinimalCURE",
    "SharedMinimalCUREFiLM",
    "SharedMinimalCUREDUN",
    "MODEL_REGISTRY",
    "build_model",
    "register_model",
]
