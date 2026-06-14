from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


LOSS_REGISTRY: dict[str, type[nn.Module]] = {}


def register_loss(name: str):
    def decorator(cls: type[nn.Module]) -> type[nn.Module]:
        if name in LOSS_REGISTRY:
            raise KeyError(f"Loss already registered: {name}")
        LOSS_REGISTRY[name] = cls
        return cls

    return decorator


def final_prediction(output: Tensor | list[Tensor] | tuple[Tensor, ...]) -> Tensor:
    if isinstance(output, dict):
        if "pred" not in output:
            raise ValueError("Model output dict must include a 'pred' tensor.")
        return output["pred"]
    if isinstance(output, (list, tuple)):
        if not output:
            raise ValueError("Model returned an empty output sequence.")
        return output[0]
    return output


@register_loss("l1")
class L1Loss(nn.Module):
    def forward(self, output: Tensor | list[Tensor], target: Tensor, batch: dict[str, Any] | None = None) -> Tensor:
        return F.l1_loss(final_prediction(output), target)


@register_loss("mse")
class MSELoss(nn.Module):
    def forward(self, output: Tensor | list[Tensor], target: Tensor, batch: dict[str, Any] | None = None) -> Tensor:
        return F.mse_loss(final_prediction(output), target)


@register_loss("charbonnier")
class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, output: Tensor | list[Tensor], target: Tensor, batch: dict[str, Any] | None = None) -> Tensor:
        diff = final_prediction(output) - target
        return torch.mean(torch.sqrt(diff * diff + self.eps * self.eps))


@register_loss("edge")
class EdgeLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        kernel_1d = torch.tensor([[0.05, 0.25, 0.4, 0.25, 0.05]], dtype=torch.float32)
        kernel_2d = torch.matmul(kernel_1d.t(), kernel_1d)
        self.register_buffer("kernel", kernel_2d.view(1, 1, 5, 5).repeat(3, 1, 1, 1))
        self.loss = CharbonnierLoss(eps=eps)

    def conv_gauss(self, img: Tensor) -> Tensor:
        kernel = self.kernel.to(dtype=img.dtype, device=img.device)
        img = F.pad(img, (2, 2, 2, 2), mode="replicate")
        return F.conv2d(img, kernel, groups=img.shape[1])

    def laplacian_kernel(self, img: Tensor) -> Tensor:
        filtered = self.conv_gauss(img)
        down = filtered[:, :, ::2, ::2]
        up = torch.zeros_like(filtered)
        up[:, :, ::2, ::2] = down * 4.0
        return img - self.conv_gauss(up)

    def forward(self, output: Tensor | list[Tensor], target: Tensor, batch: dict[str, Any] | None = None) -> Tensor:
        pred = final_prediction(output)
        return self.loss(self.laplacian_kernel(pred), self.laplacian_kernel(target), batch)


@register_loss("multi_stage")
class MultiStageLoss(nn.Module):
    """Apply a base loss to every model output, with optional stage weights."""

    def __init__(
        self,
        base: dict[str, Any] | None = None,
        stage_weights: list[float] | None = None,
    ):
        super().__init__()
        base = base or {"name": "charbonnier"}
        self.base = build_loss(base)
        self.stage_weights = stage_weights

    def forward(self, output: Tensor | list[Tensor], target: Tensor, batch: dict[str, Any] | None = None) -> Tensor:
        if not isinstance(output, (list, tuple)):
            return self.base(output, target, batch)

        weights = self.stage_weights or [1.0] * len(output)
        if len(weights) != len(output):
            raise ValueError(f"Expected {len(output)} stage weights, got {len(weights)}.")

        total = target.new_tensor(0.0)
        normalizer = float(sum(weights))
        for weight, pred in zip(weights, output):
            total = total + float(weight) * self.base(pred, target, batch)
        return total / max(normalizer, 1e-12)


@register_loss("airnet")
class AirNetLoss(nn.Module):
    def __init__(
        self,
        rec: dict[str, Any] | None = None,
        lambda_contrast: float = 0.1,
        encoder_warmup_epochs: int = 0,
    ):
        super().__init__()
        self.rec = build_loss(rec or {"name": "l1"})
        self.lambda_contrast = lambda_contrast
        self.encoder_warmup_epochs = encoder_warmup_epochs
        self.ce = nn.CrossEntropyLoss()

    def forward(self, output: Tensor | dict[str, Any], target: Tensor, batch: dict[str, Any] | None = None) -> Tensor:
        if not isinstance(output, dict) or "logits" not in output or "labels" not in output:
            return self.rec(output, target, batch)

        contrast = self.ce(output["logits"], output["labels"])
        epoch = int((batch or {}).get("epoch", 0))
        if self.encoder_warmup_epochs > 0 and epoch <= self.encoder_warmup_epochs:
            return contrast
        return self.rec(output, target, batch) + self.lambda_contrast * contrast


@register_loss("continuous_unfolding")
class ContinuousUnfoldingLoss(nn.Module):
    """
    Compact objective from docs/method.md:
    L_rec + lambda_step * L_step + lambda_dc_field * ||g||_1.

    The implicit field term is intentionally weak; it keeps the smallest
    prototype numerically tame without requiring an explicit A_d.
    """

    def __init__(
        self,
        lambda_step: float = 0.01,
        lambda_dc_field: float = 0.0,
        lambda_stage_rec: float = 0.0,
        lambda_edge_rec: float = 0.0,
        stage_decay: float = 0.8,
        rec: dict[str, Any] | None = None,
        edge: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.lambda_step = lambda_step
        self.lambda_dc_field = lambda_dc_field
        self.lambda_stage_rec = lambda_stage_rec
        self.lambda_edge_rec = lambda_edge_rec
        self.stage_decay = stage_decay
        self.rec = build_loss(rec or {"name": "charbonnier", "args": {"eps": 1e-3}})
        self.edge = build_loss(edge or {"name": "edge", "args": {"eps": 1e-3}})

    def forward(self, output: Tensor | dict[str, Any], target: Tensor, batch: dict[str, Any] | None = None) -> Tensor:
        pred = final_prediction(output)
        total = self.rec(pred, target, batch)
        if self.lambda_edge_rec > 0.0:
            total = total + self.lambda_edge_rec * self.edge(pred, target, batch)

        if isinstance(output, dict):
            trajectory = output.get("trajectory", [])
            if self.lambda_stage_rec > 0.0 and len(trajectory) > 2:
                stage_preds = trajectory[1:-1]
                weights = [
                    self.stage_decay ** (len(stage_preds) - idx - 1)
                    for idx in range(len(stage_preds))
                ]
                normalizer = max(sum(weights), 1e-12)
                stage_rec = pred.new_tensor(0.0)
                for weight, stage_pred in zip(weights, stage_preds):
                    stage_rec = stage_rec + float(weight) * self.rec(stage_pred, target, batch)
                total = total + self.lambda_stage_rec * stage_rec / normalizer

            if self.lambda_step > 0.0 and len(trajectory) > 1:
                step_terms = [
                    F.l1_loss(cur, prev.detach())
                    for prev, cur in zip(trajectory[:-1], trajectory[1:])
                ]
                total = total + self.lambda_step * torch.stack(step_terms).mean()

            dc_fields = output.get("dc_fields", [])
            if self.lambda_dc_field > 0.0 and dc_fields:
                field_mag = torch.stack([field.abs().mean() for field in dc_fields]).mean()
                total = total + self.lambda_dc_field * field_mag

        return total


def build_loss(config: dict[str, Any]) -> nn.Module:
    name = config.get("name")
    if not name:
        raise ValueError("Loss config must include a 'name' field.")
    if name not in LOSS_REGISTRY:
        available = ", ".join(sorted(LOSS_REGISTRY))
        raise KeyError(f"Unknown loss '{name}'. Available losses: {available}")
    args = config.get("args", {})
    return LOSS_REGISTRY[name](**args)


__all__ = ["LOSS_REGISTRY", "build_loss", "final_prediction", "register_loss"]
