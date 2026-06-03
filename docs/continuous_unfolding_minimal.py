"""
Minimal PyTorch prototype for Continuous-Time Exponential Unfolding.

This is not meant to be a full restoration model. It is a smallest useful
implementation of the two design questions:

1. How to build an implicit data-consistency field from a continuous
   degradation token without explicitly selecting a degradation type.
2. How to start with a small, optimizable loss instead of coupling too many
   regularizers at once.

Expected usage:
    python continuous_unfolding_minimal.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Protocol, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class Degradation(Protocol):
    name: str
    differentiable: bool

    def forward(self, x: Tensor, d: Tensor) -> Tensor:
        """Apply A_d(x)."""

    def data_gradient(self, x: Tensor, y: Tensor, d: Tensor) -> Tensor:
        """Compute grad_x 0.5 ||A_d(x) - y||_2^2."""


def circular_box_blur(x: Tensor, kernel_size: int = 3) -> Tensor:
    """Depthwise box blur for BCHW tensors."""
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd.")

    b, c, _, _ = x.shape
    pad = kernel_size // 2
    kernel = x.new_ones(c, 1, kernel_size, kernel_size) / float(kernel_size * kernel_size)
    x_pad = F.pad(x, (pad, pad, pad, pad), mode="circular")
    return F.conv2d(x_pad, kernel, groups=c)


@dataclass
class IdentityNoise:
    name: str = "noise"
    differentiable: bool = True

    def forward(self, x: Tensor, d: Tensor) -> Tensor:
        return x

    def data_gradient(self, x: Tensor, y: Tensor, d: Tensor) -> Tensor:
        return x - y


@dataclass
class Blur:
    name: str = "blur"
    differentiable: bool = True

    def forward(self, x: Tensor, d: Tensor) -> Tensor:
        return circular_box_blur(x)

    def data_gradient(self, x: Tensor, y: Tensor, d: Tensor) -> Tensor:
        # For symmetric box blur, A^T(Ax-y) is approximated by applying the same
        # blur to the residual.
        return circular_box_blur(self.forward(x, d) - y)


@dataclass
class UnknownArtifacts:
    name: str = "unknown"
    differentiable: bool = False

    def forward(self, x: Tensor, d: Tensor) -> Tensor:
        raise NotImplementedError("Unknown degradation has no explicit forward model.")

    def data_gradient(self, x: Tensor, y: Tensor, d: Tensor) -> Tensor:
        raise NotImplementedError("Unknown degradation has no differentiable gradient.")


class DataConsistencyField(nn.Module):
    """
    Implicit learnable data-consistency field.

    Instead of deciding "blur uses formula A, unknown uses learned F_dc", this
    module predicts a pseudo-gradient field

        g_k = G_theta(x_k, y, d_k).

    This field replaces the fixed analytic gradient of a hand-specified
    degradation operator. Optional physical residual priors can be added later as
    an ablation, but they are not part of the default model.
    """

    def __init__(self, image_channels: int, d_dim: int):
        super().__init__()
        in_channels = image_channels * 3 + d_dim

        self.field = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, image_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: Tensor, y: Tensor, d: Tensor) -> Tensor:
        b, _, h, w = x.shape
        d_map = d[:, :, None, None].expand(b, d.shape[1], h, w)
        features = torch.cat([x, y, x - y, d_map], dim=1)
        return self.field(features)


class OptionalPhysicalResidualBank(nn.Module):
    """
    Optional ablation/future-direction module.

    Keep this out of the default model if the main claim is an implicit learned
    data-consistency field. It can be used later to test whether weak physical
    priors such as identity or blur residuals help on known synthetic tasks.
    """

    def __init__(self, operators: Dict[str, Degradation]):
        super().__init__()
        self.operators = {
            name: op for name, op in operators.items() if op.differentiable
        }

    def forward(self, x: Tensor, y: Tensor, d: Tensor) -> Tensor:
        fields = [op.data_gradient(x, y, d) for op in self.operators.values()]
        if not fields:
            b, _, h, w = x.shape
            return x.new_zeros(b, 0, h, w)
        return torch.cat(fields, dim=1)


class ExponentialUnfoldingStage(nn.Module):
    """A minimal diagonal exponential SSM stage."""

    def __init__(self, image_channels: int, d_dim: int, hidden_channels: Optional[int] = None):
        super().__init__()
        hidden_channels = hidden_channels or image_channels
        u_channels = image_channels * 3 + d_dim

        self.to_v = nn.Conv2d(u_channels, hidden_channels, kernel_size=1)
        self.to_a = nn.Linear(d_dim, hidden_channels)
        self.to_delta = nn.Linear(d_dim, hidden_channels)
        self.to_x = nn.Conv2d(hidden_channels + u_channels, image_channels, kernel_size=1)
        self.to_d = nn.Linear(hidden_channels + d_dim, d_dim)
        self.d_gate = nn.Linear(hidden_channels + d_dim, d_dim)

    def forward(self, x: Tensor, y: Tensor, g: Tensor, h_state: Tensor, d: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        b, _, height, width = x.shape
        d_map = d[:, :, None, None].expand(b, d.shape[1], height, width)
        u = torch.cat([x, y, g, d_map], dim=1)

        # A has negative real values, so exp(Delta * A) is stable.
        a = -F.softplus(self.to_a(d))[:, :, None, None] - 1e-4
        delta = F.softplus(self.to_delta(d))[:, :, None, None] + 1e-4

        a_bar = torch.exp(delta * a)
        b_bar = (a_bar - 1.0) / a

        v = self.to_v(u)
        h_next = a_bar * h_state + b_bar * v

        residual = self.to_x(torch.cat([h_next, u], dim=1))
        x_next = x + residual

        pooled_h = h_next.mean(dim=(2, 3))
        d_input = torch.cat([pooled_h, d], dim=1)
        gate = torch.sigmoid(self.d_gate(d_input))
        d_next = d + 0.1 * gate * torch.tanh(self.to_d(d_input))
        return x_next, h_next, d_next


class MinimalContinuousUnfolder(nn.Module):
    def __init__(self, image_channels: int = 1, d_dim: int = 4, stages: int = 3):
        super().__init__()
        self.image_channels = image_channels
        self.d_dim = d_dim
        self.registry: Dict[str, Degradation] = {
            "noise": IdentityNoise(),
            "blur": Blur(),
            "unknown": UnknownArtifacts(),
        }
        self.dc_field = DataConsistencyField(image_channels=image_channels, d_dim=d_dim)
        self.stages = nn.ModuleList(
            [ExponentialUnfoldingStage(image_channels, d_dim) for _ in range(stages)]
        )

    def encode_degradation(self, y: Tensor) -> Tensor:
        """
        Minimal continuous degradation token.

        This deliberately does not use an explicit degradation label. Replace it
        with a CNN encoder in the full model.
        """
        b = y.shape[0]
        mean = y.mean(dim=(1, 2, 3), keepdim=False)[:, None]
        std = y.std(dim=(1, 2, 3), keepdim=False)[:, None]
        high_freq = (y - circular_box_blur(y)).abs().mean(dim=(1, 2, 3), keepdim=False)[:, None]
        low_freq = circular_box_blur(y).mean(dim=(1, 2, 3), keepdim=False)[:, None]
        return torch.cat(
            [
                mean,
                std,
                high_freq,
                low_freq,
            ],
            dim=1,
        )

    def forward(
        self,
        y: Tensor,
    ) -> tuple[Tensor, Dict[str, object]]:
        x = y
        d = self.encode_degradation(y)
        h_state = torch.zeros_like(x)
        trajectory = [x]
        dc_fields = []

        for stage in self.stages:
            g = self.dc_field(x, y, d)
            x, h_state, d = stage(x, y, g, h_state, d)
            trajectory.append(x)
            dc_fields.append(g)

        return x, {"trajectory": trajectory, "final_d": d, "dc_fields": dc_fields}


def minimal_restoration_loss(
    pred: Tensor,
    target: Tensor,
    y: Tensor,
    trajectory: list[Tensor],
    degradation: Degradation,
    d_final: Tensor,
    lambda_dc: float = 0.05,
    lambda_step: float = 0.01,
) -> tuple[Tensor, Dict[str, Tensor]]:
    """
    Recommended initial loss.

    Start with:
        L = L_rec + lambda_dc * L_dc + lambda_step * L_step

    Do not add degradation drift, time-step penalty, perceptual loss, and
    frequency loss until the base model trains stably.
    """

    rec = F.l1_loss(pred, target)

    if degradation.differentiable:
        dc = F.mse_loss(degradation.forward(pred, d_final), y)
    else:
        dc = pred.new_tensor(0.0)

    if len(trajectory) > 1:
        step_terms = [
            F.l1_loss(cur, prev.detach())
            for prev, cur in zip(trajectory[:-1], trajectory[1:])
        ]
        step = torch.stack(step_terms).mean()
    else:
        step = pred.new_tensor(0.0)

    total = rec + lambda_dc * dc + lambda_step * step
    return total, {"total": total, "rec": rec, "dc": dc, "step": step}


def make_toy_image(batch: int = 2, channels: int = 1, size: int = 16, device: str = "cpu") -> Tensor:
    grid = torch.linspace(0.0, 1.0, size, device=device)
    image = (grid[None, :] + grid[:, None]) / 2.0
    image = image[None, None, :, :]
    return image.expand(batch, channels, size, size).contiguous()


def demo_case(degradation_name: str) -> None:
    torch.manual_seed(0)
    clean = make_toy_image()
    model = MinimalContinuousUnfolder(stages=3)
    degradation = model.registry[degradation_name]

    if degradation.differentiable:
        y = degradation.forward(clean, torch.zeros(clean.shape[0], model.d_dim))
        y = (y + 0.02 * torch.randn_like(y)).clamp(0.0, 1.0)
    else:
        y = torch.round(clean * 7.0) / 7.0

    pred, info = model(y)
    total, losses = minimal_restoration_loss(
        pred=pred,
        target=clean,
        y=y,
        trajectory=info["trajectory"],
        degradation=degradation,
        d_final=info["final_d"],
    )

    printable_losses = {k: round(float(v.detach()), 6) for k, v in losses.items()}
    mean_field_norm = torch.stack([field.abs().mean() for field in info["dc_fields"]]).mean()
    print(f"\ncase={degradation_name}")
    print(f"pred_shape={tuple(pred.shape)}, total={float(total.detach()):.6f}")
    print(f"mean_implicit_dc_field_abs={float(mean_field_norm.detach()):.6f}")
    print(f"losses={printable_losses}")


if __name__ == "__main__":
    demo_case("blur")
    demo_case("unknown")
