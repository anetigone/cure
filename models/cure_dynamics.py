from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class DCField(nn.Module):
    """Fixed deraining data-consistency direction with a learnable scale."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x: Tensor, y: Tensor, d_map: Tensor) -> Tensor:
        return self.scale * (x - y)


class ImplicitPhysicsField(nn.Module):
    """
    Lightweight implicit physics field.

    Starts from the explicit residual direction x-y, then learns a
    degradation-conditioned gated correction from (x, y, x-y, d).
    """

    def __init__(
        self,
        image_channels: int = 3,
        d_dim: int = 16,
        hidden_dim: int = 32,
        kernel_size: int = 3,
        init_correction_scale: float = 0.1,
    ):
        super().__init__()
        padding = kernel_size // 2
        in_channels = image_channels * 3 + d_dim
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size, padding=padding),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size, padding=padding),
            nn.GELU(),
            nn.Conv2d(hidden_dim, image_channels * 2, kernel_size, padding=padding),
        )
        self.base_scale = nn.Parameter(torch.ones(1))
        self.correction_scale = nn.Parameter(torch.tensor(float(init_correction_scale)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor, y: Tensor, d_map: Tensor) -> Tensor:
        residual = x - y
        gate_logits, direction = self.net(
            torch.cat([x, y, residual, d_map], dim=1)
        ).chunk(2, dim=1)
        correction = torch.sigmoid(gate_logits) * torch.tanh(direction)
        return self.base_scale * residual + self.correction_scale * correction


class DegradEncoder(nn.Module):
    def __init__(
        self,
        image_channels: int = 3,
        d_dim: int = 16,
        hidden_dim: int = 32,
        kernel_size: int = 3,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(image_channels, hidden_dim, kernel_size, padding=padding),
            nn.GELU(),
            nn.Conv2d(hidden_dim, d_dim, kernel_size, padding=padding),
        )

    def forward(self, y: Tensor) -> Tensor:
        return self.net(y)


class DegradUpdate(nn.Module):
    def __init__(
        self,
        image_channels: int = 3,
        d_dim: int = 16,
        hidden_dim: int = 32,
        kernel_size: int = 3,
        init_gate: float = 0.1,
        max_step: float | None = None,
    ):
        super().__init__()
        if max_step is not None and max_step <= 0.0:
            raise ValueError(f"max_step must be positive when provided, got {max_step}.")
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(image_channels * 3 + d_dim, hidden_dim, kernel_size, padding=padding),
            nn.GELU(),
            nn.Conv2d(hidden_dim, d_dim, kernel_size, padding=padding),
        )
        self.max_step = max_step
        if max_step is None:
            gate_init = float(init_gate)
        else:
            bounded_init = max(min(float(init_gate) / max_step, 0.99), -0.99)
            gate_init = math.atanh(bounded_init)
        self.gate = nn.Parameter(torch.tensor(gate_init))

    def forward(self, x_new: Tensor, x_old: Tensor, y: Tensor, d: Tensor) -> Tensor:
        inp = torch.cat([x_new, x_old, y, d], dim=1)
        gate = self.gate if self.max_step is None else torch.tanh(self.gate) * self.max_step
        return d + gate * torch.tanh(self.net(inp))


class ExpSSMBlock(nn.Module):
    """One diagonal exact zero-order-hold SSM update."""

    def __init__(
        self,
        h_dim: int,
        u_dim: int,
        kernel_size: int = 3,
        param_expand: int = 2,
        near_zero_eps: float = 1e-5,
        min_decay_rate: float = 0.0,
        delta_min: float = 0.0,
        delta_max: float | None = None,
        readout_bound: float | None = None,
    ):
        super().__init__()
        if min_decay_rate < 0.0:
            raise ValueError(f"min_decay_rate must be non-negative, got {min_decay_rate}.")
        if delta_min < 0.0:
            raise ValueError(f"delta_min must be non-negative, got {delta_min}.")
        if delta_max is not None and delta_max <= delta_min:
            raise ValueError(f"delta_max must exceed delta_min, got {delta_max} <= {delta_min}.")
        if readout_bound is not None and readout_bound <= 0.0:
            raise ValueError(
                f"readout_bound must be positive when provided, got {readout_bound}."
            )

        padding = kernel_size // 2
        param_dim = h_dim * param_expand
        self.near_zero_eps = near_zero_eps
        self.min_decay_rate = float(min_decay_rate)
        self.delta_min = float(delta_min)
        self.delta_max = None if delta_max is None else float(delta_max)
        self.readout_bound = readout_bound
        self.psi = nn.Sequential(
            nn.Conv2d(u_dim, param_dim, kernel_size, padding=padding),
            nn.GELU(),
            nn.Conv2d(param_dim, h_dim * 4, kernel_size, padding=padding),
        )
        self.delta_proj = nn.Conv2d(u_dim, h_dim, kernel_size, padding=padding)
        self.b_proj = nn.Conv2d(u_dim, h_dim, kernel_size, padding=padding)
        self.d_proj = nn.Conv2d(u_dim, h_dim, kernel_size, padding=padding)

    @property
    def hidden_contraction_bound(self) -> float:
        """Uniform frozen-input hidden-state bound; strict only with positive floors."""
        if self.min_decay_rate <= 0.0 or self.delta_min <= 0.0:
            return 1.0
        return math.exp(-self.min_decay_rate * self.delta_min)

    @property
    def hidden_input_gain_bound(self) -> float:
        """Uniform bound on the zero-order-hold input coefficient."""
        candidates = []
        if self.delta_max is not None:
            candidates.append(self.delta_max)
        if self.min_decay_rate > 0.0:
            candidates.append(1.0 / self.min_decay_rate)
        return min(candidates, default=float("inf"))

    def forward(
        self,
        h: Tensor,
        u: Tensor,
        return_diagnostics: bool = False,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, dict[str, Tensor]]:
        params = self.psi(u)
        a, _, c, d = params.chunk(4, dim=1)
        delta_logits = self.delta_proj(u)
        if self.delta_max is None:
            delta = self.delta_min + F.softplus(delta_logits)
        else:
            delta = self.delta_min + (self.delta_max - self.delta_min) * torch.sigmoid(
                delta_logits
            )
        a_diag = -(self.min_decay_rate + F.softplus(a))
        bu = self.b_proj(u)
        if self.readout_bound is not None:
            c = self.readout_bound * torch.tanh(c)
            d = self.readout_bound * torch.tanh(d)

        a_bar = torch.exp(delta * a_diag)
        b_bar = torch.where(
            a_diag.abs() < self.near_zero_eps,
            delta,
            (a_bar - 1.0) / a_diag,
        )
        h_next = a_bar * h + b_bar * bu
        y_out = c * h_next + d * self.d_proj(u)
        if return_diagnostics:
            diagnostics = {
                "a_bar_min": a_bar.detach().amin(),
                "a_bar_max": a_bar.detach().amax(),
                "a_bar_mean": a_bar.detach().mean(),
                "b_bar_max": b_bar.detach().amax(),
                "b_bar_mean": b_bar.detach().mean(),
                "delta_min": delta.detach().amin(),
                "delta_max": delta.detach().amax(),
                "delta_mean": delta.detach().mean(),
            }
            return h_next, y_out, diagnostics
        return h_next, y_out


class SAMLite(nn.Module):
    """Lightweight stage attention module for image-feedback unfolding."""

    def __init__(
        self,
        h_dim: int,
        image_channels: int = 3,
        kernel_size: int = 3,
        image_step_size: float = 1.0,
        image_delta_bound: float | None = None,
    ):
        super().__init__()
        if image_step_size <= 0.0:
            raise ValueError(f"image_step_size must be positive, got {image_step_size}.")
        if image_delta_bound is not None and image_delta_bound <= 0.0:
            raise ValueError(
                f"image_delta_bound must be positive when provided, got {image_delta_bound}."
            )

        padding = kernel_size // 2
        self.image_step_size = float(image_step_size)
        self.image_delta_bound = image_delta_bound
        self.feature_head = nn.Conv2d(h_dim, h_dim, kernel_size, padding=padding)
        self.image_head = nn.Conv2d(h_dim, image_channels, kernel_size, padding=padding)
        nn.init.zeros_(self.image_head.weight)
        nn.init.zeros_(self.image_head.bias)

    def forward(self, features: Tensor, x: Tensor) -> tuple[Tensor, Tensor]:
        feedback = self.feature_head(features) + features
        delta = self.image_head(features)
        if self.image_delta_bound is not None:
            delta = self.image_delta_bound * torch.tanh(delta)
        image = x + self.image_step_size * delta
        return feedback, image


__all__ = [
    "DCField",
    "DegradEncoder",
    "DegradUpdate",
    "ExpSSMBlock",
    "ImplicitPhysicsField",
    "SAMLite",
]
