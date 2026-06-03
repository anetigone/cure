from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size, padding=kernel_size // 2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def physics_gradient(x: Tensor, y: Tensor) -> Tensor:
    return x - y


class DCField(nn.Module):
    """Fixed deraining data-consistency direction with a learnable scale."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x: Tensor, y: Tensor, d_map: Tensor) -> Tensor:
        return self.scale * physics_gradient(x, y)


class DegradEncoder(nn.Module):
    def __init__(self, image_channels: int = 3, d_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(image_channels, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, d_dim, 3, padding=1),
        )

    def forward(self, y: Tensor) -> Tensor:
        return self.net(y)


class DegradUpdate(nn.Module):
    def __init__(self, image_channels: int = 3, d_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(image_channels * 3 + d_dim, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, d_dim, 3, padding=1),
        )
        self.gate = nn.Parameter(torch.tensor(0.1))

    def forward(self, x_new: Tensor, x_old: Tensor, y: Tensor, d: Tensor) -> Tensor:
        inp = torch.cat([x_new, x_old, y, d], dim=1)
        return d + self.gate * torch.tanh(self.net(inp))


class ExpSSMBlock(nn.Module):
    """
    One diagonal exponential Euler SSM update.

    A is constrained negative with -softplus(a), so exp(delta * A) remains
    stable for positive delta.
    """

    def __init__(self, h_dim: int, u_dim: int, kernel_size: int = 1):
        super().__init__()
        padding = kernel_size // 2
        self.psi = nn.Sequential(
            nn.Conv2d(u_dim, h_dim * 2, kernel_size, padding=padding),
            nn.GELU(),
            nn.Conv2d(h_dim * 2, h_dim * 4, kernel_size, padding=padding),
        )
        self.delta_proj = nn.Conv2d(u_dim, h_dim, kernel_size, padding=padding)
        self.b_proj = nn.Conv2d(u_dim, h_dim, kernel_size, padding=padding)
        self.d_proj = nn.Conv2d(u_dim, h_dim, kernel_size, padding=padding)

    def forward(self, h: Tensor, u: Tensor) -> tuple[Tensor, Tensor]:
        params = self.psi(u)
        a, _, c, d = params.chunk(4, dim=1)
        delta = F.softplus(self.delta_proj(u))
        a_diag = -F.softplus(a)
        bu = self.b_proj(u)

        a_bar = torch.exp(delta * a_diag)
        b_bar = torch.where(a_diag.abs() < 1e-5, delta, (a_bar - 1.0) / a_diag)
        h_next = a_bar * h + b_bar * bu
        y_out = c * h_next + d * self.d_proj(u)
        return h_next, y_out


class DUNUpdateBlock(nn.Module):
    """
    Plain learned DUN-style update.

    This removes the exponential SSM transition and uses a residual CNN update
    on the current hidden state conditioned by the unfolding features.
    """

    def __init__(self, h_dim: int, u_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(h_dim + u_dim, h_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(h_dim, h_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(h_dim, h_dim, 3, padding=1),
        )
        self.step_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, h: Tensor, u: Tensor) -> tuple[Tensor, Tensor]:
        update = self.net(torch.cat([h, u], dim=1))
        h_next = h + self.step_scale * update
        return h_next, h_next


class UnfoldingStep(nn.Module):
    def __init__(
        self,
        image_channels: int = 3,
        d_dim: int = 16,
        feat_dim: int = 32,
        h_dim: int = 64,
        core_type: str = "dun",
    ):
        super().__init__()
        self.fx = ConvBlock(image_channels, feat_dim)
        self.fy = ConvBlock(image_channels, feat_dim)
        self.fg = ConvBlock(image_channels, feat_dim)
        u_dim = feat_dim * 3 + d_dim
        if core_type == "ssm":
            self.core = ExpSSMBlock(h_dim=h_dim, u_dim=u_dim, kernel_size=1)
        elif core_type == "ssm_conv":
            self.core = ExpSSMBlock(h_dim=h_dim, u_dim=u_dim, kernel_size=3)
        elif core_type == "dun":
            self.core = DUNUpdateBlock(h_dim=h_dim, u_dim=u_dim)
        else:
            raise ValueError(f"Unknown minimal CURE core_type: {core_type}")
        self.out_head = nn.Sequential(
            nn.Conv2d(h_dim, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, image_channels, 3, padding=1),
        )
        self.dc_field = DCField()
        self.deg_update = DegradUpdate(image_channels=image_channels, d_dim=d_dim)

    def forward(self, x: Tensor, y: Tensor, d: Tensor, h: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        g = self.dc_field(x, y, d)
        u = torch.cat([self.fx(x), self.fy(y), self.fg(g), d], dim=1)
        h_next, update_features = self.core(h, u)
        dx = self.out_head(update_features)
        x_next = x + dx
        d_next = self.deg_update(x_next, x, y, d)
        return x_next, d_next, h_next, g


class MinimalCURE(nn.Module):
    def __init__(
        self,
        stages: int = 3,
        image_channels: int = 3,
        d_dim: int = 16,
        feat_dim: int = 32,
        h_dim: int = 64,
        core_type: str = "dun",
        return_dict: bool = True,
    ):
        super().__init__()
        self.return_dict = return_dict
        self.d_enc = DegradEncoder(image_channels=image_channels, d_dim=d_dim)
        self.h_init = nn.Sequential(
            nn.Conv2d(image_channels, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, h_dim, 3, padding=1),
        )
        self.steps = nn.ModuleList(
            [
                UnfoldingStep(
                    image_channels=image_channels,
                    d_dim=d_dim,
                    feat_dim=feat_dim,
                    h_dim=h_dim,
                    core_type=core_type,
                )
                for _ in range(stages)
            ]
        )

    def forward(self, y: Tensor, return_traj: bool = False) -> Tensor | tuple[Tensor, list[Tensor]] | dict[str, Any]:
        x = y.clone()
        d = self.d_enc(y)
        h = self.h_init(y)
        trajectory = [x]
        dc_fields = []

        for step in self.steps:
            x, d, h, g = step(x, y, d, h)
            trajectory.append(x)
            dc_fields.append(g)

        if self.return_dict:
            return {"pred": x, "trajectory": trajectory, "dc_fields": dc_fields}
        if return_traj:
            return x, trajectory
        return x


def compute_loss(model: nn.Module, y: Tensor, gt: Tensor, lambda_step: float = 0.05) -> tuple[Tensor, dict[str, float]]:
    output = model(y)
    if isinstance(output, dict):
        x_hat = output["pred"]
        trajectory = output.get("trajectory", [y, x_hat])
    else:
        x_hat, trajectory = model(y, return_traj=True)

    rec = F.l1_loss(x_hat, gt)
    step = x_hat.new_tensor(0.0)
    if len(trajectory) > 1:
        step = torch.stack([F.l1_loss(cur, prev) for prev, cur in zip(trajectory[:-1], trajectory[1:])]).mean()
    loss = rec + lambda_step * step
    return loss, {"rec": float(rec.detach()), "step": float(step.detach())}
