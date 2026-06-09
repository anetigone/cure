from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class MultiScaleConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2),
        bias: bool = True,
    ):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=d, dilation=d, bias=bias)
            for d in dilations
        ])
        self.fusion = nn.Conv2d(out_channels * len(dilations), out_channels, 1, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        outs = [branch(x) for branch in self.branches]
        return self.fusion(torch.cat(outs, dim=1))


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding),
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


class ImplicitPhysicsField(nn.Module):
    """
    Lightweight implicit physics field.

    It starts from the explicit residual direction x-y, then learns a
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
        residual = physics_gradient(x, y)
        gate_logits, direction = self.net(torch.cat([x, y, residual, d_map], dim=1)).chunk(2, dim=1)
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
    ):
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(image_channels * 3 + d_dim, hidden_dim, kernel_size, padding=padding),
            nn.GELU(),
            nn.Conv2d(hidden_dim, d_dim, kernel_size, padding=padding),
        )
        self.gate = nn.Parameter(torch.tensor(float(init_gate)))

    def forward(self, x_new: Tensor, x_old: Tensor, y: Tensor, d: Tensor) -> Tensor:
        inp = torch.cat([x_new, x_old, y, d], dim=1)
        return d + self.gate * torch.tanh(self.net(inp))


class ExpSSMBlock(nn.Module):
    """
    One diagonal exponential Euler SSM update.

    A is constrained negative with -softplus(a), so exp(delta * A) remains
    stable for positive delta.

    When ``use_multiscale=True``, the input projections (psi-in, delta, B, D)
    use dilated branches so the SSM can see rain streaks of different widths.
    """

    def __init__(
        self,
        h_dim: int,
        u_dim: int,
        kernel_size: int = 3,
        param_expand: int = 2,
        near_zero_eps: float = 1e-5,
        use_multiscale: bool = True,
        ssm_dilations: tuple[int, ...] = (1, 2),
    ):
        super().__init__()
        padding = kernel_size // 2
        param_dim = h_dim * param_expand
        self.near_zero_eps = near_zero_eps
        if use_multiscale:
            self.psi_in = MultiScaleConv2d(u_dim, param_dim, kernel_size, dilations=ssm_dilations)
            self.psi = nn.Sequential(
                self.psi_in,
                nn.GELU(),
                nn.Conv2d(param_dim, h_dim * 4, kernel_size, padding=padding),
            )
            self.delta_proj = MultiScaleConv2d(u_dim, h_dim, kernel_size, dilations=ssm_dilations)
            self.b_proj = MultiScaleConv2d(u_dim, h_dim, kernel_size, dilations=ssm_dilations)
            self.d_proj = MultiScaleConv2d(u_dim, h_dim, kernel_size, dilations=ssm_dilations)
        else:
            self.psi = nn.Sequential(
                nn.Conv2d(u_dim, param_dim, kernel_size, padding=padding),
                nn.GELU(),
                nn.Conv2d(param_dim, h_dim * 4, kernel_size, padding=padding),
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
        b_bar = torch.where(a_diag.abs() < self.near_zero_eps, delta, (a_bar - 1.0) / a_diag)
        h_next = a_bar * h + b_bar * bu
        y_out = c * h_next + d * self.d_proj(u)
        return h_next, y_out


class DUNUpdateBlock(nn.Module):
    """
    Plain learned DUN-style update.

    This removes the exponential SSM transition and uses a residual CNN update
    on the current hidden state conditioned by the unfolding features.
    """

    def __init__(
        self,
        h_dim: int,
        u_dim: int,
        hidden_dim: int | None = None,
        kernel_size: int = 3,
        init_step_scale: float = 0.1,
    ):
        super().__init__()
        hidden_dim = hidden_dim or h_dim
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(h_dim + u_dim, hidden_dim, kernel_size, padding=padding),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size, padding=padding),
            nn.GELU(),
            nn.Conv2d(hidden_dim, h_dim, kernel_size, padding=padding),
        )
        self.step_scale = nn.Parameter(torch.tensor(float(init_step_scale)))

    def forward(self, h: Tensor, u: Tensor) -> tuple[Tensor, Tensor]:
        update = self.net(torch.cat([h, u], dim=1))
        h_next = h + self.step_scale * update
        return h_next, h_next


class UnfoldingStep(nn.Module):
    def __init__(
        self,
        core: nn.Module,
        image_channels: int = 3,
        d_dim: int = 16,
        feat_dim: int = 32,
        h_dim: int = 64,
        feature_kernel_size: int = 3,
        out_hidden_dim: int = 32,
        out_kernel_size: int = 3,
        degrad_update_hidden_dim: int = 32,
        degrad_update_kernel_size: int = 3,
        degrad_update_init_gate: float = 0.1,
        dc_field_type: str = "explicit",
        implicit_field_hidden_dim: int = 32,
        implicit_field_kernel_size: int = 3,
        implicit_field_init_scale: float = 0.1,
    ):
        super().__init__()
        self.core = core
        self.fx = ConvBlock(image_channels, feat_dim, kernel_size=feature_kernel_size)
        self.fy = ConvBlock(image_channels, feat_dim, kernel_size=feature_kernel_size)
        self.fg = ConvBlock(image_channels, feat_dim, kernel_size=feature_kernel_size)
        out_padding = out_kernel_size // 2
        self.out_head = nn.Sequential(
            nn.Conv2d(h_dim, out_hidden_dim, out_kernel_size, padding=out_padding),
            nn.GELU(),
            nn.Conv2d(out_hidden_dim, image_channels, out_kernel_size, padding=out_padding),
        )
        dc_field_type = dc_field_type.lower()
        if dc_field_type == "explicit":
            self.dc_field = DCField()
        elif dc_field_type in {"implicit", "implicit_physics", "implicit_field"}:
            self.dc_field = ImplicitPhysicsField(
                image_channels=image_channels,
                d_dim=d_dim,
                hidden_dim=implicit_field_hidden_dim,
                kernel_size=implicit_field_kernel_size,
                init_correction_scale=implicit_field_init_scale,
            )
        else:
            raise ValueError(f"Unknown dc_field_type: {dc_field_type}")
        self.deg_update = DegradUpdate(
            image_channels=image_channels,
            d_dim=d_dim,
            hidden_dim=degrad_update_hidden_dim,
            kernel_size=degrad_update_kernel_size,
            init_gate=degrad_update_init_gate,
        )
        gate_padding = out_kernel_size // 2
        self.d_to_gate = nn.Conv2d(d_dim, image_channels, out_kernel_size, padding=gate_padding)
        nn.init.constant_(self.d_to_gate.bias, 2.0)

    def forward(self, x: Tensor, y: Tensor, d: Tensor, h: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        g = self.dc_field(x, y, d)
        u = torch.cat([self.fx(x), self.fy(y), self.fg(g), d], dim=1)
        h_next, update_features = self.core(h, u)
        dx = self.out_head(update_features)
        rain_gate = torch.sigmoid(self.d_to_gate(d))
        dx = dx * rain_gate
        x_next = x + dx
        d_next = self.deg_update(x_next, x, y, d)
        return x_next, d_next, h_next, g


class _RestorationBase(nn.Module):
    def __init__(
        self,
        steps: nn.ModuleList,
        stages: int = 3,
        image_channels: int = 3,
        d_dim: int = 16,
        h_dim: int = 64,
        encoder_hidden_dim: int = 32,
        encoder_kernel_size: int = 3,
        init_hidden_dim: int = 32,
        init_kernel_size: int = 3,
        return_dict: bool = True,
    ):
        super().__init__()
        self.return_dict = return_dict
        self.d_enc = DegradEncoder(
            image_channels=image_channels,
            d_dim=d_dim,
            hidden_dim=encoder_hidden_dim,
            kernel_size=encoder_kernel_size,
        )
        init_padding = init_kernel_size // 2
        self.h_init = nn.Sequential(
            nn.Conv2d(image_channels, init_hidden_dim, init_kernel_size, padding=init_padding),
            nn.GELU(),
            nn.Conv2d(init_hidden_dim, h_dim, init_kernel_size, padding=init_padding),
        )
        if len(steps) != stages:
            raise ValueError(f"Expected {stages} steps, got {len(steps)}.")
        self.steps = steps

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


class CURE(_RestorationBase):
    """CURE using the exponential SSM update core."""

    def __init__(
        self,
        stages: int = 3,
        image_channels: int = 3,
        d_dim: int = 16,
        feat_dim: int = 32,
        h_dim: int = 64,
        ssm_kernel_size: int = 3,
        dc_field_type: str = "explicit",
        implicit_field_hidden_dim: int = 32,
        implicit_field_kernel_size: int = 3,
        implicit_field_init_scale: float = 0.1,
        return_dict: bool = True,
        use_multiscale: bool = True,
        ssm_dilations: tuple[int, ...] = (1, 2),
    ):
        u_dim = feat_dim * 3 + d_dim
        steps = nn.ModuleList(
            [
                UnfoldingStep(
                    core=ExpSSMBlock(
                        h_dim=h_dim, u_dim=u_dim, kernel_size=ssm_kernel_size,
                        use_multiscale=use_multiscale, ssm_dilations=ssm_dilations,
                    ),
                    image_channels=image_channels,
                    d_dim=d_dim,
                    feat_dim=feat_dim,
                    h_dim=h_dim,
                    dc_field_type=dc_field_type,
                    implicit_field_hidden_dim=implicit_field_hidden_dim,
                    implicit_field_kernel_size=implicit_field_kernel_size,
                    implicit_field_init_scale=implicit_field_init_scale,
                )
                for _ in range(stages)
            ]
        )
        super().__init__(
            steps=steps,
            stages=stages,
            image_channels=image_channels,
            d_dim=d_dim,
            h_dim=h_dim,
            return_dict=return_dict,
        )


class CUREDUN(_RestorationBase):
    """CURE ablation using a plain residual DUN update core."""

    def __init__(
        self,
        stages: int = 3,
        image_channels: int = 3,
        d_dim: int = 16,
        feat_dim: int = 32,
        h_dim: int = 64,
        dun_kernel_size: int = 3,
        dc_field_type: str = "explicit",
        implicit_field_hidden_dim: int = 32,
        implicit_field_kernel_size: int = 3,
        implicit_field_init_scale: float = 0.1,
        return_dict: bool = True,
    ):
        u_dim = feat_dim * 3 + d_dim
        steps = nn.ModuleList(
            [
                UnfoldingStep(
                    core=DUNUpdateBlock(h_dim=h_dim, u_dim=u_dim, kernel_size=dun_kernel_size),
                    image_channels=image_channels,
                    d_dim=d_dim,
                    feat_dim=feat_dim,
                    h_dim=h_dim,
                    dc_field_type=dc_field_type,
                    implicit_field_hidden_dim=implicit_field_hidden_dim,
                    implicit_field_kernel_size=implicit_field_kernel_size,
                    implicit_field_init_scale=implicit_field_init_scale,
                )
                for _ in range(stages)
            ]
        )
        super().__init__(
            steps=steps,
            stages=stages,
            image_channels=image_channels,
            d_dim=d_dim,
            h_dim=h_dim,
            return_dict=return_dict,
        )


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
