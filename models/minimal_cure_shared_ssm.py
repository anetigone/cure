from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .minimal_cure import (
    ConvBlock,
    DCField,
    DegradEncoder,
    DegradUpdate,
    DUNUpdateBlock,
    ImplicitPhysicsField,
    _MinimalRestorationBase,
    physics_gradient,
)


class SharedExpSSMBlock(nn.Module):
    """
    Diagonal exponential Euler SSM shared across all unfolding stages.

    The core SSM transition (A, B, C, D) is identical for every stage.
    Stage-specific behaviour comes from a learnable per-stage delta bias,
    giving each stage a different effective discretization step size
    while keeping the underlying continuous-time dynamics operator fixed.
    """

    def __init__(
        self,
        h_dim: int,
        u_dim: int,
        stages: int,
        kernel_size: int = 3,
        param_expand: int = 2,
        near_zero_eps: float = 1e-5,
    ):
        super().__init__()
        padding = kernel_size // 2
        param_dim = h_dim * param_expand
        self.near_zero_eps = near_zero_eps
        self.psi = nn.Sequential(
            nn.Conv2d(u_dim, param_dim, kernel_size, padding=padding),
            nn.GELU(),
            nn.Conv2d(param_dim, h_dim * 4, kernel_size, padding=padding),
        )
        self.delta_proj = nn.Conv2d(u_dim, h_dim, kernel_size, padding=padding)
        self.b_proj = nn.Conv2d(u_dim, h_dim, kernel_size, padding=padding)
        self.d_proj = nn.Conv2d(u_dim, h_dim, kernel_size, padding=padding)
        self.stage_delta_bias = nn.Parameter(torch.zeros(stages, h_dim))

    def forward(self, h: Tensor, u: Tensor, stage_idx: int) -> tuple[Tensor, Tensor]:
        params = self.psi(u)
        a, _, c, d = params.chunk(4, dim=1)
        bias = self.stage_delta_bias[stage_idx].view(1, -1, 1, 1)
        delta = F.softplus(self.delta_proj(u) + bias)
        a_diag = -F.softplus(a)
        bu = self.b_proj(u)

        a_bar = torch.exp(delta * a_diag)
        b_bar = torch.where(
            a_diag.abs() < self.near_zero_eps,
            delta,
            (a_bar - 1.0) / a_diag,
        )
        h_next = a_bar * h + b_bar * bu
        y_out = c * h_next + d * self.d_proj(u)
        return h_next, y_out


class SharedUnfoldingStep(nn.Module):
    """
    UnfoldingStep that uses a shared transition core with stage awareness.

    The core (SSM or DUN) is a single instance shared by all stages.
    For the SSM variant, stage differentiation comes from per-stage delta bias;
    for the DUN variant, stage differentiation comes from the evolving states.
    """

    def __init__(
        self,
        core: nn.Module,
        stage_idx: int,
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
        self.stage_idx = stage_idx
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

    def forward(self, x: Tensor, y: Tensor, d: Tensor, h: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        g = self.dc_field(x, y, d)
        u = torch.cat([self.fx(x), self.fy(y), self.fg(g), d], dim=1)
        h_next, update_features = self.core(h, u, self.stage_idx)
        dx = self.out_head(update_features)
        x_next = x + dx
        d_next = self.deg_update(x_next, x, y, d)
        return x_next, d_next, h_next, g


class SharedMinimalCURE(_MinimalRestorationBase):
    """
    Minimal CURE with a single SSM core shared across all unfolding stages.

    Stage differentiation is achieved through per-stage learnable delta biases
    that modulate the SSM discretization step size, while the continuous-time
    dynamics operator (A, B, C, D) remains identical for all stages.
    """

    def __init__(
        self,
        stages: int = 6,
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
    ):
        u_dim = feat_dim * 3 + d_dim
        shared_core = SharedExpSSMBlock(
            h_dim=h_dim,
            u_dim=u_dim,
            stages=stages,
            kernel_size=ssm_kernel_size,
        )
        steps = nn.ModuleList(
            [
                SharedUnfoldingStep(
                    core=shared_core,
                    stage_idx=k,
                    image_channels=image_channels,
                    d_dim=d_dim,
                    feat_dim=feat_dim,
                    h_dim=h_dim,
                    dc_field_type=dc_field_type,
                    implicit_field_hidden_dim=implicit_field_hidden_dim,
                    implicit_field_kernel_size=implicit_field_kernel_size,
                    implicit_field_init_scale=implicit_field_init_scale,
                )
                for k in range(stages)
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


class SharedSSMBlockWithFiLM(nn.Module):
    """
    Shared SSM where per-stage FiLM modulation is applied to input u
    before it enters the shared transition, so all SSM projections
    (A, B, C, D, delta) see stage-conditioned inputs.

    Compared to delta-bias-only: FiLM modulates all input channels,
    giving the shared dynamics operator a much richer per-stage signal.
    """

    def __init__(
        self,
        h_dim: int,
        u_dim: int,
        stages: int,
        emb_dim: int = 32,
        kernel_size: int = 3,
        param_expand: int = 2,
        near_zero_eps: float = 1e-5,
    ):
        super().__init__()
        padding = kernel_size // 2
        param_dim = h_dim * param_expand
        self.near_zero_eps = near_zero_eps

        self.psi = nn.Sequential(
            nn.Conv2d(u_dim, param_dim, kernel_size, padding=padding),
            nn.GELU(),
            nn.Conv2d(param_dim, h_dim * 4, kernel_size, padding=padding),
        )
        self.delta_proj = nn.Conv2d(u_dim, h_dim, kernel_size, padding=padding)
        self.b_proj = nn.Conv2d(u_dim, h_dim, kernel_size, padding=padding)
        self.d_proj = nn.Conv2d(u_dim, h_dim, kernel_size, padding=padding)

        self.stage_emb = nn.Embedding(stages, emb_dim)
        self.film_proj = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * 2),
            nn.GELU(),
            nn.Linear(emb_dim * 2, u_dim * 2),
        )
        nn.init.zeros_(self.film_proj[-1].weight)
        nn.init.zeros_(self.film_proj[-1].bias)

    def forward(self, h: Tensor, u: Tensor, stage_idx: int) -> tuple[Tensor, Tensor]:
        idx = torch.tensor(stage_idx, device=h.device, dtype=torch.long)
        emb = self.stage_emb(idx)
        gamma, beta = self.film_proj(emb).chunk(2, dim=-1)
        u = u * (1.0 + gamma.view(1, -1, 1, 1)) + beta.view(1, -1, 1, 1)

        params = self.psi(u)
        a, _, c, d = params.chunk(4, dim=1)
        delta = F.softplus(self.delta_proj(u))
        a_diag = -F.softplus(a)
        bu = self.b_proj(u)

        a_bar = torch.exp(delta * a_diag)
        b_bar = torch.where(
            a_diag.abs() < self.near_zero_eps,
            delta,
            (a_bar - 1.0) / a_diag,
        )
        h_next = a_bar * h + b_bar * bu
        y_out = c * h_next + d * self.d_proj(u)
        return h_next, y_out


class SharedMinimalCUREFiLM(_MinimalRestorationBase):
    """
    Minimal CURE with a single SSM core shared across all stages,
    differentiated by per-stage FiLM modulation on the input features.
    """

    def __init__(
        self,
        stages: int = 6,
        image_channels: int = 3,
        d_dim: int = 16,
        feat_dim: int = 32,
        h_dim: int = 64,
        ssm_kernel_size: int = 3,
        film_emb_dim: int = 32,
        dc_field_type: str = "explicit",
        implicit_field_hidden_dim: int = 32,
        implicit_field_kernel_size: int = 3,
        implicit_field_init_scale: float = 0.1,
        return_dict: bool = True,
    ):
        u_dim = feat_dim * 3 + d_dim
        shared_core = SharedSSMBlockWithFiLM(
            h_dim=h_dim,
            u_dim=u_dim,
            stages=stages,
            emb_dim=film_emb_dim,
            kernel_size=ssm_kernel_size,
        )
        steps = nn.ModuleList(
            [
                SharedUnfoldingStep(
                    core=shared_core,
                    stage_idx=k,
                    image_channels=image_channels,
                    d_dim=d_dim,
                    feat_dim=feat_dim,
                    h_dim=h_dim,
                    dc_field_type=dc_field_type,
                    implicit_field_hidden_dim=implicit_field_hidden_dim,
                    implicit_field_kernel_size=implicit_field_kernel_size,
                    implicit_field_init_scale=implicit_field_init_scale,
                )
                for k in range(stages)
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


class _DUNCoreAdapter(nn.Module):
    """Wraps DUNUpdateBlock to accept (h, u, stage_idx) and ignore stage_idx."""

    def __init__(self, dun: DUNUpdateBlock):
        super().__init__()
        self.dun = dun

    def forward(self, h: Tensor, u: Tensor, stage_idx: int = 0) -> tuple[Tensor, Tensor]:
        return self.dun(h, u)


class SharedMinimalCUREDUN(_MinimalRestorationBase):
    """
    Ablation: same shared-step structure as SharedMinimalCURE, but with a
    plain DUN residual CNN core instead of the SSM.

    The DUN core is shared across all stages. Stage differentiation comes
    purely from the evolving latent states (no explicit stage embedding).
    """

    def __init__(
        self,
        stages: int = 6,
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
        shared_core = _DUNCoreAdapter(
            DUNUpdateBlock(h_dim=h_dim, u_dim=u_dim, kernel_size=dun_kernel_size)
        )
        steps = nn.ModuleList(
            [
                SharedUnfoldingStep(
                    core=shared_core,
                    stage_idx=0,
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
