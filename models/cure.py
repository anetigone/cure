from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Prior building blocks
# ---------------------------------------------------------------------------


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


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * self.net(x)


class HINCAConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding)
        self.act = nn.GELU()
        norm_channels = out_channels // 2
        self.norm = nn.InstanceNorm2d(norm_channels, affine=True) if norm_channels > 0 else nn.Identity()
        self.ca = ChannelAttention(out_channels)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv1(x)
        if isinstance(self.norm, nn.InstanceNorm2d):
            left, right = torch.split(out, [out.shape[1] // 2, out.shape[1] - out.shape[1] // 2], dim=1)
            out = torch.cat([self.norm(left), right], dim=1)
        out = self.act(out)
        out = self.ca(self.conv2(out))
        return self.skip(x) + out


def make_prior_block(kind: str, in_channels: int, out_channels: int, kernel_size: int = 3) -> nn.Module:
    kind = kind.lower()
    if kind in {"conv", "plain"}:
        return ConvBlock(in_channels, out_channels, kernel_size)
    if kind in {"hinca", "hin_ca", "hin-ca"}:
        return HINCAConvBlock(in_channels, out_channels, kernel_size)
    raise ValueError(f"Unknown prior block type: {kind}")


class DegradationSFT(nn.Module):
    """Stable spatial feature transform conditioned on the degradation map."""

    def __init__(self, d_dim: int, channels: int, hidden_dim: int | None = None, init_scale: float = 0.1):
        super().__init__()
        hidden_dim = hidden_dim or max(d_dim, channels // 2, 1)
        self.net = nn.Sequential(
            nn.Conv2d(d_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, channels * 2, 3, padding=1),
        )
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor, d: Tensor | None) -> Tensor:
        if d is None:
            return x
        if d.shape[-2:] != x.shape[-2:]:
            d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        gamma, beta = self.net(d).chunk(2, dim=1)
        modulation = x * torch.tanh(gamma) + torch.tanh(beta)
        return x + self.scale * modulation


# ---------------------------------------------------------------------------
# Data-consistency field
# ---------------------------------------------------------------------------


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
        gate_logits, direction = self.net(torch.cat([x, y, residual, d_map], dim=1)).chunk(2, dim=1)
        correction = torch.sigmoid(gate_logits) * torch.tanh(direction)
        return self.base_scale * residual + self.correction_scale * correction


# ---------------------------------------------------------------------------
# Degradation encoder / update
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Exponential SSM core
# ---------------------------------------------------------------------------


class ExpSSMBlock(nn.Module):
    """
    One diagonal exponential Euler SSM update.

    A is constrained negative with -softplus(a), so exp(delta * A) remains
    stable for positive delta.
    """

    def __init__(
        self,
        h_dim: int,
        u_dim: int,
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


# ---------------------------------------------------------------------------
# Stage attention module (SAM-lite) & TinyUNet prior
# ---------------------------------------------------------------------------


class SAMLite(nn.Module):
    """Lightweight stage attention module for image-feedback unfolding."""

    def __init__(self, h_dim: int, image_channels: int = 3, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.feature_head = nn.Conv2d(h_dim, h_dim, kernel_size, padding=padding)
        self.image_head = nn.Conv2d(h_dim, image_channels, kernel_size, padding=padding)
        nn.init.zeros_(self.image_head.weight)
        nn.init.zeros_(self.image_head.bias)

    def forward(self, features: Tensor, x: Tensor) -> tuple[Tensor, Tensor]:
        feedback = self.feature_head(features) + features
        image = self.image_head(features) + x
        return feedback, image


class TinyUNetPrior(nn.Module):
    """Small configurable U-Net prior over latent update features."""

    def __init__(
        self,
        channels: int,
        hidden_channels: int | None = None,
        init_scale: float = 0.1,
        depth: int = 1,
        max_scale: float = 0.25,
        delta_bound: float = 1.0,
        block_type: str = "conv",
        condition_type: str = "none",
        d_dim: int | None = None,
        sft_hidden_dim: int | None = None,
        sft_init_scale: float = 0.1,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError(f"TinyUNetPrior depth must be >= 1, got {depth}.")
        if max_scale <= 0.0:
            raise ValueError(f"TinyUNetPrior max_scale must be > 0, got {max_scale}.")
        condition_type = condition_type.lower()
        if condition_type not in {"none", "sft"}:
            raise ValueError(f"Unknown TinyUNetPrior condition_type: {condition_type}")
        if condition_type == "sft" and d_dim is None:
            raise ValueError("TinyUNetPrior with condition_type='sft' requires d_dim.")
        hidden_channels = hidden_channels or channels
        self.max_scale = float(max_scale)
        self.delta_bound = float(delta_bound)
        self.condition_type = condition_type
        self.enc_blocks = nn.ModuleList(
            [
                make_prior_block(block_type, channels if level == 0 else hidden_channels, hidden_channels)
                for level in range(depth)
            ]
        )
        self.down_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(hidden_channels, hidden_channels, 3, stride=2, padding=1),
                    nn.GELU(),
                )
                for _ in range(depth)
            ]
        )
        self.bottleneck = make_prior_block(block_type, hidden_channels, hidden_channels)
        self.fuse_blocks = nn.ModuleList(
            [make_prior_block(block_type, hidden_channels * 2, hidden_channels) for _ in range(depth)]
        )
        if condition_type == "sft":
            self.enc_sfts = nn.ModuleList(
                [DegradationSFT(d_dim, hidden_channels, sft_hidden_dim, sft_init_scale) for _ in range(depth)]
            )
            self.bottleneck_sft = DegradationSFT(d_dim, hidden_channels, sft_hidden_dim, sft_init_scale)
            self.fuse_sfts = nn.ModuleList(
                [DegradationSFT(d_dim, hidden_channels, sft_hidden_dim, sft_init_scale) for _ in range(depth)]
            )
        else:
            self.enc_sfts = nn.ModuleList([nn.Identity() for _ in range(depth)])
            self.bottleneck_sft = nn.Identity()
            self.fuse_sfts = nn.ModuleList([nn.Identity() for _ in range(depth)])
        self.out = nn.Conv2d(hidden_channels, channels, 3, padding=1)
        bounded_init = max(min(float(init_scale) / self.max_scale, 0.99), -0.99)
        self.raw_res_scale = nn.Parameter(torch.tensor(math.atanh(bounded_init)))

    def _condition(self, layer: nn.Module, x: Tensor, d: Tensor | None) -> Tensor:
        if isinstance(layer, DegradationSFT):
            return layer(x, d)
        return layer(x)

    def forward(self, x: Tensor, d: Tensor | None = None) -> Tensor:
        skips = []
        cur = x
        for enc, sft, down in zip(self.enc_blocks, self.enc_sfts, self.down_blocks):
            skip = enc(cur)
            skip = self._condition(sft, skip, d)
            skips.append(skip)
            cur = down(skip)

        cur = self.bottleneck(cur)
        cur = self._condition(self.bottleneck_sft, cur, d)
        for skip, fuse, sft in zip(reversed(skips), reversed(self.fuse_blocks), reversed(self.fuse_sfts)):
            cur = F.interpolate(cur, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            cur = fuse(torch.cat([cur, skip], dim=1))
            cur = self._condition(sft, cur, d)

        delta = torch.tanh(self.out(cur)) * self.delta_bound
        res_scale = torch.tanh(self.raw_res_scale) * self.max_scale
        return x + res_scale * delta


# ---------------------------------------------------------------------------
# Single unfolding step (SAM-lite + U-Net prior, always-on)
# ---------------------------------------------------------------------------


class UnfoldingStep(nn.Module):
    def __init__(
        self,
        core: nn.Module,
        image_channels: int = 3,
        d_dim: int = 16,
        feat_dim: int = 32,
        h_dim: int = 64,
        feature_kernel_size: int = 3,
        feature_block_type: str = "hinca",
        out_kernel_size: int = 3,
        degrad_update_hidden_dim: int = 32,
        degrad_update_kernel_size: int = 3,
        degrad_update_init_gate: float = 0.1,
        dc_field_type: str = "explicit",
        implicit_field_hidden_dim: int = 32,
        implicit_field_kernel_size: int = 3,
        implicit_field_init_scale: float = 0.1,
        unet_prior_init_scale: float = 0.1,
        unet_prior_depth: int = 1,
        unet_prior_max_scale: float = 0.25,
        unet_prior_delta_bound: float = 1.0,
        unet_prior_block_type: str = "conv",
        unet_prior_condition_type: str = "none",
        unet_prior_sft_hidden_dim: int | None = None,
        unet_prior_sft_init_scale: float = 0.1,
        sam_feedback_dim: int = 64,
    ):
        super().__init__()
        # Feature projections: x, y, g, sam_feedback → feat_dim each
        self.fx = make_prior_block(feature_block_type, image_channels, feat_dim, kernel_size=feature_kernel_size)
        self.fy = make_prior_block(feature_block_type, image_channels, feat_dim, kernel_size=feature_kernel_size)
        self.fg = make_prior_block(feature_block_type, image_channels, feat_dim, kernel_size=feature_kernel_size)
        self.fsam = make_prior_block(feature_block_type, sam_feedback_dim, feat_dim, kernel_size=feature_kernel_size)

        # Core SSM transition
        self.core = core

        # SAM-lite + U-Net prior (always active)
        self.sam_prior = TinyUNetPrior(
            channels=h_dim,
            init_scale=unet_prior_init_scale,
            depth=unet_prior_depth,
            max_scale=unet_prior_max_scale,
            delta_bound=unet_prior_delta_bound,
            block_type=unet_prior_block_type,
            condition_type=unet_prior_condition_type,
            d_dim=d_dim,
            sft_hidden_dim=unet_prior_sft_hidden_dim,
            sft_init_scale=unet_prior_sft_init_scale,
        )
        self.sam_lite = SAMLite(h_dim=h_dim, image_channels=image_channels, kernel_size=out_kernel_size)

        # DC field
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

        # Degradation update
        self.deg_update = DegradUpdate(
            image_channels=image_channels,
            d_dim=d_dim,
            hidden_dim=degrad_update_hidden_dim,
            kernel_size=degrad_update_kernel_size,
            init_gate=degrad_update_init_gate,
        )

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        d: Tensor,
        h: Tensor,
        sam_feedback: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if sam_feedback is None:
            sam_feedback = h.new_zeros(h.shape)

        g = self.dc_field(x, y, d)
        u = torch.cat([self.fx(x), self.fy(y), self.fg(g), d, self.fsam(sam_feedback)], dim=1)
        h_next, update_features = self.core(h, u)
        update_features = self.sam_prior(update_features, d)
        next_feedback, x_next = self.sam_lite(update_features, x)
        d_next = self.deg_update(x_next, x, y, d)
        return x_next, d_next, h_next, g, next_feedback


# ---------------------------------------------------------------------------
# Base / full model
# ---------------------------------------------------------------------------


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
        sam_feedback = None

        for step in self.steps:
            x, d, h, g, sam_feedback = step(x, y, d, h, sam_feedback)
            trajectory.append(x)
            dc_fields.append(g)

        if self.return_dict:
            return {"pred": x, "trajectory": trajectory, "dc_fields": dc_fields}
        if return_traj:
            return x, trajectory
        return x


class CURE(_RestorationBase):
    """CURE: Contextual Unfolding for Restoration via Exponential SSM with SAM-lite + U-Net prior."""

    def __init__(
        self,
        stages: int = 3,
        image_channels: int = 3,
        d_dim: int = 16,
        feat_dim: int = 32,
        h_dim: int = 64,
        ssm_kernel_size: int = 3,
        feature_block_type: str = "hinca",
        dc_field_type: str = "explicit",
        implicit_field_hidden_dim: int = 32,
        implicit_field_kernel_size: int = 3,
        implicit_field_init_scale: float = 0.1,
        unet_prior_init_scale: float = 0.1,
        unet_prior_depth: int = 1,
        unet_prior_max_scale: float = 0.25,
        unet_prior_delta_bound: float = 1.0,
        unet_prior_block_type: str = "conv",
        unet_prior_condition_type: str = "none",
        unet_prior_sft_hidden_dim: int | None = None,
        unet_prior_sft_init_scale: float = 0.1,
        return_dict: bool = True,
    ):
        u_dim = feat_dim * 4 + d_dim  # fx + fy + fg + d + fsam
        steps = nn.ModuleList(
            [
                UnfoldingStep(
                    core=ExpSSMBlock(h_dim=h_dim, u_dim=u_dim, kernel_size=ssm_kernel_size),
                    image_channels=image_channels,
                    d_dim=d_dim,
                    feat_dim=feat_dim,
                    h_dim=h_dim,
                    feature_block_type=feature_block_type,
                    dc_field_type=dc_field_type,
                    implicit_field_hidden_dim=implicit_field_hidden_dim,
                    implicit_field_kernel_size=implicit_field_kernel_size,
                    implicit_field_init_scale=implicit_field_init_scale,
                    sam_feedback_dim=h_dim,
                    unet_prior_init_scale=unet_prior_init_scale,
                    unet_prior_depth=unet_prior_depth,
                    unet_prior_max_scale=unet_prior_max_scale,
                    unet_prior_delta_bound=unet_prior_delta_bound,
                    unet_prior_block_type=unet_prior_block_type,
                    unet_prior_condition_type=unet_prior_condition_type,
                    unet_prior_sft_hidden_dim=unet_prior_sft_hidden_dim,
                    unet_prior_sft_init_scale=unet_prior_sft_init_scale,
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
