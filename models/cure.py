from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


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


class ImageResBlock(nn.Module):
    def __init__(self, channels: int = 3, hidden_channels: int = 32, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        last = nn.Conv2d(hidden_channels, channels, kernel_size, padding=padding)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.body = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size, padding=padding),
            nn.GELU(),
            last,
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


class IdentityPreStep(nn.Module):
    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        return x


class GDMPreStep(nn.Module):
    """DGUNet-style learnable image-domain data-consistency pre-step."""

    def __init__(
        self,
        image_channels: int = 3,
        hidden_dim: int = 32,
        kernel_size: int = 3,
        init_step: float = 0.5,
        max_step: float = 1.0,
    ):
        super().__init__()
        if max_step <= 0.0:
            raise ValueError(f"GDMPreStep max_step must be > 0, got {max_step}.")
        self.phi = ImageResBlock(image_channels, hidden_dim, kernel_size)
        self.phit = ImageResBlock(image_channels, hidden_dim, kernel_size)
        self.max_step = float(max_step)
        bounded_init = max(min(float(init_step) / self.max_step, 0.99), -0.99)
        self.raw_step = nn.Parameter(torch.tensor(math.atanh(bounded_init)))

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        residual = self.phi(x) - y
        step = torch.tanh(self.raw_step) * self.max_step
        return x - step * self.phit(residual)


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
    ):
        super().__init__()
        if depth < 1:
            raise ValueError(f"TinyUNetPrior depth must be >= 1, got {depth}.")
        if max_scale <= 0.0:
            raise ValueError(f"TinyUNetPrior max_scale must be > 0, got {max_scale}.")
        hidden_channels = hidden_channels or channels
        self.max_scale = float(max_scale)
        self.delta_bound = float(delta_bound)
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
        self.out = nn.Conv2d(hidden_channels, channels, 3, padding=1)
        bounded_init = max(min(float(init_scale) / self.max_scale, 0.99), -0.99)
        self.raw_res_scale = nn.Parameter(torch.tensor(math.atanh(bounded_init)))

    def forward(self, x: Tensor) -> Tensor:
        skips = []
        cur = x
        for enc, down in zip(self.enc_blocks, self.down_blocks):
            skip = enc(cur)
            skips.append(skip)
            cur = down(skip)

        cur = self.bottleneck(cur)
        for skip, fuse in zip(reversed(skips), reversed(self.fuse_blocks)):
            cur = F.interpolate(cur, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            cur = fuse(torch.cat([cur, skip], dim=1))

        delta = torch.tanh(self.out(cur)) * self.delta_bound
        res_scale = torch.tanh(self.raw_res_scale) * self.max_scale
        return x + res_scale * delta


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
        sam_feedback_dim: int = 0,
        use_sam_lite: bool = False,
        use_unet_prior: bool = False,
        unet_prior_init_scale: float = 0.1,
        unet_prior_depth: int = 1,
        unet_prior_max_scale: float = 0.25,
        unet_prior_delta_bound: float = 1.0,
        unet_prior_block_type: str = "conv",
        use_gdm_prestep: bool = False,
        gdm_hidden_dim: int = 32,
        gdm_kernel_size: int = 3,
        gdm_init_step: float = 0.5,
        gdm_max_step: float = 1.0,
    ):
        super().__init__()
        self.core = core
        self.uses_sam_feedback = sam_feedback_dim > 0
        self.use_sam_lite = use_sam_lite
        self.gdm_prestep = (
            GDMPreStep(
                image_channels=image_channels,
                hidden_dim=gdm_hidden_dim,
                kernel_size=gdm_kernel_size,
                init_step=gdm_init_step,
                max_step=gdm_max_step,
            )
            if use_gdm_prestep
            else IdentityPreStep()
        )
        self.fx = ConvBlock(image_channels, feat_dim, kernel_size=feature_kernel_size)
        self.fy = ConvBlock(image_channels, feat_dim, kernel_size=feature_kernel_size)
        self.fg = ConvBlock(image_channels, feat_dim, kernel_size=feature_kernel_size)
        if self.uses_sam_feedback:
            self.fsam = ConvBlock(sam_feedback_dim, feat_dim, kernel_size=feature_kernel_size)
        out_padding = out_kernel_size // 2
        if self.use_sam_lite:
            self.sam_prior = (
                TinyUNetPrior(
                    channels=h_dim,
                    init_scale=unet_prior_init_scale,
                    depth=unet_prior_depth,
                    max_scale=unet_prior_max_scale,
                    delta_bound=unet_prior_delta_bound,
                    block_type=unet_prior_block_type,
                )
                if use_unet_prior
                else nn.Identity()
            )
            self.sam_lite = SAMLite(h_dim=h_dim, image_channels=image_channels, kernel_size=out_kernel_size)
        else:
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

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        d: Tensor,
        h: Tensor,
        sam_feedback: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        x_dc = self.gdm_prestep(x, y)
        g = self.dc_field(x_dc, y, d)
        features = [self.fx(x_dc), self.fy(y), self.fg(g), d]
        if self.uses_sam_feedback:
            if sam_feedback is None:
                sam_feedback = h.new_zeros(h.shape)
            features.append(self.fsam(sam_feedback))
        u = torch.cat(features, dim=1)
        h_next, update_features = self.core(h, u)
        if self.use_sam_lite:
            update_features = self.sam_prior(update_features)
            next_feedback, x_next = self.sam_lite(update_features, x_dc)
        else:
            dx = self.out_head(update_features)
            x_next = x_dc + dx
            next_feedback = sam_feedback
        d_next = self.deg_update(x_next, x, y, d)
        if self.use_sam_lite:
            return x_next, d_next, h_next, g, next_feedback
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
        sam_feedback = None

        for step in self.steps:
            if getattr(step, "uses_sam_feedback", False):
                x, d, h, g, sam_feedback = step(x, y, d, h, sam_feedback)
            else:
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
        use_gdm_prestep: bool = False,
        gdm_hidden_dim: int = 32,
        gdm_kernel_size: int = 3,
        gdm_init_step: float = 0.5,
        gdm_max_step: float = 1.0,
        return_dict: bool = True,
    ):
        u_dim = feat_dim * 3 + d_dim
        steps = nn.ModuleList(
            [
                UnfoldingStep(
                    core=ExpSSMBlock(h_dim=h_dim, u_dim=u_dim, kernel_size=ssm_kernel_size),
                    image_channels=image_channels,
                    d_dim=d_dim,
                    feat_dim=feat_dim,
                    h_dim=h_dim,
                    dc_field_type=dc_field_type,
                    implicit_field_hidden_dim=implicit_field_hidden_dim,
                    implicit_field_kernel_size=implicit_field_kernel_size,
                    implicit_field_init_scale=implicit_field_init_scale,
                    use_gdm_prestep=use_gdm_prestep,
                    gdm_hidden_dim=gdm_hidden_dim,
                    gdm_kernel_size=gdm_kernel_size,
                    gdm_init_step=gdm_init_step,
                    gdm_max_step=gdm_max_step,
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


class CURESAMLite(_RestorationBase):
    """CURE with DGUNet-style lightweight SAM feedback between stages."""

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
        use_gdm_prestep: bool = False,
        gdm_hidden_dim: int = 32,
        gdm_kernel_size: int = 3,
        gdm_init_step: float = 0.5,
        gdm_max_step: float = 1.0,
        return_dict: bool = True,
    ):
        u_dim = feat_dim * 4 + d_dim
        steps = nn.ModuleList(
            [
                UnfoldingStep(
                    core=ExpSSMBlock(h_dim=h_dim, u_dim=u_dim, kernel_size=ssm_kernel_size),
                    image_channels=image_channels,
                    d_dim=d_dim,
                    feat_dim=feat_dim,
                    h_dim=h_dim,
                    dc_field_type=dc_field_type,
                    implicit_field_hidden_dim=implicit_field_hidden_dim,
                    implicit_field_kernel_size=implicit_field_kernel_size,
                    implicit_field_init_scale=implicit_field_init_scale,
                    sam_feedback_dim=h_dim,
                    use_sam_lite=True,
                    use_gdm_prestep=use_gdm_prestep,
                    gdm_hidden_dim=gdm_hidden_dim,
                    gdm_kernel_size=gdm_kernel_size,
                    gdm_init_step=gdm_init_step,
                    gdm_max_step=gdm_max_step,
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


class CURESAMUNet(_RestorationBase):
    """CURE SAM-lite variant with a one-level U-Net prior before image feedback."""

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
        unet_prior_init_scale: float = 0.1,
        unet_prior_depth: int = 1,
        unet_prior_max_scale: float = 0.25,
        unet_prior_delta_bound: float = 1.0,
        unet_prior_block_type: str = "conv",
        use_gdm_prestep: bool = False,
        gdm_hidden_dim: int = 32,
        gdm_kernel_size: int = 3,
        gdm_init_step: float = 0.5,
        gdm_max_step: float = 1.0,
        return_dict: bool = True,
    ):
        u_dim = feat_dim * 4 + d_dim
        steps = nn.ModuleList(
            [
                UnfoldingStep(
                    core=ExpSSMBlock(h_dim=h_dim, u_dim=u_dim, kernel_size=ssm_kernel_size),
                    image_channels=image_channels,
                    d_dim=d_dim,
                    feat_dim=feat_dim,
                    h_dim=h_dim,
                    dc_field_type=dc_field_type,
                    implicit_field_hidden_dim=implicit_field_hidden_dim,
                    implicit_field_kernel_size=implicit_field_kernel_size,
                    implicit_field_init_scale=implicit_field_init_scale,
                    sam_feedback_dim=h_dim,
                    use_sam_lite=True,
                    use_unet_prior=True,
                    unet_prior_init_scale=unet_prior_init_scale,
                    unet_prior_depth=unet_prior_depth,
                    unet_prior_max_scale=unet_prior_max_scale,
                    unet_prior_delta_bound=unet_prior_delta_bound,
                    unet_prior_block_type=unet_prior_block_type,
                    use_gdm_prestep=use_gdm_prestep,
                    gdm_hidden_dim=gdm_hidden_dim,
                    gdm_kernel_size=gdm_kernel_size,
                    gdm_init_step=gdm_init_step,
                    gdm_max_step=gdm_max_step,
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
        use_gdm_prestep: bool = False,
        gdm_hidden_dim: int = 32,
        gdm_kernel_size: int = 3,
        gdm_init_step: float = 0.5,
        gdm_max_step: float = 1.0,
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
                    use_gdm_prestep=use_gdm_prestep,
                    gdm_hidden_dim=gdm_hidden_dim,
                    gdm_kernel_size=gdm_kernel_size,
                    gdm_init_step=gdm_init_step,
                    gdm_max_step=gdm_max_step,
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
