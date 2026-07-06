from __future__ import annotations

import math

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
            left, right = torch.split(
                out,
                [out.shape[1] // 2, out.shape[1] - out.shape[1] // 2],
                dim=1,
            )
            out = torch.cat([self.norm(left), right], dim=1)
        out = self.act(out)
        out = self.ca(self.conv2(out))
        return self.skip(x) + out


def make_prior_block(
    kind: str,
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
) -> nn.Module:
    kind = kind.lower()
    if kind in {"conv", "plain"}:
        return ConvBlock(in_channels, out_channels, kernel_size)
    if kind in {"hinca", "hin_ca", "hin-ca"}:
        return HINCAConvBlock(in_channels, out_channels, kernel_size)
    raise ValueError(f"Unknown prior block type: {kind}")


class DegradationSFT(nn.Module):
    """Stable spatial feature transform conditioned on the degradation map."""

    def __init__(
        self,
        d_dim: int,
        channels: int,
        hidden_dim: int | None = None,
        init_scale: float = 0.1,
    ):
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
                make_prior_block(
                    block_type,
                    channels if level == 0 else hidden_channels,
                    hidden_channels,
                )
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
            [
                make_prior_block(block_type, hidden_channels * 2, hidden_channels)
                for _ in range(depth)
            ]
        )
        if condition_type == "sft":
            self.enc_sfts = nn.ModuleList(
                [
                    DegradationSFT(d_dim, hidden_channels, sft_hidden_dim, sft_init_scale)
                    for _ in range(depth)
                ]
            )
            self.bottleneck_sft = DegradationSFT(
                d_dim,
                hidden_channels,
                sft_hidden_dim,
                sft_init_scale,
            )
            self.fuse_sfts = nn.ModuleList(
                [
                    DegradationSFT(d_dim, hidden_channels, sft_hidden_dim, sft_init_scale)
                    for _ in range(depth)
                ]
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
        for skip, fuse, sft in zip(
            reversed(skips),
            reversed(self.fuse_blocks),
            reversed(self.fuse_sfts),
        ):
            cur = F.interpolate(cur, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            cur = fuse(torch.cat([cur, skip], dim=1))
            cur = self._condition(sft, cur, d)

        delta = torch.tanh(self.out(cur)) * self.delta_bound
        res_scale = torch.tanh(self.raw_res_scale) * self.max_scale
        return x + res_scale * delta


__all__ = [
    "ChannelAttention",
    "ConvBlock",
    "DegradationSFT",
    "HINCAConvBlock",
    "TinyUNetPrior",
    "make_prior_block",
]
