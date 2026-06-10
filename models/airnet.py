from __future__ import annotations

from copy import deepcopy

import torch
from torch import Tensor, nn
import torch.nn.functional as F

try:
    from mmcv.ops import modulated_deform_conv2d
except Exception:  # pragma: no cover - optional dependency
    modulated_deform_conv2d = None


def default_conv(in_channels: int, out_channels: int, kernel_size: int, bias: bool = True) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=bias)


class ResBlock(nn.Module):
    def __init__(self, in_feat: int, out_feat: int, stride: int = 1):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_feat, out_feat, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_feat),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_feat, out_feat, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_feat),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_feat, out_feat, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_feat),
        )
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.backbone(x) + self.shortcut(x))


class ResEncoder(nn.Module):
    def __init__(self, dim: int = 256, inter_channels: int = 64):
        super().__init__()
        self.e_pre = ResBlock(in_feat=3, out_feat=inter_channels, stride=1)
        self.e = nn.Sequential(
            ResBlock(in_feat=inter_channels, out_feat=128, stride=2),
            ResBlock(in_feat=128, out_feat=dim, stride=2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(dim, dim),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        inter = self.e_pre(x)
        fea = self.e(inter).flatten(1)
        out = self.mlp(fea)
        return fea, out, inter


class MoCo(nn.Module):
    def __init__(
        self,
        base_encoder: nn.Module,
        dim: int = 256,
        queue_size: int = 256,
        momentum: float = 0.999,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.queue_size = queue_size
        self.momentum = momentum
        self.temperature = temperature
        self.encoder_q = base_encoder
        self.encoder_k = deepcopy(base_encoder)

        for param_k in self.encoder_k.parameters():
            param_k.requires_grad = False

        self.register_buffer("queue", F.normalize(torch.randn(dim, queue_size), dim=0))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.mul_(self.momentum).add_(param_q.data, alpha=1.0 - self.momentum)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: Tensor) -> None:
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr.item())
        end = ptr + batch_size
        if end <= self.queue_size:
            self.queue[:, ptr:end] = keys.T
        else:
            first = self.queue_size - ptr
            self.queue[:, ptr:] = keys[:first].T
            self.queue[:, : end % self.queue_size] = keys[first:].T
        self.queue_ptr[0] = end % self.queue_size

    def forward(self, im_q: Tensor, im_k: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor] | tuple[Tensor, Tensor]:
        if self.training:
            embedding, q, inter = self.encoder_q(im_q)
            q = F.normalize(q, dim=1)

            with torch.no_grad():
                self._momentum_update_key_encoder()
                _, k, _ = self.encoder_k(im_k)
                k = F.normalize(k, dim=1)

            l_pos = torch.einsum("nc,nc->n", q, k).unsqueeze(-1)
            l_neg = torch.einsum("nc,ck->nk", q, self.queue.clone().detach())
            logits = torch.cat([l_pos, l_neg], dim=1) / self.temperature
            labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
            self._dequeue_and_enqueue(k)
            return embedding, logits, labels, inter

        embedding, _, inter = self.encoder_q(im_q)
        return embedding, inter


class CBDE(nn.Module):
    def __init__(
        self,
        encoder_dim: int = 256,
        inter_channels: int = 64,
        queue_size: int = 256,
        momentum: float = 0.999,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.encoder = MoCo(
            base_encoder=ResEncoder(dim=encoder_dim, inter_channels=inter_channels),
            dim=encoder_dim,
            queue_size=queue_size,
            momentum=momentum,
            temperature=temperature,
        )

    def forward(self, x_query: Tensor, x_key: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor] | tuple[Tensor, Tensor]:
        return self.encoder(x_query, x_key)


class DegradationAwareConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int, bias: bool = False):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.conv_offset_mask = nn.Conv2d(
            in_channels * 2,
            3 * kernel_size * kernel_size,
            kernel_size=kernel_size,
            padding=padding,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=0.1)
        nn.init.zeros_(self.conv_offset_mask.weight)
        nn.init.zeros_(self.conv_offset_mask.bias)

    def forward(self, x: Tensor, inter: Tensor) -> Tensor:
        if modulated_deform_conv2d is None:
            return F.conv2d(x, self.weight, self.bias, padding=self.padding)

        offset_mask = self.conv_offset_mask(torch.cat([x, inter], dim=1))
        o1, o2, mask = torch.chunk(offset_mask, 3, dim=1)
        offset = torch.cat([o1, o2], dim=1)
        return modulated_deform_conv2d(
            x.contiguous(),
            offset,
            torch.sigmoid(mask),
            self.weight,
            self.bias,
            1,
            self.padding,
            1,
            1,
            1,
        )


class SFTLayer(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv_gamma = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        self.conv_beta = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False),
        )

    def forward(self, x: Tensor, inter: Tensor) -> Tensor:
        return x * self.conv_gamma(inter) + self.conv_beta(inter)


class DGM(nn.Module):
    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        self.dcn = DegradationAwareConv(channels, channels, kernel_size, padding=kernel_size // 2, bias=False)
        self.sft = SFTLayer(channels)

    def forward(self, x: Tensor, inter: Tensor) -> Tensor:
        return x + self.dcn(x, inter) + self.sft(x, inter)


class DGB(nn.Module):
    def __init__(self, n_feat: int, kernel_size: int):
        super().__init__()
        self.dgm1 = DGM(n_feat, kernel_size)
        self.dgm2 = DGM(n_feat, kernel_size)
        self.conv1 = default_conv(n_feat, n_feat, kernel_size)
        self.conv2 = default_conv(n_feat, n_feat, kernel_size)
        self.relu = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: Tensor, inter: Tensor) -> Tensor:
        out = self.relu(self.dgm1(x, inter))
        out = self.relu(self.conv1(out))
        out = self.relu(self.dgm2(out, inter))
        return self.conv2(out) + x


class DGG(nn.Module):
    def __init__(self, n_feat: int, kernel_size: int, n_blocks: int):
        super().__init__()
        self.blocks = nn.ModuleList([DGB(n_feat, kernel_size) for _ in range(n_blocks)])
        self.tail = default_conv(n_feat, n_feat, kernel_size)

    def forward(self, x: Tensor, inter: Tensor) -> Tensor:
        res = x
        for block in self.blocks:
            res = block(res, inter)
        return self.tail(res) + x


class DGRN(nn.Module):
    def __init__(self, n_groups: int = 5, n_blocks: int = 5, n_feats: int = 64, kernel_size: int = 3):
        super().__init__()
        self.head = default_conv(3, n_feats, kernel_size)
        self.body = nn.ModuleList([DGG(n_feats, kernel_size, n_blocks) for _ in range(n_groups)])
        self.body_tail = default_conv(n_feats, n_feats, kernel_size)
        self.tail = default_conv(n_feats, 3, kernel_size)

    def forward(self, x: Tensor, inter: Tensor) -> Tensor:
        x = self.head(x)
        res = x
        for group in self.body:
            res = group(res, inter)
        res = self.body_tail(res) + x
        return self.tail(res)


class AirNet(nn.Module):
    """AirNet baseline adapted from XLearning-SCU/2022-CVPR-AirNet.

    The original model uses mmcv modulated deformable convolution. When mmcv is
    unavailable, the degradation-aware convolution falls back to a regular conv
    while keeping the SFT branch and MoCo degradation encoder trainable.
    """

    requires_key_input = True

    def __init__(
        self,
        encoder_dim: int = 256,
        queue_size: int = 256,
        momentum: float = 0.999,
        temperature: float = 0.07,
        n_groups: int = 5,
        n_blocks: int = 5,
        n_feats: int = 64,
    ):
        super().__init__()
        self.restorer = DGRN(n_groups=n_groups, n_blocks=n_blocks, n_feats=n_feats)
        self.encoder = CBDE(
            encoder_dim=encoder_dim,
            inter_channels=n_feats,
            queue_size=queue_size,
            momentum=momentum,
            temperature=temperature,
        )

    def forward(self, x_query: Tensor, x_key: Tensor | None = None) -> Tensor | dict[str, Tensor]:
        x_key = x_query if x_key is None else x_key
        if self.training:
            _, logits, labels, inter = self.encoder(x_query, x_key)
            restored = self.restorer(x_query, inter)
            return {"pred": restored, "logits": logits, "labels": labels}

        _, inter = self.encoder(x_query, x_query)
        return self.restorer(x_query, inter)
