from __future__ import annotations

import math

import torch
from torch import Tensor
import torch.nn.functional as F

from losses import final_prediction


def psnr(output: Tensor | list[Tensor], target: Tensor, crop_border: int = 0) -> float:
    pred = final_prediction(output).clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    if crop_border > 0:
        pred = pred[..., crop_border:-crop_border, crop_border:-crop_border]
        target = target[..., crop_border:-crop_border, crop_border:-crop_border]
    mse = F.mse_loss(pred, target).item()
    if mse <= 0:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)


def ssim(output: Tensor | list[Tensor], target: Tensor, window_size: int = 11) -> float:
    pred = final_prediction(output).clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    pad = window_size // 2
    channels = pred.shape[1]
    kernel = pred.new_ones(channels, 1, window_size, window_size) / float(window_size * window_size)

    mu_x = F.conv2d(pred, kernel, padding=pad, groups=channels)
    mu_y = F.conv2d(target, kernel, padding=pad, groups=channels)
    sigma_x = F.conv2d(pred * pred, kernel, padding=pad, groups=channels) - mu_x * mu_x
    sigma_y = F.conv2d(target * target, kernel, padding=pad, groups=channels) - mu_y * mu_y
    sigma_xy = F.conv2d(pred * target, kernel, padding=pad, groups=channels) - mu_x * mu_y

    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    )
    return score.mean().item()
