from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
import time
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from metrics import psnr, ssim


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return moved


def autocast_context(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def pad_to_multiple(x: torch.Tensor, multiple: int) -> tuple[torch.Tensor, tuple[int, int]]:
    if multiple <= 1:
        return x, x.shape[-2:]
    height, width = x.shape[-2:]
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (height, width)
    return F.pad(x, (0, pad_w, 0, pad_h), mode="replicate"), (height, width)


def crop_to_size(output: Any, size: tuple[int, int]) -> Any:
    height, width = size
    if isinstance(output, dict):
        return {key: crop_to_size(value, size) if torch.is_tensor(value) or isinstance(value, (list, tuple, dict)) else value
                for key, value in output.items()}
    if isinstance(output, (list, tuple)):
        return [crop_to_size(item, size) for item in output]
    if torch.is_tensor(output):
        if output.ndim >= 4:
            return output[..., :height, :width]
        return output
    return output


def forward_model(model: nn.Module, lq: torch.Tensor, batch: dict[str, Any], pad_multiple: int) -> Any:
    if getattr(model, "requires_key_input", False):
        key = batch.get("lq_key", batch["lq"])
        key, _ = pad_to_multiple(key, pad_multiple)
        if key.shape[-2:] != lq.shape[-2:]:
            key = F.interpolate(key, size=lq.shape[-2:], mode="bilinear", align_corners=False)
        return model(lq, key)
    return model(lq)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    scaler: Any | None = None,
    amp: bool = False,
    grad_clip_norm: float | None = None,
    log_interval: int = 20,
    pad_multiple: int = 8,
) -> dict[str, float]:
    model.train()
    totals = defaultdict(float)
    autocast_enabled = amp and device.type == "cuda"
    epoch_start = time.perf_counter()

    for step, batch in enumerate(loader, start=1):
        step_start = time.perf_counter()
        batch = move_batch_to_device(batch, device)
        try:
            optimizer.zero_grad(set_to_none=True)
        except TypeError:
            optimizer.zero_grad()

        lq, original_size = pad_to_multiple(batch["lq"], pad_multiple)
        with autocast_context(device, autocast_enabled):
            batch["epoch"] = epoch
            output = forward_model(model, lq, batch, pad_multiple)
            output = crop_to_size(output, original_size)
            loss = criterion(output, batch["hq"], batch)

        if scaler is not None and autocast_enabled:
            scaler.scale(loss).backward()
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        totals["loss"] += float(loss.detach().cpu())
        if log_interval > 0 and step % log_interval == 0:
            avg = totals["loss"] / step
            elapsed = time.perf_counter() - epoch_start
            step_time = time.perf_counter() - step_start
            steps_per_sec = step / max(elapsed, 1e-12)
            print(
                f"train epoch={epoch} step={step}/{len(loader)} "
                f"loss={avg:.6f} current_loss={float(loss.detach().cpu()):.6f} "
                f"step_time={step_time:.2f}s steps_per_sec={steps_per_sec:.3f}"
            )

    return {key: value / max(len(loader), 1) for key, value in totals.items()}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    pad_multiple: int = 8,
) -> dict[str, float]:
    model.eval()
    totals = defaultdict(float)

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        lq, original_size = pad_to_multiple(batch["lq"], pad_multiple)
        output = model(lq)
        output = crop_to_size(output, original_size)
        loss = criterion(output, batch["hq"], batch)
        totals["loss"] += float(loss.detach().cpu())
        totals["psnr"] += psnr(output, batch["hq"])
        totals["ssim"] += ssim(output, batch["hq"])

    return {key: value / max(len(loader), 1) for key, value in totals.items()}
