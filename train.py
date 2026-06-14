from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from dataset import split_dataset
from engine import evaluate, train_one_epoch
from losses import build_loss
from models import build_model
from utils.config import load_config, save_config
from utils.seed import seed_everything


def format_seconds(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, sec = divmod(rem, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{sec:02d}s"
    if minutes:
        return f"{minutes:d}m{sec:02d}s"
    return f"{sec:d}s"


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total, trainable


def current_lr(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_experiment_summary(
    config_path: str,
    config: dict[str, Any],
    output_dir: Path,
    device: torch.device,
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
) -> None:
    total_params, trainable_params = count_parameters(model)
    train_cfg = config.get("train", {})
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    optimizer_cfg = config.get("optimizer", {})
    scheduler_cfg = config.get("scheduler")
    loss_cfg = config.get("loss", {})

    print("=" * 80)
    print("Experiment")
    print(f"  config: {config_path}")
    print(f"  output_dir: {output_dir}")
    print(f"  seed: {config.get('seed', 42)}")
    print(f"  device: {device}")
    if device.type == "cuda":
        print(f"  cuda: {torch.cuda.get_device_name(device)}")
    print("Data")
    print(
        f"  root: {data_cfg.get('root')} "
        f"split={data_cfg.get('split', [0.75, 0.15, 0.10])} "
        f"crop_size={data_cfg.get('crop_size', 256)}"
    )
    print(f"  batches: train={len(train_loader)} val={len(val_loader)} test={len(test_loader)}")
    print("Model")
    print(f"  name: {model_cfg.get('name')} args={model_cfg.get('args', {})}")
    print(f"  params: total={total_params:,} trainable={trainable_params:,}")
    print("Optimization")
    print(f"  loss: {loss_cfg.get('name')} args={loss_cfg.get('args', {})}")
    print(f"  optimizer: {optimizer_cfg.get('name', 'adamw')} args={optimizer_cfg.get('args', {})}")
    print(f"  scheduler: {scheduler_cfg}")
    print(
        f"  epochs={train_cfg.get('epochs', 100)} batch_size={train_cfg.get('batch_size', 4)} "
        f"amp={train_cfg.get('amp', False)} grad_clip_norm={train_cfg.get('grad_clip_norm')}"
    )
    print("=" * 80)


def build_optimizer(model: torch.nn.Module, config: dict[str, Any]) -> torch.optim.Optimizer:
    name = config.get("name", "adamw").lower()
    args = config.get("args", {})
    if name == "adam":
        return torch.optim.Adam(model.parameters(), **args)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), **args)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), **args)
    raise KeyError(f"Unknown optimizer: {name}")


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict[str, Any] | None):
    if not config:
        return None
    name = config.get("name", "").lower()
    args = config.get("args", {})
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, **args)
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, **args)
    raise KeyError(f"Unknown scheduler: {name}")


def build_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    if hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "GradScaler"):
        return torch.cuda.amp.GradScaler(enabled=enabled)
    return None


def make_loaders(config: dict[str, Any]) -> tuple[DataLoader, DataLoader, DataLoader]:
    data_cfg = config["data"]
    train_ds, val_ds, test_ds = split_dataset(
        data_cfg["root"],
        ratios=tuple(data_cfg.get("split", [0.75, 0.15, 0.10])),
        seed=int(config.get("seed", 42)),
        lq_dir=data_cfg.get("lq_dir", "lq"),
        hq_dir=data_cfg.get("hq_dir", "hq"),
        crop_size=int(data_cfg.get("crop_size", 256)),
        augment=bool(data_cfg.get("augment", False)),
    )

    train_cfg = config.get("train", {})
    num_workers = int(data_cfg.get("num_workers", 0))
    pin_memory = bool(data_cfg.get("pin_memory", True))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(train_cfg.get("batch_size", 4)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, val_loader, test_loader


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, float],
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "metrics": metrics,
            "config": config,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an image restoration experiment.")
    parser.add_argument("--config", default="configs/derain_dgunet.json", help="Path to a JSON experiment config.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint to resume from.")
    args = parser.parse_args()

    config = load_config(args.config)
    seed_everything(int(config.get("seed", 42)))

    device_name = config.get("device", "auto")
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else device_name)
    if device_name == "auto" and device.type != "cuda":
        device = torch.device("cpu")

    output_dir = Path(config.get("output_dir", "runs/default"))
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "config.json")

    train_loader, val_loader, test_loader = make_loaders(config)
    model = build_model(config["model"]).to(device)
    criterion = build_loss(config["loss"])
    optimizer = build_optimizer(model, config.get("optimizer", {}))
    scheduler = build_scheduler(optimizer, config.get("scheduler"))
    log_path = output_dir / "train_log.jsonl"
    print_experiment_summary(args.config, config, output_dir, device, model, train_loader, val_loader, test_loader)

    start_epoch = 1
    best_psnr = float("-inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_psnr = float(checkpoint.get("metrics", {}).get("psnr", best_psnr))
        print(f"Resumed from {args.resume} at epoch={start_epoch} best_psnr={best_psnr:.4f}")

    train_cfg = config.get("train", {})
    epochs = int(train_cfg.get("epochs", 100))
    amp = bool(train_cfg.get("amp", False))
    scaler = build_grad_scaler(enabled=amp and device.type == "cuda")
    pad_multiple = int(train_cfg.get("pad_multiple", 8))
    run_start = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.perf_counter()
        lr = current_lr(optimizer)
        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            epoch,
            scaler=scaler,
            amp=amp,
            grad_clip_norm=train_cfg.get("grad_clip_norm"),
            log_interval=int(train_cfg.get("log_interval", 20)),
            pad_multiple=pad_multiple,
        )
        val_metrics = evaluate(model, val_loader, criterion, device, pad_multiple=pad_multiple)
        if scheduler is not None:
            scheduler.step()

        epoch_seconds = time.perf_counter() - epoch_start
        improved = val_metrics["psnr"] > best_psnr
        if improved:
            best_psnr = val_metrics["psnr"]

        print(
            f"epoch={epoch}/{epochs} lr={lr:.6e} train_loss={train_metrics['loss']:.6f} "
            f"val_loss={val_metrics['loss']:.6f} val_psnr={val_metrics['psnr']:.4f} "
            f"val_ssim={val_metrics['ssim']:.4f} best_psnr={best_psnr:.4f} "
            f"time={format_seconds(epoch_seconds)}"
        )

        save_checkpoint(output_dir / "last.pt", model, optimizer, epoch, val_metrics, config)
        if improved:
            save_checkpoint(output_dir / "best.pt", model, optimizer, epoch, val_metrics, config)
            print(f"saved_best epoch={epoch} path={output_dir / 'best.pt'} psnr={best_psnr:.4f}")

        append_jsonl(
            log_path,
            {
                "phase": "val",
                "epoch": epoch,
                "lr": lr,
                "train": train_metrics,
                "val": val_metrics,
                "best_psnr": best_psnr,
                "improved": improved,
                "epoch_seconds": epoch_seconds,
                "elapsed_seconds": time.perf_counter() - run_start,
            },
        )

    checkpoint = torch.load(output_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    test_metrics = evaluate(model, test_loader, criterion, device, pad_multiple=pad_multiple)
    save_config({"test": test_metrics}, output_dir / "test_metrics.json")
    append_jsonl(
        log_path,
        {
            "phase": "test",
            "checkpoint": str(output_dir / "best.pt"),
            "test": test_metrics,
            "elapsed_seconds": time.perf_counter() - run_start,
        },
    )
    print(
        f"test_loss={test_metrics['loss']:.6f} test_psnr={test_metrics['psnr']:.4f} "
        f"test_ssim={test_metrics['ssim']:.4f} total_time={format_seconds(time.perf_counter() - run_start)}"
    )


if __name__ == "__main__":
    main()
