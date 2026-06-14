from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import split_dataset
from engine import evaluate
from losses import build_loss
from models import build_model
from utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained restoration checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to a checkpoint produced by train.py.")
    parser.add_argument("--config", default=None, help="Optional config override. Defaults to config saved in checkpoint.")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = load_config(args.config) if args.config else checkpoint["config"]
    device_cfg = config.get("device", "auto")
    device = torch.device("cuda" if device_cfg == "auto" and torch.cuda.is_available() else device_cfg)
    if device_cfg == "auto" and device.type != "cuda":
        device = torch.device("cpu")

    data_cfg = config["data"]
    _, val_ds, test_ds = split_dataset(
        data_cfg["root"],
        ratios=tuple(data_cfg.get("split", [0.75, 0.15, 0.10])),
        seed=int(config.get("seed", 42)),
        lq_dir=data_cfg.get("lq_dir", "lq"),
        hq_dir=data_cfg.get("hq_dir", "hq"),
        crop_size=int(data_cfg.get("crop_size", 256)),
        augment=bool(data_cfg.get("augment", False)),
    )
    dataset = val_ds if args.split == "val" else test_ds
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=int(data_cfg.get("num_workers", 0)))

    model = build_model(config["model"]).to(device)
    model.load_state_dict(checkpoint["model"])
    criterion = build_loss(config["loss"])
    pad_multiple = int(config.get("train", {}).get("pad_multiple", 8))
    metrics = evaluate(model, loader, criterion, device, pad_multiple=pad_multiple)
    ckpt_name = Path(args.checkpoint).name
    print(f"{ckpt_name} {args.split}_loss={metrics['loss']:.6f} {args.split}_psnr={metrics['psnr']:.4f} {args.split}_ssim={metrics['ssim']:.4f}")


if __name__ == "__main__":
    main()
