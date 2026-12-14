"""Training: split the data, train with validation, keep the best model, then score it on the test split."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .backbones import DEEPEST_STRIDE, nearest_valid_size, require_listed
from .classes import class_names
from .config import save_config
from .data import SegmentationDataset, find_pairs, resolve_normalization, save_split, split_pairs
from .engine import run_epoch
from .evaluate import evaluate_pairs
from .losses import ComboLoss
from .model import build_model, save_weights
from .plots import plot_history


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(dataset: SegmentationDataset, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def train(config: dict) -> Path:
    data_cfg, model_cfg, train_cfg = config["data"], config["model"], config["train"]

    # Checked before anything is written: backbone, image size and data.
    model_cfg["backbone"] = require_listed(model_cfg["backbone"])
    height, width = data_cfg["image_size"]
    if height % DEEPEST_STRIDE or width % DEEPEST_STRIDE:
        h, w = nearest_valid_size((height, width))
        raise ValueError(f"data.image_size {height}x{width} must be multiples of {DEEPEST_STRIDE}, e.g. {h}x{w}")
    norm_stats = resolve_normalization(data_cfg["normalization"], model_cfg["backbone"])
    pairs, missing = find_pairs(data_cfg["image_dir"], data_cfg["mask_dir"], data_cfg.get("mask_suffix", "_mask.png"))
    if not pairs:
        raise RuntimeError("No image/mask pairs found. Check data.image_dir, data.mask_dir and data.mask_suffix.")
    if missing:
        print(f"Warning: {len(missing)} images have no mask and are skipped (first: {missing[0]})")

    folder_name = model_cfg["backbone"].removeprefix("hf-hub:").replace("/", "_")
    out = Path(str(config["output_dir"]).format(backbone=folder_name))
    config["output_dir"] = str(out)
    (out / "splits").mkdir(parents=True, exist_ok=True)
    save_config(config, out / "config.yaml")
    set_seed(train_cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = class_names(model_cfg["num_classes"])

    splits = split_pairs(pairs, data_cfg["val_fraction"], data_cfg["test_fraction"], data_cfg["split_seed"])
    for name, items in splits.items():
        save_split(items, out / "splits" / f"{name}.txt")
    print(f"{len(pairs)} pairs -> train {len(splits['train'])}, val {len(splits['val'])}, test {len(splits['test'])}")

    size, norm = tuple(data_cfg["image_size"]), norm_stats
    workers = data_cfg.get("num_workers", 4) if device.type == "cuda" else 0
    train_loader = make_loader(SegmentationDataset(splits["train"], size, norm), train_cfg["batch_size"], workers, True)
    val_loader = make_loader(SegmentationDataset(splits["val"], size, norm), train_cfg["batch_size"], workers, False)

    # Model and optimization
    model = build_model(model_cfg["backbone"], model_cfg["num_classes"], model_cfg.get("in_channels", 3),
                        pretrained=model_cfg.get("pretrained", True), backbone_kwargs=model_cfg.get("backbone_kwargs"),
                        image_size=data_cfg["image_size"])
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
        model = nn.DataParallel(model)
    model.to(device)
    criterion = ComboLoss(train_cfg["dice_weight"], train_cfg["ce_weight"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["learning_rate"],
                                  weight_decay=train_cfg.get("weight_decay", 0.01))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"],
                                                           eta_min=train_cfg["min_learning_rate"])
    scaler = torch.amp.GradScaler(device.type, enabled=bool(train_cfg.get("amp")) and device.type == "cuda")
    print(f"Model: U-Net + {model_cfg['backbone']}, {model_cfg['num_classes']} classes, device: {device}")

    # Loop
    history: dict[str, list] = {k: [] for k in (
        "learning_rate", "train_loss", "val_loss", "train_iou", "val_iou", "train_dice", "val_dice",
        "train_dice_per_class", "val_dice_per_class", "val_iou_per_class")}
    best_dice, best_epoch = -1.0, 0
    best_path = out / "best_model.pth"
    epochs = train_cfg["epochs"]

    for epoch in range(1, epochs + 1):
        start = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_scores = run_epoch(model, train_loader, criterion, device, model_cfg["num_classes"],
                                             optimizer, scaler, desc=f"Epoch {epoch} train")
        scheduler.step()
        val_loss, val_scores = run_epoch(model, val_loader, criterion, device, model_cfg["num_classes"],
                                         desc=f"Epoch {epoch} val")

        for key, value in (
            ("learning_rate", lr), ("train_loss", train_loss), ("val_loss", val_loss),
            ("train_iou", train_scores.mean_iou), ("val_iou", val_scores.mean_iou),
            ("train_dice", train_scores.mean_dice), ("val_dice", val_scores.mean_dice),
            ("train_dice_per_class", train_scores.dice.tolist()),
            ("val_dice_per_class", val_scores.dice.tolist()),
            ("val_iou_per_class", val_scores.iou.tolist()),
        ):
            history[key].append(value)

        improved = val_scores.mean_dice > best_dice
        if improved:
            best_dice, best_epoch = val_scores.mean_dice, epoch
            save_weights(model, best_path)
        print(f"Epoch {epoch:>3}/{epochs} | {time.time() - start:5.0f}s | lr {lr:.1e} | "
              f"loss {train_loss:.4f}/{val_loss:.4f} | dice {train_scores.mean_dice:.4f}/{val_scores.mean_dice:.4f}"
              f"{' | best, saved' if improved else ''}", flush=True)
        with open(out / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f)

    print(f"Best validation Dice {best_dice:.4f} at epoch {best_epoch}. Weights: {best_path}")
    plot_history(history, names, out / "training_curves.png")

    # Test split, scored with the best weights
    if splits["test"]:
        print("Scoring the best model on the test split")
        evaluate_pairs(config, best_path, splits["test"], out / "test")
    return out
