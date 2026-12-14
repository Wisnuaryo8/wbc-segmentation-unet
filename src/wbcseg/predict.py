"""Inference on unlabelled images: writes a label mask and a colored overlay per image."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm.auto import tqdm

from .data import IMAGE_EXTENSIONS, preprocess, read_rgb, resolve_normalization
from .engine import predict_labels
from .model import load_model
from .plots import colorize


def predict_folder(
    config: dict,
    checkpoint: str | Path,
    input_dir: str | Path,
    output_dir: str | Path,
    normalization: str | None = None,
    alpha: float = 0.45,
) -> int:
    """For each image writes `<name>_mask.png` (pixel value = class id, original size) and
    `<name>_overlay.png` (classes colored over the image). Returns the number of images processed."""
    data_cfg = config["data"]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = resolve_normalization(normalization or data_cfg["normalization"], config["model"]["backbone"])
    size = tuple(data_cfg["image_size"])
    model = load_model(config, checkpoint, device)

    names = sorted(n for n in os.listdir(input_dir) if n.lower().endswith(IMAGE_EXTENSIONS))
    for name in tqdm(names, desc="Predicting"):
        image = read_rgb(os.path.join(input_dir, name))
        height, width = image.shape[:2]
        labels = predict_labels(model, preprocess(image, size, norm).unsqueeze(0).to(device))[0].cpu().numpy()
        labels = cv2.resize(labels.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)

        stem = os.path.splitext(name)[0]
        cv2.imwrite(str(out / f"{stem}_mask.png"), labels)
        color = colorize(labels)
        overlay = image.copy()
        cells = labels > 0
        overlay[cells] = (image[cells] * (1 - alpha) + color[cells] * alpha).astype(np.uint8)
        cv2.imwrite(str(out / f"{stem}_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    print(f"{len(names)} images written to {out}")
    return len(names)
