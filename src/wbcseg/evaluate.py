"""Evaluation of a trained checkpoint on labelled images: metrics, confusion matrix and example predictions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .classes import class_names
from .data import Pair, SegmentationDataset, denormalize, resolve_normalization
from .engine import predict_labels
from .metrics import ConfusionMatrix, Scores
from .model import load_model
from .plots import plot_confusion, plot_predictions


def evaluate_pairs(
    config: dict,
    checkpoint: str | Path,
    pairs: list[Pair],
    output_dir: str | Path,
    normalization: str | None = None,
    batch_size: int | None = None,
    num_samples: int = 5,
    indices: list[int] | None = None,
    seed: int = 0,
) -> Scores:
    """Score `checkpoint` on `pairs` and write metrics.json, metrics.md, confusion_matrix.png, predictions.png.

    `normalization` defaults to the training setting in the config. `indices` picks the samples
    shown in predictions.png; otherwise `num_samples` are drawn at random with `seed`.
    """
    data_cfg, model_cfg = config["data"], config["model"]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = class_names(model_cfg["num_classes"])
    norm_name = normalization or data_cfg["normalization"]
    norm = resolve_normalization(norm_name, model_cfg["backbone"])

    dataset = SegmentationDataset(pairs, tuple(data_cfg["image_size"]), norm)
    loader = DataLoader(dataset, batch_size=batch_size or config["train"]["batch_size"], shuffle=False,
                        num_workers=data_cfg.get("num_workers", 4) if device.type == "cuda" else 0,
                        pin_memory=device.type == "cuda")
    if indices is None:
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(dataset), size=min(num_samples, len(dataset)), replace=False).tolist()
    out_of_range = [i for i in indices if not 0 <= i < len(dataset)]
    if out_of_range:
        raise ValueError(f"Sample indices {out_of_range} are outside 0..{len(dataset) - 1}")
    model = load_model(config, checkpoint, device)

    confusion = ConfusionMatrix(model_cfg["num_classes"], device)
    for images, masks in tqdm(loader, desc="Evaluating", leave=False):
        confusion.update(predict_labels(model, images.to(device)), masks.to(device))
    scores = confusion.compute()

    report = scores.to_dict(names)
    report.update({"checkpoint": str(checkpoint), "backbone": model_cfg["backbone"], "images": len(dataset),
                   "normalization": norm_name, "normalization_mean_std": [list(norm[0]), list(norm[1])]})
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(out / "metrics.md", "w", encoding="utf-8") as f:
        f.write(f"Evaluated {len(dataset)} images with `{Path(checkpoint).name}` "
                f"(backbone: {model_cfg['backbone']}, normalization: {norm_name}).\n\n")
        f.write(scores.to_markdown(names))
    plot_confusion(scores.matrix, names, out / "confusion_matrix.png")

    if indices:
        samples = []
        for index in indices:
            image, mask = dataset[index]
            pred = predict_labels(model, image.unsqueeze(0).to(device))[0].cpu().numpy()
            samples.append((denormalize(image, norm), mask.numpy(), pred, f"#{index} {Path(pairs[index][0]).name}"))
        plot_predictions(samples, names, out / "predictions.png")

    print(scores.to_markdown(names))
    print(f"Results written to {out}")
    return scores
