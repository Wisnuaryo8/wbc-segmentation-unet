"""Image/mask pairing, train/val/test split and the PyTorch dataset."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")

# Per-channel mean and std applied after scaling pixels to [0, 1].
# "xception" is what smp.encoders.get_preprocessing_fn("xception") returns; the thesis model was
# trained with it. "imagenet" is what the original test notebook used.
NORMALIZATION = {
    "xception": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}
# "backbone" means: the mean/std the chosen backbone was pretrained with (see resolve_normalization).
NORMALIZATION_CHOICES = (*NORMALIZATION, "backbone")

Pair = tuple[str, str]
Stats = tuple[tuple[float, ...], tuple[float, ...]]


def resolve_normalization(name: str, backbone: str) -> Stats:
    """Turn a normalization name from the config into (mean, std)."""
    if name == "backbone":
        from .backbones import backbone_stats

        return backbone_stats(backbone)
    if name not in NORMALIZATION:
        raise ValueError(f"Unknown normalization {name!r}; choose from {list(NORMALIZATION_CHOICES)}")
    return NORMALIZATION[name]


def find_pairs(
    image_dir: str | Path,
    mask_dir: str | Path,
    mask_suffix: str = "_mask.png",
    extensions: tuple[str, ...] = IMAGE_EXTENSIONS,
) -> tuple[list[Pair], list[str]]:
    """Return (image, mask) pairs sorted by image file name, plus images that have no mask.

    Sorting by the plain file name keeps the order identical to the thesis notebook, which in
    turn keeps the seeded split identical.
    """
    image_dir, mask_dir = str(image_dir), str(mask_dir)
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Image folder not found: {image_dir}")
    if not os.path.isdir(mask_dir):
        raise FileNotFoundError(f"Mask folder not found: {mask_dir}")

    pairs: list[Pair] = []
    missing: list[str] = []
    for name in sorted(os.listdir(image_dir)):
        if not name.lower().endswith(extensions):
            continue
        mask_path = os.path.join(mask_dir, os.path.splitext(name)[0] + mask_suffix)
        if os.path.exists(mask_path):
            pairs.append((os.path.join(image_dir, name), mask_path))
        else:
            missing.append(name)
    return pairs, missing


def split_pairs(
    pairs: list[Pair], val_fraction: float, test_fraction: float, seed: int
) -> dict[str, list[Pair]]:
    """Split into train/val/test the same way as the thesis notebook.

    The test set is taken first, then validation is taken from what remains, with its fraction
    rescaled so it is `val_fraction` of the whole dataset (0.10 / 0.90 for an 80:10:10 split).
    """
    if not 0 <= val_fraction < 1 or not 0 <= test_fraction < 1 or val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction and test_fraction must be in [0, 1) and sum to less than 1")

    if test_fraction > 0:
        train_val, test = train_test_split(pairs, test_size=test_fraction, random_state=seed)
    else:
        train_val, test = list(pairs), []

    val_share = val_fraction / (1 - test_fraction)
    if val_share > 0:
        train, val = train_test_split(train_val, test_size=val_share, random_state=seed)
    else:
        train, val = list(train_val), []
    return {"train": list(train), "val": list(val), "test": list(test)}


def save_split(pairs: list[Pair], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for image, mask in pairs:
            f.write(f"{image}\t{mask}\n")


def load_split(path: str | Path) -> list[Pair]:
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                image, mask = line.split("\t")
                pairs.append((image, mask))
    return pairs


def read_rgb(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_mask(path: str) -> np.ndarray:
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Could not read mask: {path}")
    return mask


def normalize(image: np.ndarray, normalization: str | Stats) -> np.ndarray:
    """uint8 HxWx3 RGB -> float32 HxWx3, scaled to [0, 1] then standardized."""
    mean, std = _stats(normalization)
    return ((image.astype(np.float32) / 255.0 - mean) / std).astype(np.float32)


def denormalize(image: torch.Tensor | np.ndarray, normalization: str | Stats) -> np.ndarray:
    """Undo `normalize` for display. Accepts CxHxW tensors or HxWxC arrays; returns HxWx3 in [0, 1]."""
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    if image.ndim == 3 and image.shape[0] == 3:
        image = image.transpose(1, 2, 0)
    mean, std = _stats(normalization)
    return np.clip(image * std + mean, 0.0, 1.0)


def preprocess(image: np.ndarray, image_size: tuple[int, int], normalization: str | Stats) -> torch.Tensor:
    """RGB uint8 image of any size -> normalized 3xHxW float tensor for the model."""
    height, width = image_size
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(normalize(image, normalization)).permute(2, 0, 1).contiguous()


def _stats(normalization: str | Stats) -> tuple[np.ndarray, np.ndarray]:
    """`normalization` is a name from NORMALIZATION or a (mean, std) pair."""
    if isinstance(normalization, str):
        if normalization not in NORMALIZATION:
            raise ValueError(
                f"Unknown normalization {normalization!r}; choose from {list(NORMALIZATION)} "
                "(resolve 'backbone' with resolve_normalization first)"
            )
        normalization = NORMALIZATION[normalization]
    mean, std = normalization
    return np.array(mean, dtype=np.float32), np.array(std, dtype=np.float32)


class SegmentationDataset(Dataset):
    """Resizes each image (bilinear) and mask (nearest) to `image_size` and normalizes the image."""

    def __init__(self, pairs: list[Pair], image_size: tuple[int, int], normalization: str | Stats = "xception"):
        _stats(normalization)
        self.pairs = list(pairs)
        self.image_size = tuple(image_size)
        self.normalization = normalization

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.pairs[index]
        height, width = self.image_size
        image = preprocess(read_rgb(image_path), self.image_size, self.normalization)
        mask = cv2.resize(read_mask(mask_path), (width, height), interpolation=cv2.INTER_NEAREST)
        return image, torch.from_numpy(mask.astype(np.int64))
