"""Rebuild the two README figures from files in this folder.

    python results/make_figures.py

examples.png: four rows of the thesis test notebook's prediction grid
(test_set_predictions.jpg), re-laid out with English labels and a class legend. The pixels are
cropped from that figure, not re-predicted.

training.png: loss and Dice per epoch from training_log.csv (the thesis training run). The dotted
line marks the epoch whose weights were kept.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

from wbcseg.classes import CLASS_COLORS, CLASS_NAMES  # noqa: E402

HERE = Path(__file__).resolve().parent

# Panel boxes in test_set_predictions.jpg (10 samples x [image, ground truth, prediction]).
GRID_COLS = [(6, 391), (408, 793), (810, 1194)]
GRID_ROWS = [(21, 405), (430, 814), (838, 1222), (1247, 1631), (1656, 2040), (2065, 2448),
             (2473, 2857), (2882, 3266), (3290, 3674), (3699, 4083)]
# Samples that together show seven of the eight cell classes (no lymphocyte in this grid).
EXAMPLES = [3, 5, 2, 7]
INSET = 3  # trim the panel border


def examples(out: Path) -> None:
    grid = np.asarray(Image.open(HERE / "test_set_predictions.jpg").convert("RGB"))
    rows = ["Image", "Ground truth", "Prediction"]
    fig, axes = plt.subplots(3, len(EXAMPLES), figsize=(2.6 * len(EXAMPLES), 2.6 * 3 + 0.7))
    for col, sample in enumerate(EXAMPLES):
        y0, y1 = GRID_ROWS[sample]
        for row, (x0, x1) in enumerate(GRID_COLS):
            ax = axes[row, col]
            ax.imshow(grid[y0 + INSET:y1 - INSET, x0 + INSET:x1 - INSET])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if col == 0:
                ax.set_ylabel(rows[row], fontsize=12)

    handles = [Patch(facecolor=np.array(CLASS_COLORS[i]) / 255, edgecolor="0.6", label=CLASS_NAMES[i])
               for i in range(1, len(CLASS_NAMES))]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.075, 1, 1), h_pad=0.4, w_pad=0.4)
    fig.savefig(out, dpi=110, facecolor="white")
    plt.close(fig)


def training(out: Path) -> None:
    import csv

    # Shown at about half size in the README, so the text is set large.
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "legend.fontsize": 13})
    with open(HERE / "training_log.csv", newline="", encoding="utf-8") as f:
        log = list(csv.DictReader(f))
    epoch = np.array([int(r["epoch"]) for r in log])
    col = {k: np.array([float(r[k]) for r in log]) for k in log[0] if k != "epoch"}
    best = int(epoch[np.flatnonzero(col["saved_best"])[-1]])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    ax = axes[0]
    ax.plot(epoch, col["train_loss"], color="0.2", label="Training")
    ax.plot(epoch, col["val_loss"], color="tab:orange", label="Validation")
    ax.set_title("Loss (0.5 Dice + 0.5 cross-entropy)")
    ax.set_yscale("log")

    ax = axes[1]
    ax.plot(epoch, col["train_dice_macro"], color="0.2", label="Training")
    ax.plot(epoch, col["val_dice_macro"], color="tab:orange", label="Validation")
    ax.set_title("Dice, macro average")
    ax.set_ylim(0, 1.01)

    ax = axes[2]
    for i, name in enumerate(CLASS_NAMES):
        rgb = np.array(CLASS_COLORS[i]) / 255
        if name == "Background":
            rgb = (0.55, 0.55, 0.55)
        elif name == "Lymphocyte":
            rgb = (0.8, 0.67, 0.0)  # the mask yellow is unreadable on white
        ax.plot(epoch, col[f"val_dice_{name.lower()}"], color=rgb, linewidth=1.3, label=name)
    ax.set_title("Validation Dice per class")
    ax.set_ylim(0, 1.01)

    for ax in axes:
        ax.axvline(best, color="0.5", linestyle=":", linewidth=1)
        ax.set_xlabel("Epoch")
        ax.set_xlim(1, epoch[-1])
        ax.grid(True, alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False, loc="lower right")
    axes[2].legend(frameon=False, fontsize=11, ncol=2, loc="lower right", handlelength=1.2, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(out, dpi=110, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    examples(HERE / "examples.png")
    training(HERE / "training.png")
    print("wrote", HERE / "examples.png", "and", HERE / "training.png")
