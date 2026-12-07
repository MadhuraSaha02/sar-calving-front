"""Plotting helpers for quick-look figures and training curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy import ndimage  # noqa: E402

ZONE_COLOURS = ListedColormap(["#000000", "#8c6d46", "#bfe3f2", "#1f4e79"])
ZONE_LABELS = ["no info", "rock", "glacier", "ocean"]


def _thicken(mask: np.ndarray, px: int) -> np.ndarray:
    return ndimage.binary_dilation(mask, iterations=px) if px > 0 else mask


def scene_figure(
    image: np.ndarray,
    pred_classes: np.ndarray,
    pred_front: np.ndarray,
    gt_front: np.ndarray | None = None,
    title: str = "",
    out_path: str | Path | None = None,
):
    """Three panels: SAR image, predicted zones, fronts overlaid on SAR."""
    line = max(1, round(max(image.shape) / 400))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("SAR image")

    axes[1].imshow(pred_classes, cmap=ZONE_COLOURS, vmin=0, vmax=3, interpolation="nearest")
    axes[1].set_title("Predicted zones")
    handles = [plt.Rectangle((0, 0), 1, 1, color=ZONE_COLOURS(i)) for i in range(4)]
    axes[1].legend(handles, ZONE_LABELS, loc="lower right", fontsize=8, framealpha=0.8)

    axes[2].imshow(image, cmap="gray")
    overlay = np.zeros((*image.shape, 4))
    if gt_front is not None:
        overlay[_thicken(gt_front, line)] = [0.1, 0.9, 0.2, 1.0]
    overlay[_thicken(pred_front, line)] = [1.0, 0.2, 0.2, 1.0]
    axes[2].imshow(overlay)
    axes[2].set_title("Front: predicted (red)" + (", reference (green)" if gt_front is not None else ""))

    for ax in axes:
        ax.set_axis_off()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_history(history_csv: str | Path, out_path: str | Path) -> None:
    """Training loss, validation mIoU and validation MDE per epoch."""
    import csv

    with open(history_csv) as f:
        rows = list(csv.DictReader(f))
    ep = [int(r["epoch"]) for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    axes[0].plot(ep, [float(r["train_loss"]) for r in rows])
    axes[0].set_title("Training loss")
    axes[1].plot(ep, [float(r["val_miou"]) for r in rows])
    axes[1].set_title("Validation mIoU")
    axes[2].plot(ep, [float(r["val_mde_m"]) for r in rows])
    axes[2].set_title("Validation MDE (m)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
