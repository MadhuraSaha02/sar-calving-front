"""Full-image inference and calving front extraction."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy import ndimage

from .data import GLACIER, OCEAN


@torch.no_grad()
def predict_zones(
    model: torch.nn.Module,
    image: np.ndarray,
    tile: int = 512,
    overlap: int = 128,
    device: str | torch.device = "cpu",
    batch_size: int = 4,
) -> np.ndarray:
    """Predict class probabilities for a whole image with overlapping tiles.

    Overlapping tiles are averaged with a smooth weight window.
    That removes the seams that plain tiling leaves at tile borders.

    Returns an array of shape (num_classes, H, W).
    """
    model.eval()
    h, w = image.shape
    step = tile - overlap
    hp = tile if h <= tile else math.ceil((h - tile) / step) * step + tile
    wp = tile if w <= tile else math.ceil((w - tile) / step) * step + tile
    padded = np.pad(image, ((0, hp - h), (0, wp - w)), mode="reflect" if min(h, w) > 1 else "constant")

    weight = _window(tile)
    coords = [(y, x) for y in range(0, hp - tile + 1, step) for x in range(0, wp - tile + 1, step)]

    probs = None
    norm = np.zeros((hp, wp), dtype=np.float32)
    for i in range(0, len(coords), batch_size):
        batch_coords = coords[i : i + batch_size]
        batch = np.stack([padded[y : y + tile, x : x + tile] for y, x in batch_coords])[:, None]
        out = model(torch.from_numpy(batch).float().to(device)).softmax(1).cpu().numpy()
        if probs is None:
            probs = np.zeros((out.shape[1], hp, wp), dtype=np.float32)
        for (y, x), p in zip(batch_coords, out):
            probs[:, y : y + tile, x : x + tile] += p * weight
            norm[y : y + tile, x : x + tile] += weight

    probs /= np.maximum(norm, 1e-6)
    return probs[:, :h, :w]


def _window(size: int) -> np.ndarray:
    """2D weight window: highest in the tile centre, small but non-zero at edges."""
    ramp = np.hanning(size) + 1e-3
    return np.outer(ramp, ramp).astype(np.float32)


def upsample_classes(classes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour upsampling of a class map to the original image size."""
    zy, zx = shape[0] / classes.shape[0], shape[1] / classes.shape[1]
    up = ndimage.zoom(classes, (zy, zx), order=0)
    # zoom can be off by one pixel; crop or edge-pad to the exact shape
    up = up[: shape[0], : shape[1]]
    pad = ((0, shape[0] - up.shape[0]), (0, shape[1] - up.shape[1]))
    return np.pad(up, pad, mode="edge")


def extract_front(
    classes: np.ndarray,
    min_length_px: int = 10,
    bbox: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Extract the calving front as the glacier pixels that touch the ocean.

    Args:
        classes: class map (0 no info, 1 rock, 2 glacier, 3 ocean).
        min_length_px: remove front fragments with fewer pixels than this.
        bbox: optional (x_min, y_min, x_max, y_max) to keep only the
            dynamic front. CaFFe ships such boxes to exclude static fronts.

    Returns:
        Boolean front mask with the same shape as ``classes``.
    """
    glacier = classes == GLACIER
    ocean = classes == OCEAN
    # 4-connected neighbourhood: a glacier pixel with an ocean pixel directly next to it
    ocean_nb = ndimage.binary_dilation(ocean, structure=ndimage.generate_binary_structure(2, 1))
    front = glacier & ocean_nb

    if min_length_px > 1 and front.any():
        front = remove_small_fragments(front, min_length_px)

    if bbox is not None:
        x0, y0, x1, y1 = bbox
        mask = np.zeros_like(front)
        mask[max(0, y0) : y1 + 1, max(0, x0) : x1 + 1] = True
        front &= mask
    return front


def remove_small_fragments(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Drop 8-connected components with fewer than ``min_size`` pixels."""
    labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labels]
