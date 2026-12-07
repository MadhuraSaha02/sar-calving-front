"""Data loading for the CaFFe benchmark.

CaFFe layout (Gourmelon et al., 2022, ESSD):

    data_raw/
        sar_images/{train,test}/<stem>.png
        zones/{train,test}/<stem>_zones.png
        fronts/{train,test}/<stem>_front.png

File stems start with ``<glacier>_<date>_<satellite>_<resolution m>_...``.
Zone labels use grey values 0 (no information), 64 (rock),
127 (glacier) and 254 (ocean incl. ice melange).
Run ``scripts/inspect_dataset.py`` to confirm this on your copy.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# Grey values in the zone PNGs -> class index used for training.
ZONE_GREY_VALUES = np.array([0, 64, 127, 254], dtype=np.int16)
CLASS_NAMES = ["no_info", "rock", "glacier", "ocean"]
GLACIER, OCEAN = 2, 3


@dataclass
class Sample:
    image: Path
    zones: Path | None
    front: Path | None
    glacier: str
    date: str
    satellite: str
    resolution: float  # metres per pixel at original size

    @property
    def stem(self) -> str:
        return self.image.stem


def parse_metadata(stem: str) -> dict:
    """Parse glacier, date, satellite and pixel size from a CaFFe file stem."""
    parts = stem.split("_")
    if len(parts) < 4:
        raise ValueError(f"Unexpected CaFFe file name: {stem}")
    try:
        resolution = float(parts[3])
    except ValueError as err:
        raise ValueError(f"Cannot read resolution from '{stem}'") from err
    return {"glacier": parts[0], "date": parts[1], "satellite": parts[2], "resolution": resolution}


def find_samples(
    root: str | Path,
    split: str,
    image_dir: str = "sar_images",
    zone_dir: str = "zones",
    front_dir: str = "fronts",
    zone_suffix: str = "_zones",
    front_suffix: str = "_front",
) -> list[Sample]:
    """List all images of a split together with their label files."""
    root = Path(root)
    img_folder = root / image_dir / split
    if not img_folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {img_folder}")

    samples = []
    for img in sorted(img_folder.glob("*.png")):
        zones = root / zone_dir / split / f"{img.stem}{zone_suffix}.png"
        front = root / front_dir / split / f"{img.stem}{front_suffix}.png"
        meta = parse_metadata(img.stem)
        samples.append(
            Sample(
                image=img,
                zones=zones if zones.exists() else None,
                front=front if front.exists() else None,
                **meta,
            )
        )
    if not samples:
        raise FileNotFoundError(f"No PNG images in {img_folder}")
    return samples


def train_val_split(samples: list[Sample], val_fraction: float, by_glacier: bool, seed: int):
    """Split samples into train and validation sets.

    ``by_glacier=True`` keeps whole glaciers out of training. That mimics the
    out-of-sample test set and gives a more honest validation score.
    """
    rng = random.Random(seed)
    if by_glacier:
        glaciers = sorted({s.glacier for s in samples})
        rng.shuffle(glaciers)
        n_val = max(1, round(len(glaciers) * val_fraction))
        val_glaciers = set(glaciers[:n_val])
        train = [s for s in samples if s.glacier not in val_glaciers]
        val = [s for s in samples if s.glacier in val_glaciers]
    else:
        shuffled = samples[:]
        rng.shuffle(shuffled)
        n_val = max(1, round(len(shuffled) * val_fraction))
        val, train = shuffled[:n_val], shuffled[n_val:]
    return train, val


def load_image(path: Path, downsample: int = 1) -> np.ndarray:
    """Load a SAR PNG as float32 in [0, 1], optionally downsampled by block averaging."""
    img = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    if downsample > 1:
        h, w = (img.shape[0] // downsample) * downsample, (img.shape[1] // downsample) * downsample
        img = img[:h, :w].reshape(h // downsample, downsample, w // downsample, downsample).mean(axis=(1, 3))
    return img


def zones_to_classes(grey: np.ndarray) -> np.ndarray:
    """Map zone grey values to class indices 0..3 (nearest grey value)."""
    grey = grey.astype(np.int16)
    idx = np.abs(grey[..., None] - ZONE_GREY_VALUES[None, None, :]).argmin(axis=-1)
    return idx.astype(np.int64)


def classes_to_zones(classes: np.ndarray) -> np.ndarray:
    """Map class indices back to CaFFe grey values for saving."""
    return ZONE_GREY_VALUES[classes].astype(np.uint8)


def load_zones(path: Path, downsample: int = 1) -> np.ndarray:
    grey = np.asarray(Image.open(path).convert("L"))
    if downsample > 1:
        h, w = (grey.shape[0] // downsample) * downsample, (grey.shape[1] // downsample) * downsample
        grey = grey[:h:downsample, :w:downsample]  # nearest neighbour keeps labels crisp
    return zones_to_classes(grey)


def load_front(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


class ZonePatchDataset(Dataset):
    """Random patches of SAR images and zone labels for training.

    Images are cached in memory after the first load. CaFFe is small
    enough (681 images) for this at downsample >= 2.
    """

    def __init__(
        self,
        samples: list[Sample],
        patch_size: int = 256,
        patches_per_image: int = 8,
        downsample: int = 1,
        augment: bool = True,
    ):
        self.samples = [s for s in samples if s.zones is not None]
        if not self.samples:
            raise ValueError("No samples with zone labels were given.")
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.downsample = downsample
        self.augment = augment
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.samples) * self.patches_per_image

    def _get(self, i: int):
        if i not in self._cache:
            s = self.samples[i]
            img = load_image(s.image, self.downsample)
            zones = load_zones(s.zones, self.downsample)
            h, w = min(img.shape[0], zones.shape[0]), min(img.shape[1], zones.shape[1])
            self._cache[i] = (img[:h, :w], zones[:h, :w])
        return self._cache[i]

    def __getitem__(self, idx: int):
        img, zones = self._get(idx // self.patches_per_image)
        img, zones = _pad_to(img, zones, self.patch_size)
        p = self.patch_size
        y = np.random.randint(0, img.shape[0] - p + 1)
        x = np.random.randint(0, img.shape[1] - p + 1)
        img_p, z_p = img[y : y + p, x : x + p], zones[y : y + p, x : x + p]

        if self.augment:
            img_p, z_p = _augment(img_p, z_p)

        img_t = torch.from_numpy(np.ascontiguousarray(img_p))[None]  # (1, H, W)
        z_t = torch.from_numpy(np.ascontiguousarray(z_p))
        return img_t, z_t


def _pad_to(img: np.ndarray, zones: np.ndarray, size: int):
    """Pad small images with 'no information' so a full patch fits."""
    ph, pw = max(0, size - img.shape[0]), max(0, size - img.shape[1])
    if ph or pw:
        img = np.pad(img, ((0, ph), (0, pw)), mode="constant")
        zones = np.pad(zones, ((0, ph), (0, pw)), mode="constant")  # class 0 = no info
    return img, zones


def _augment(img: np.ndarray, zones: np.ndarray):
    """Flips, 90-degree rotations and a mild brightness/contrast jitter."""
    if np.random.rand() < 0.5:
        img, zones = img[:, ::-1], zones[:, ::-1]
    if np.random.rand() < 0.5:
        img, zones = img[::-1], zones[::-1]
    k = np.random.randint(4)
    img, zones = np.rot90(img, k), np.rot90(zones, k)
    if np.random.rand() < 0.5:
        gain = np.random.uniform(0.8, 1.2)
        bias = np.random.uniform(-0.1, 0.1)
        img = np.clip(img * gain + bias, 0.0, 1.0).astype(np.float32)
    return img, zones
