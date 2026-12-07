"""Generate a small synthetic dataset with the same layout as CaFFe.

The scenes are simple: a fjord with rock walls, a glacier tongue and
open ocean with some ice melange, plus multiplicative SAR-like speckle.
They are only meant for testing the pipeline end to end. They are not
a substitute for real data.

Example:
    python scripts/make_synthetic_data.py --out data/synthetic --n-train 40 --n-test 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

GREY = {"no_info": 0, "rock": 64, "glacier": 127, "ocean": 254}


def smooth_noise(rng, n: int, scale: float, amplitude: float) -> np.ndarray:
    """1D smooth random curve, used for wavy rock walls and fronts."""
    raw = rng.normal(size=n)
    return ndimage.gaussian_filter1d(raw, scale) * amplitude * np.sqrt(scale)


def make_scene(rng: np.random.Generator, h: int, w: int):
    yy, xx = np.mgrid[0:h, 0:w]

    # fjord walls: rock above `top` and below `bottom`
    top = h * rng.uniform(0.15, 0.3) + smooth_noise(rng, w, 15, 4)
    bottom = h * rng.uniform(0.7, 0.85) + smooth_noise(rng, w, 15, 4)
    rock = (yy < top[None, :]) | (yy > bottom[None, :])

    # calving front: x position varies along y
    front_x = w * rng.uniform(0.35, 0.65) + smooth_noise(rng, h, 8, 6)
    glacier = (~rock) & (xx < front_x[:, None])
    ocean = (~rock) & ~glacier

    labels = np.full((h, w), GREY["ocean"], dtype=np.uint8)
    labels[rock] = GREY["rock"]
    labels[glacier] = GREY["glacier"]

    # no-information wedge in one corner (like a swath edge)
    if rng.random() < 0.5:
        edge = (xx / w + yy / h) > rng.uniform(1.6, 1.85)
        labels[edge] = GREY["no_info"]

    # backscatter per zone, with texture
    texture = ndimage.gaussian_filter(rng.normal(size=(h, w)), 3)
    sigma0 = np.where(rock, 0.55 + 0.15 * texture, 0.0)
    sigma0 = np.where(glacier, 0.42 + 0.06 * texture + 0.05 * np.sin(xx / rng.uniform(4, 9)), sigma0)

    # ocean: dark, with wind streaks and bright ice melange near the front
    wind = ndimage.gaussian_filter(rng.normal(size=(h, w)), (2, 12))
    dist_front = np.abs(xx - front_x[:, None])
    melange = (rng.random((h, w)) < np.exp(-dist_front / rng.uniform(8, 25))) & ocean
    sigma0 = np.where(ocean, 0.12 + 0.05 * wind, sigma0)
    sigma0 = np.where(melange, 0.5, sigma0)

    # multiplicative gamma speckle (3 looks)
    speckle = rng.gamma(shape=3.0, scale=1 / 3.0, size=(h, w))
    img = np.clip(sigma0 * speckle, 0, 1)
    img[labels == GREY["no_info"]] = 0.0

    # front label: glacier pixels with an ocean neighbour
    is_glacier = labels == GREY["glacier"]
    is_ocean = labels == GREY["ocean"]
    front = is_glacier & ndimage.binary_dilation(is_ocean, ndimage.generate_binary_structure(2, 1))

    return (img * 255).astype(np.uint8), labels, (front * 255).astype(np.uint8)


def write_split(root: Path, split: str, glaciers: list[str], n: int, rng):
    for sub in ("sar_images", "zones", "fronts"):
        (root / sub / split).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        glacier = glaciers[i % len(glaciers)]
        satellite = rng.choice(["S1", "TSX", "ERS"])
        resolution = {"S1": 40, "TSX": 7, "ERS": 20}[satellite]
        date = f"20{rng.integers(10, 21):02d}-{rng.integers(1, 13):02d}-{rng.integers(1, 29):02d}"
        stem = f"{glacier}_{date}_{satellite}_{resolution}_1_{i:03d}"
        h, w = int(rng.integers(320, 520)), int(rng.integers(380, 620))
        img, zones, front = make_scene(rng, h, w)
        Image.fromarray(img).save(root / "sar_images" / split / f"{stem}.png")
        Image.fromarray(zones).save(root / "zones" / split / f"{stem}_zones.png")
        Image.fromarray(front).save(root / "fronts" / split / f"{stem}_front.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n-train", type=int, default=40)
    p.add_argument("--n-test", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    root = Path(a.out)
    write_split(root, "train", ["SynthA", "SynthB", "SynthC", "SynthD", "SynthE"], a.n_train, rng)
    write_split(root, "test", ["SynthTestX", "SynthTestY"], a.n_test, rng)
    print(f"Wrote {a.n_train} train and {a.n_test} test scenes to {root}")


if __name__ == "__main__":
    main()
