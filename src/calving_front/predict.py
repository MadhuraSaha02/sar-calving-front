"""Predict zones and calving fronts for new SAR PNGs (no labels needed).

Example:
    python -m calving_front.predict --checkpoint runs/unet_zones/best.pt \
        --input my_scenes/ --out-dir outputs/my_scenes
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from .data import classes_to_zones, load_image
from .evaluate import load_checkpoint
from .postprocess import extract_front, predict_zones, upsample_classes
from .utils import get_device
from .visualize import scene_figure


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True, help="a PNG file or a folder of PNGs")
    p.add_argument("--out-dir", default="outputs/predictions")
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args(argv)

    device = get_device()
    model, cfg = load_checkpoint(a.checkpoint, device)
    ds, inf = cfg["data"]["downsample"], cfg["inference"]

    src = Path(a.input)
    files = sorted(src.glob("*.png")) if src.is_dir() else [src]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for f in tqdm(files, desc="predicting"):
        full = load_image(f)
        probs = predict_zones(model, load_image(f, ds), inf["tile"], inf["overlap"], device)
        classes = upsample_classes(probs.argmax(0).astype(np.uint8), full.shape)
        front = extract_front(classes, inf["min_front_length_px"])
        Image.fromarray(classes_to_zones(classes)).save(out / f"{f.stem}_zones.png")
        Image.fromarray((front * 255).astype(np.uint8)).save(out / f"{f.stem}_front.png")
        if not a.no_figures:
            scene_figure(full, classes, front, title=f.stem, out_path=out / f"{f.stem}_quicklook.png")
    print(f"Saved predictions for {len(files)} scene(s) to {out}")


if __name__ == "__main__":
    main()
