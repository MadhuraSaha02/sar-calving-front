"""Evaluate a trained model on the CaFFe test split.

Writes predicted zone and front PNGs, a per-scene CSV, a summary JSON
with MDE broken down by glacier and satellite, and quick-look figures.

Example:
    python -m calving_front.evaluate --checkpoint runs/unet_zones/best.pt --split test
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .data import CLASS_NAMES, classes_to_zones, find_samples, load_front, load_image
from .inference import run_scene
from .metrics import dataset_mde, iou_from_confusion
from .model import build_model
from .utils import get_device
from .visualize import scene_figure


def load_checkpoint(path: str | Path, device) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def evaluate(checkpoint: str, split: str, out_dir: str, data_root: str | None, n_figures: int) -> dict:
    device = get_device()
    model, cfg = load_checkpoint(checkpoint, device)
    d = cfg["data"]
    root = data_root or d["root"]
    samples = find_samples(root, split, d["image_dir"], d["zone_dir"], d["front_dir"], d["zone_suffix"], d["front_suffix"])

    out = Path(out_dir)
    for sub in ("zones", "fronts", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    num_classes = cfg["model"]["num_classes"]
    cm_total = np.zeros((num_classes, num_classes), dtype=np.int64)
    all_dist, by_glacier, by_sat = [], defaultdict(list), defaultdict(list)
    missing_by_glacier = defaultdict(int)
    rows = []

    # spread the quick-look figures across the split instead of taking the first n
    fig_idx = set(np.linspace(0, len(samples) - 1, min(n_figures, len(samples))).astype(int)) if n_figures else set()

    for i, s in enumerate(tqdm(samples, desc=f"evaluating {split}")):
        res = run_scene(model, s, cfg, device)
        Image.fromarray(classes_to_zones(res.classes)).save(out / "zones" / f"{s.stem}_zones.png")
        Image.fromarray((res.front * 255).astype(np.uint8)).save(out / "fronts" / f"{s.stem}_front.png")

        if res.confusion is not None:
            cm_total += res.confusion
        mde = float("nan")
        if res.distances_m is not None:
            mde = float(res.distances_m.mean())
            all_dist.append(res.distances_m)
            by_glacier[s.glacier].append(res.distances_m)
            by_sat[s.satellite].append(res.distances_m)
        elif res.has_gt_front:
            missing_by_glacier[s.glacier] += 1

        rows.append({
            "scene": s.stem, "glacier": s.glacier, "date": s.date, "month": s.date[5:7],
            "satellite": s.satellite, "resolution_m": s.resolution,
            "mde_m": round(mde, 1), "front_predicted": bool(res.front.any()),
        })

        if i in fig_idx:
            gt_front = load_front(s.front) if s.front is not None else None
            scene_figure(
                load_image(s.image), res.classes, res.front, gt_front,
                title=f"{s.glacier} | {s.date} | {s.satellite} | MDE {mde:.0f} m",
                out_path=out / "figures" / f"{s.stem}.png",
            )

    iou = iou_from_confusion(cm_total)
    summary = {
        "checkpoint": str(checkpoint),
        "split": split,
        "n_scenes": len(samples),
        "mde_m": dataset_mde(all_dist),
        "n_no_front_predicted": int(sum(missing_by_glacier.values())),
        "miou": float(np.nanmean(iou)),
        "iou_per_class": {n: float(v) for n, v in zip(CLASS_NAMES, iou)},
        "mde_m_by_glacier": {g: dataset_mde(v) for g, v in sorted(by_glacier.items())},
        "no_front_by_glacier": dict(missing_by_glacier),
        "mde_m_by_satellite": {k: dataset_mde(v) for k, v in sorted(by_sat.items())},
    }

    with open(out / "per_scene.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--out-dir", default="outputs/test")
    p.add_argument("--data-root", default=None, help="override the data root stored in the checkpoint")
    p.add_argument("--figures", type=int, default=12, help="number of quick-look figures to save")
    a = p.parse_args(argv)
    evaluate(a.checkpoint, a.split, a.out_dir, a.data_root, a.figures)


if __name__ == "__main__":
    main()
