"""Train a U-Net for zone segmentation on CaFFe.

Example:
    python -m calving_front.train --config configs/default.yaml
    python -m calving_front.train --config configs/default.yaml --set train.epochs=5
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import CLASS_NAMES, ZonePatchDataset, find_samples, train_val_split
from .inference import run_scene
from .losses import CEDiceLoss
from .metrics import dataset_mde, iou_from_confusion
from .model import build_model
from .utils import get_device, load_config, save_config, seed_everything


def validate(model, samples, cfg, device) -> dict:
    num_classes = cfg["model"]["num_classes"]
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    distances, n_missing = [], 0
    for s in samples:
        res = run_scene(model, s, cfg, device)
        if res.confusion is not None:
            cm += res.confusion
        if res.has_gt_front:
            if res.distances_m is None:
                n_missing += 1
            else:
                distances.append(res.distances_m)
    iou = iou_from_confusion(cm)
    out = {"val_miou": float(np.nanmean(iou)), "val_mde_m": dataset_mde(distances), "val_no_front": n_missing}
    out.update({f"val_iou_{n}": float(v) for n, v in zip(CLASS_NAMES, iou)})
    return out


def is_better(current: dict, best: dict | None) -> bool:
    """Prefer lower MDE; fall back to higher mIoU when MDE is undefined."""
    if best is None:
        return True
    cur, bst = current["val_mde_m"], best["val_mde_m"]
    if np.isfinite(cur) and np.isfinite(bst):
        return cur < bst
    if np.isfinite(cur) != np.isfinite(bst):
        return bool(np.isfinite(cur))
    return current["val_miou"] > best["val_miou"]


def train(cfg: dict) -> Path:
    seed_everything(cfg["train"]["seed"])
    device = get_device()
    d, t = cfg["data"], cfg["train"]

    samples = find_samples(
        d["root"], "train", d["image_dir"], d["zone_dir"], d["front_dir"], d["zone_suffix"], d["front_suffix"]
    )
    train_s, val_s = train_val_split(samples, d["val_fraction"], d["val_by_glacier"], t["seed"])
    print(f"Device: {device} | train scenes: {len(train_s)} | val scenes: {len(val_s)}")

    train_ds = ZonePatchDataset(train_s, t["patch_size"], t["patches_per_image"], d["downsample"], augment=True)
    loader = DataLoader(
        train_ds,
        batch_size=t["batch_size"],
        shuffle=True,
        num_workers=t["num_workers"],
        pin_memory=device.type == "cuda",
        drop_last=len(train_ds) > t["batch_size"],
        persistent_workers=t["num_workers"] > 0,
    )

    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    loss_fn = CEDiceLoss(t["dice_weight"])

    out_dir = Path(t["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")
    log_path = out_dir / "history.csv"
    best, history = None, []

    for epoch in range(1, t["epochs"] + 1):
        model.train()
        start, running, n = time.time(), 0.0, 0
        for img, target in tqdm(loader, desc=f"epoch {epoch}/{t['epochs']}", leave=False):
            img, target = img.to(device), target.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(img), target)
            loss.backward()
            opt.step()
            running += loss.item() * img.shape[0]
            n += img.shape[0]
        sched.step()

        metrics = {"epoch": epoch, "train_loss": running / max(n, 1), "lr": sched.get_last_lr()[0]}
        metrics.update(validate(model, val_s, cfg, device))
        metrics["seconds"] = round(time.time() - start, 1)
        history.append(metrics)

        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

        flag = ""
        if is_better(metrics, best):
            best = metrics
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch}, out_dir / "best.pt")
            flag = "  <- best"
        print(
            f"epoch {epoch:3d} | loss {metrics['train_loss']:.4f} | "
            f"val mIoU {metrics['val_miou']:.3f} | val MDE {metrics['val_mde_m']:.0f} m | "
            f"no front {metrics['val_no_front']}{flag}"
        )

    torch.save({"model": model.state_dict(), "config": cfg, "epoch": t["epochs"]}, out_dir / "last.pt")
    with open(out_dir / "best_metrics.json", "w") as f:
        json.dump(best, f, indent=2)
    print(f"Done. Best epoch {best['epoch']}: MDE {best['val_mde_m']:.0f} m, mIoU {best['val_miou']:.3f}")
    return out_dir


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", nargs="*", default=[], metavar="section.key=value", help="override config values")
    args = p.parse_args(argv)
    train(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
