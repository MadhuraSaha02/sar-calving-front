"""Run the model on one full scene and score it against the labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from .data import Sample, load_front, load_image, load_zones
from .metrics import confusion_matrix, front_distances
from .postprocess import extract_front, predict_zones, upsample_classes


@dataclass
class SceneResult:
    classes: np.ndarray            # predicted class map at original resolution
    front: np.ndarray              # predicted front mask at original resolution
    confusion: np.ndarray | None   # zone confusion matrix (if zone labels exist)
    distances_m: np.ndarray | None # symmetric front distances in metres (if defined)
    has_gt_front: bool


def run_scene(
    model: torch.nn.Module,
    sample: Sample,
    cfg: dict,
    device: torch.device | str = "cpu",
) -> SceneResult:
    ds = cfg["data"]["downsample"]
    inf = cfg["inference"]
    num_classes = cfg["model"]["num_classes"]

    original_shape = Image.open(sample.image).size[::-1]  # (H, W)
    image = load_image(sample.image, ds)
    probs = predict_zones(model, image, tile=inf["tile"], overlap=inf["overlap"], device=device)
    classes = upsample_classes(probs.argmax(0).astype(np.uint8), original_shape)
    front = extract_front(classes, min_length_px=inf["min_front_length_px"])

    cm = None
    if sample.zones is not None:
        gt_zones = load_zones(sample.zones)
        h, w = min(gt_zones.shape[0], classes.shape[0]), min(gt_zones.shape[1], classes.shape[1])
        cm = confusion_matrix(classes[:h, :w], gt_zones[:h, :w], num_classes)

    distances = None
    has_gt_front = sample.front is not None
    if has_gt_front:
        gt_front = load_front(sample.front)
        h, w = min(gt_front.shape[0], front.shape[0]), min(gt_front.shape[1], front.shape[1])
        d = front_distances(front[:h, :w], gt_front[:h, :w])
        distances = None if d is None else d * sample.resolution

    return SceneResult(classes, front, cm, distances, has_gt_front)
