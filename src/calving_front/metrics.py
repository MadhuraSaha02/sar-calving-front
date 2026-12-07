"""Evaluation metrics: zone IoU and the CaFFe mean distance error (MDE)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def confusion_matrix(pred: np.ndarray, target: np.ndarray, num_classes: int) -> np.ndarray:
    idx = target.ravel().astype(np.int64) * num_classes + pred.ravel().astype(np.int64)
    return np.bincount(idx, minlength=num_classes**2).reshape(num_classes, num_classes)


def iou_from_confusion(cm: np.ndarray) -> np.ndarray:
    """Per-class IoU. Classes absent from both prediction and target give NaN."""
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(0) + cm.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0, tp / denom, np.nan)


def front_distances(pred_front: np.ndarray, gt_front: np.ndarray) -> np.ndarray | None:
    """Symmetric pixel distances between two front masks.

    For every ground-truth front pixel, take the distance to the nearest
    predicted front pixel. Do the same from prediction to ground truth.
    Both sets are returned together, in pixels.

    Returns ``None`` if either mask is empty, since no distance is defined.
    """
    pred_front = pred_front.astype(bool)
    gt_front = gt_front.astype(bool)
    if not pred_front.any() or not gt_front.any():
        return None
    dist_to_pred = ndimage.distance_transform_edt(~pred_front)
    dist_to_gt = ndimage.distance_transform_edt(~gt_front)
    return np.concatenate([dist_to_pred[gt_front], dist_to_gt[pred_front]])


def mean_distance_error(
    pred_front: np.ndarray, gt_front: np.ndarray, resolution_m: float
) -> float:
    """Mean distance error in metres for a single image (NaN if undefined)."""
    d = front_distances(pred_front, gt_front)
    return float("nan") if d is None else float(d.mean() * resolution_m)


def dataset_mde(per_image_distances_m: list[np.ndarray]) -> float:
    """Pool distances from all images, then average.

    CaFFe reports MDE over all front pixels of the test set rather than
    as a mean of per-image means. Images without a predicted front are
    excluded here and should be reported separately.
    """
    valid = [d for d in per_image_distances_m if d is not None and len(d)]
    if not valid:
        return float("nan")
    return float(np.concatenate(valid).mean())
