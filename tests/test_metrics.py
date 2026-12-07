import numpy as np

from calving_front.metrics import (
    confusion_matrix,
    dataset_mde,
    front_distances,
    iou_from_confusion,
    mean_distance_error,
)


def vertical_line(shape, x):
    m = np.zeros(shape, dtype=bool)
    m[:, x] = True
    return m


def test_identical_fronts_have_zero_error():
    f = vertical_line((50, 50), 20)
    assert mean_distance_error(f, f, resolution_m=10) == 0.0


def test_shifted_front_error_in_metres():
    gt = vertical_line((50, 50), 20)
    pred = vertical_line((50, 50), 23)  # 3 px away everywhere
    assert np.isclose(mean_distance_error(pred, gt, resolution_m=20), 60.0)


def test_distance_is_symmetric():
    rng = np.random.default_rng(1)
    a = rng.random((40, 40)) > 0.97
    b = rng.random((40, 40)) > 0.97
    assert np.isclose(front_distances(a, b).mean(), front_distances(b, a).mean())


def test_empty_prediction_returns_nan():
    gt = vertical_line((20, 20), 5)
    assert np.isnan(mean_distance_error(np.zeros_like(gt), gt, 10))


def test_dataset_mde_pools_pixels():
    # 2 distances of 0 and 4 distances of 30 -> pooled mean 20, not mean of means (15)
    assert np.isclose(dataset_mde([np.zeros(2), np.full(4, 30.0)]), 20.0)


def test_iou_perfect_and_disjoint():
    t = np.array([[0, 1], [2, 3]])
    iou = iou_from_confusion(confusion_matrix(t, t, 4))
    assert np.allclose(iou, 1.0)
    p = np.array([[1, 0], [3, 2]])
    assert np.allclose(iou_from_confusion(confusion_matrix(p, t, 4)), 0.0)
