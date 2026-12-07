import numpy as np
import torch

from calving_front.model import UNet
from calving_front.postprocess import extract_front, predict_zones, upsample_classes


def scene(h=40, w=60, front_x=30):
    c = np.full((h, w), 3)       # ocean
    c[:, :front_x] = 2           # glacier on the left
    c[:5] = 1                    # rock strip on top
    return c


def test_front_is_glacier_ocean_boundary():
    front = extract_front(scene(), min_length_px=1)
    ys, xs = np.nonzero(front)
    assert set(xs) == {29}                      # last glacier column
    assert ys.min() == 5 and ys.max() == 39     # not inside the rock strip


def test_small_fragments_removed():
    c = scene()
    c[20, 50] = 2  # one isolated glacier pixel in the ocean -> tiny fake front
    front = extract_front(c, min_length_px=5)
    assert not front[20, 49:52].any()
    assert front[:, 29].sum() == 35


def test_bbox_limits_front():
    front = extract_front(scene(), min_length_px=1, bbox=(0, 10, 59, 19))
    ys, _ = np.nonzero(front)
    assert ys.min() == 10 and ys.max() == 19


def test_upsample_exact_shape():
    up = upsample_classes(np.arange(6, dtype=np.uint8).reshape(2, 3), (7, 11))
    assert up.shape == (7, 11)


def test_sliding_window_shape_and_probabilities():
    torch.manual_seed(0)
    model = UNet(base_channels=4, depth=2)
    img = np.random.rand(70, 130).astype(np.float32)
    probs = predict_zones(model, img, tile=32, overlap=8)
    assert probs.shape == (4, 70, 130)
    assert np.allclose(probs.sum(0), 1.0, atol=1e-4)
