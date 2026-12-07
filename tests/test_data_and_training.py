"""End-to-end smoke test: synthetic data -> 1 epoch of training -> evaluation."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from calving_front.data import ZonePatchDataset, find_samples, parse_metadata, zones_to_classes
from calving_front.evaluate import evaluate
from calving_front.model import UNet
from calving_front.train import train
from calving_front.utils import load_config

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    subprocess.run(
        [sys.executable, str(REPO / "scripts/make_synthetic_data.py"), "--out", str(root),
         "--n-train", "6", "--n-test", "2"],
        check=True,
    )
    return root


def test_parse_metadata():
    m = parse_metadata("Crane_2002-11-09_ERS_20_2_610")
    assert m == {"glacier": "Crane", "date": "2002-11-09", "satellite": "ERS", "resolution": 20.0}


def test_zone_mapping_nearest_grey():
    grey = np.array([[0, 64, 127, 254], [2, 60, 130, 255]], dtype=np.uint8)
    assert zones_to_classes(grey).tolist() == [[0, 1, 2, 3], [0, 1, 2, 3]]


def test_unet_shape():
    out = UNet(base_channels=8, depth=3)(torch.zeros(2, 1, 64, 64))
    assert out.shape == (2, 4, 64, 64)


def test_patch_dataset(synthetic_root):
    samples = find_samples(synthetic_root, "train")
    ds = ZonePatchDataset(samples, patch_size=64, patches_per_image=2, downsample=2)
    img, z = ds[0]
    assert img.shape == (1, 64, 64) and z.shape == (64, 64)
    assert img.dtype == torch.float32 and z.dtype == torch.int64
    assert 0 <= z.min() and z.max() <= 3


def test_train_and_evaluate(synthetic_root, tmp_path):
    cfg = load_config(REPO / "configs/default.yaml", [
        f"data.root={synthetic_root}", "data.downsample=2", "data.val_fraction=0.34",
        "train.epochs=1", "train.patch_size=64", "train.batch_size=4", "train.num_workers=0",
        f"train.out_dir={tmp_path / 'run'}", "model.base_channels=4", "model.depth=2",
        "inference.tile=64", "inference.overlap=16",
    ])
    run = train(cfg)
    assert (run / "best.pt").exists() and (run / "history.csv").exists()

    summary = evaluate(str(run / "best.pt"), "test", str(tmp_path / "eval"), None, n_figures=1)
    assert summary["n_scenes"] == 2
    assert (tmp_path / "eval" / "per_scene.csv").exists()
    assert len(list((tmp_path / "eval" / "figures").glob("*.png"))) == 1
