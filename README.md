# Glacier Calving Front Detection in SAR Imagery

![tests](https://github.com/MadhuraSaha02/sar-calving-front/actions/workflows/tests.yml/badge.svg)

A deep learning pipeline that finds glacier calving fronts in synthetic aperture radar (SAR) images.
A U-Net segments each scene into landscape zones.
The calving front is then extracted as the boundary between glacier and ocean.
The model is trained and tested on the [CaFFe benchmark](https://doi.org/10.1594/PANGAEA.940950) (Gourmelon et al., 2022).

![Example output](docs/figures/synthetic_example.png)
*Example output on a synthetic test scene. Replace with a real CaFFe test scene after training.*

## Why this matters

Calving fronts mark where marine-terminating glaciers lose ice to the ocean.
Tracking their position over time helps estimate frontal ablation and glacier mass balance.
Manual delineation is slow, and the satellite archive keeps growing.

SAR works through clouds and during the polar night.
That makes year-round monitoring possible, unlike optical imagery.
But SAR fronts are harder to read. Speckle, ice melange and changing viewing geometry all blur the boundary.

## Approach

1. **Zone segmentation.** A U-Net classifies every pixel as *no information*, *rock*, *glacier* or *ocean (incl. ice melange)*.
   It is trained on random patches with flips, rotations and brightness jitter.
   The loss combines cross-entropy and soft Dice to handle class imbalance.
2. **Full-scene inference.** Scenes are predicted in overlapping tiles.
   Tile outputs are blended with a smooth weight window to avoid seams.
3. **Front extraction.** Glacier pixels next to ocean pixels form the front.
   Small fragments are removed.
4. **Evaluation.** The main metric is the CaFFe **mean distance error (MDE)**.
   It is the average distance, in metres, between predicted and reference front pixels in both directions.
   Results are also broken down by glacier and by sensor.

Zone segmentation is used instead of predicting the front line directly.
The CaFFe paper found the zone-based baseline more accurate, because a thin front line is a heavily imbalanced target.

## Repository layout

```
configs/default.yaml          training and inference settings
src/calving_front/
    data.py                   CaFFe loading, patch sampling, augmentation
    model.py                  U-Net
    losses.py                 cross-entropy + Dice
    postprocess.py            tiled inference, front extraction
    metrics.py                IoU and mean distance error
    train.py / evaluate.py / predict.py   command-line entry points
scripts/
    inspect_dataset.py        sanity-check a CaFFe download
    make_synthetic_data.py    small CaFFe-style synthetic set for testing
    plot_history.py           training curves
notebooks/train_on_colab.ipynb   train on a free GPU
tests/                        unit tests and an end-to-end smoke test
```

## Quick start

```bash
git clone https://github.com/MadhuraSaha02/sar-calving-front.git
cd sar-calving-front
pip install -e ".[dev]"
pytest -q                      # runs in under a minute on CPU
```

### Try it without downloading anything

```bash
python scripts/make_synthetic_data.py --out data/synthetic
python -m calving_front.train --set data.root=data/synthetic data.downsample=1 \
    train.epochs=10 train.patch_size=128 model.base_channels=16 model.depth=3 \
    inference.tile=256 inference.overlap=64 train.out_dir=runs/synthetic_demo
python -m calving_front.evaluate --checkpoint runs/synthetic_demo/best.pt --out-dir outputs/synthetic_test
```

### Train on CaFFe

1. Download `data_raw` from [PANGAEA](https://doi.org/10.1594/PANGAEA.940950) and unzip it to `data/data_raw/`.
2. Check the download:
   ```bash
   python scripts/inspect_dataset.py --root data/data_raw
   ```
3. Train (a GPU is strongly recommended; see the Colab notebook):
   ```bash
   python -m calving_front.train --config configs/default.yaml
   ```
4. Evaluate on the out-of-sample test glaciers (Mapple and Columbia):
   ```bash
   python -m calving_front.evaluate --checkpoint runs/unet_zones/best.pt --split test
   python scripts/plot_history.py runs/unet_zones
   ```

Any config value can be changed from the command line with `--set section.key=value`.

## Results

*To be filled in after training on CaFFe.*

| Model | Test MDE (m) | Scenes without a front | Zone mIoU |
|---|---|---|---|
| CaFFe zone baseline (Gourmelon et al., 2022) | 753 ± 76 | see paper | see paper |
| This U-Net | – | – | – |

**MDE by test glacier and sensor:** – (from `outputs/test/summary.json`)

**Discussion:** *Where does the model fail? Typical cases are ice melange that looks like glacier ice, winter scenes, and coarse-resolution sensors.*

## Limitations and next steps

- The dynamic-front bounding boxes shipped with CaFFe are not used yet. `extract_front` already accepts a `bbox` argument.
- Front extraction keeps every glacier–ocean boundary. A static front elsewhere in the scene can raise the MDE.
- Ideas to try: a pretrained encoder, a front-distance loss, multi-task learning of zones and fronts, and test-time augmentation.

## References

- Gourmelon, N., Seehaus, T., Braun, M., Maier, A., and Christlein, V. (2022). Calving fronts and where to find them: a benchmark dataset and methodology for automatic glacier calving front extraction from synthetic aperture radar imagery. *Earth System Science Data*, 14, 4287. https://doi.org/10.5194/essd-14-4287-2022
- Ronneberger, O., Fischer, P., and Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*.

## License

Code: MIT. The CaFFe dataset has its own license; see its PANGAEA page.
