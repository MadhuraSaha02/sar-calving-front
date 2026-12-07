"""Sanity-check a CaFFe download before training.

Prints scene counts per glacier and satellite, image sizes, and the
grey values found in the zone labels. Expected zone values are
0, 64, 127 and 254. If yours differ, update ZONE_GREY_VALUES in
src/calving_front/data.py.

Example:
    python scripts/inspect_dataset.py --root data/data_raw
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
from PIL import Image

from calving_front.data import find_samples


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/data_raw")
    p.add_argument("--max-label-files", type=int, default=30, help="zone files to scan for grey values")
    a = p.parse_args()

    for split in ("train", "test"):
        try:
            samples = find_samples(a.root, split)
        except FileNotFoundError as err:
            print(f"[{split}] {err}")
            continue
        print(f"\n=== {split}: {len(samples)} scenes ===")
        print("glaciers:  ", dict(Counter(s.glacier for s in samples)))
        print("satellites:", dict(Counter(s.satellite for s in samples)))
        print("resolution:", dict(Counter(s.resolution for s in samples)))
        print("missing zone labels: ", sum(s.zones is None for s in samples))
        print("missing front labels:", sum(s.front is None for s in samples))

        sizes = np.array([Image.open(s.image).size[::-1] for s in samples])
        print(f"image height {sizes[:, 0].min()}-{sizes[:, 0].max()} px, width {sizes[:, 1].min()}-{sizes[:, 1].max()} px")

        values = Counter()
        for s in [s for s in samples if s.zones is not None][: a.max_label_files]:
            values.update(np.unique(np.asarray(Image.open(s.zones).convert("L"))).tolist())
        print("zone grey values found:", sorted(values))


if __name__ == "__main__":
    main()
