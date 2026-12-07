"""Plot training curves from a run folder.

Example:
    python scripts/plot_history.py runs/unet_zones
"""

import argparse
from pathlib import Path

from calving_front.visualize import plot_history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    a = p.parse_args()
    run = Path(a.run_dir)
    plot_history(run / "history.csv", run / "training_curves.png")
    print(f"Saved {run / 'training_curves.png'}")


if __name__ == "__main__":
    main()
