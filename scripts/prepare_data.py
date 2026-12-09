"""Convert raw annotations into a packed ``SequenceStore`` (.npz).

HARUZ (frame-level CSV rows: video, frame, subject, 17 keypoints, label)::

    python scripts/prepare_data.py haruz --csv data/haruz/*.csv --out data/haruz.npz

NTU RGB+D (.skeleton files; 2D colour projections). ``--to-coco`` maps the 25
Kinect joints to the 13 shared COCO joints for NTU->HARUZ transfer::

    python scripts/prepare_data.py ntu --dir nturgbd_skeletons_s001_to_s017 \
        --missing NTU_RGBD_samples_with_missing_skeletons.txt --out data/ntu60.npz
    python scripts/prepare_data.py ntu --dir ... --to-coco --max-person 1 --out data/ntu60_coco.npz
"""
from __future__ import annotations

import argparse
import glob

import _common  # noqa: F401
import numpy as np

from cakd.data import HARUZ_CLASSES, load_haruz_csv, load_ntu


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="dataset", required=True)
    h = sub.add_parser("haruz")
    h.add_argument("--csv", nargs="+", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--min-len", type=int, default=16)
    h.add_argument("--max-gap", type=int, default=15)
    h.add_argument("--window", type=int, default=0, help="cut long runs into windows (0 = no)")
    h.add_argument("--window-stride", type=int, default=32)
    n = sub.add_parser("ntu")
    n.add_argument("--dir", required=True)
    n.add_argument("--out", required=True)
    n.add_argument("--missing", default=None)
    n.add_argument("--num-classes", type=int, default=60, choices=[60, 120])
    n.add_argument("--max-person", type=int, default=2)
    n.add_argument("--to-coco", action="store_true")
    n.add_argument("--use-3d", action="store_true", help="use 3D x,y instead of colour projections")
    a = p.parse_args()

    if a.dataset == "haruz":
        files = [f for pat in a.csv for f in sorted(glob.glob(pat))]
        store = load_haruz_csv(files, HARUZ_CLASSES, a.min_len, a.max_gap, a.window, a.window_stride)
    else:
        store = load_ntu(a.dir, a.to_coco, a.max_person, a.missing, a.num_classes, not a.use_3d)
    store.save(a.out)
    counts = np.bincount(store.labels, minlength=len(store.classes))
    lens = np.diff(store.offsets)
    print(f"{len(store)} sequences, {store.frames.shape[0]} frames, skeleton={store.skeleton}, "
          f"M={store.num_person}; length median {int(np.median(lens))} (min {lens.min()}, max {lens.max()})")
    for c, k in zip(store.classes, counts):
        print(f"  {c:>12s}: {k}")


if __name__ == "__main__":
    main()
