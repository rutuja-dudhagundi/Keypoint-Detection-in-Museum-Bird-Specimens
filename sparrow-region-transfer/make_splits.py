"""Specimen-level train/val/test splits, stratified by manual-mask darkness.

All photos of one specimen land in the same partition. Specimen IDs come from
--meta (CSV with columns image,specimen_id) or, failing that, from --id-regex
applied to the file name (first capture group); otherwise each image is its own specimen.

Specimens are sorted by median gray level inside the manual mask, grouped into
bins, and each bin is split 70:15:15, so every partition spans light to dark bellies.
Writes splits/split_<seed>.csv with columns image, specimen_id, split, manual_median.

  python make_splits.py --images data/images --masks data/masks --seeds 0 1 2 3 4
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

from common import find_image, gray, median_intensity, mask_path, read_mask, read_rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--id-regex", default=None, help=r'e.g. "^([A-Z]+\d+)_" for "FMNH12345_2.jpg"')
    ap.add_argument("--out", default="runs/splits")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.15, 0.15])
    ap.add_argument("--bins", type=int, default=5)
    a = ap.parse_args()

    names = []
    for f in sorted(os.listdir(a.masks)):
        if f.endswith(".png") and (img := find_image(a.images, os.path.splitext(f)[0])):
            names.append(img)
    if not names:
        raise SystemExit("no image/mask pairs found")

    meta = pd.read_csv(a.meta).set_index("image")["specimen_id"].to_dict() if a.meta else {}
    rows = []
    for n in names:
        if n in meta:
            sid = str(meta[n])
        elif a.id_regex and (m := re.search(a.id_regex, n)):
            sid = m.group(1)
        else:
            sid = os.path.splitext(n)[0]
        med = median_intensity(gray(read_rgb(os.path.join(a.images, n))), read_mask(mask_path(a.masks, n)))
        rows.append(dict(image=n, specimen_id=sid, manual_median=med))
    df = pd.DataFrame(rows)
    spec = df.groupby("specimen_id")["manual_median"].mean().sort_values()
    nb = max(1, min(a.bins, len(spec) // 4))
    bins = np.array_split(spec.index.to_numpy(), nb)

    os.makedirs(a.out, exist_ok=True)
    r = np.array(a.ratios) / sum(a.ratios)
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        assign = {}
        for b in bins:
            b = rng.permutation(b)
            n = len(b)
            n_te = max(1, round(r[2] * n)) if n >= 3 else 0
            n_va = max(1, round(r[1] * n)) if n >= 3 else 0
            for i, s in enumerate(b):
                assign[s] = "test" if i < n_te else "val" if i < n_te + n_va else "train"
        out = df.assign(split=df.specimen_id.map(assign))
        p = os.path.join(a.out, f"split_{seed}.csv")
        out.to_csv(p, index=False)
        c = out.groupby("split").agg(images=("image", "size"), specimens=("specimen_id", "nunique"))
        print(f"seed {seed} -> {p}\n{c}\n")


if __name__ == "__main__":
    main()
