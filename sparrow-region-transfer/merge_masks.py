"""Merge two annotators' mask folders and measure their agreement.

Images annotated by both (the shared set) give the inter-annotator Dice/IoU and the
difference in median gray level, reported in the paper as the ceiling for the model.
For training, the shared images keep annotator A's mask.

  python merge_masks.py --a data/masks_rutuja --b data/masks_shaik --images data/images \
                        --out data/masks --report runs/inter_annotator.json
"""
import argparse
import json
import os
import shutil

import numpy as np

from common import dice, find_image, gray, iou, median_intensity, read_mask, read_rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    A = {f for f in os.listdir(a.a) if f.endswith(".png")}
    B = {f for f in os.listdir(a.b) if f.endswith(".png")}
    os.makedirs(a.out, exist_ok=True)
    for f in B - A:
        shutil.copy(os.path.join(a.b, f), os.path.join(a.out, f))
    for f in A:
        shutil.copy(os.path.join(a.a, f), os.path.join(a.out, f))
    rows = []
    for f in sorted(A & B):
        ma, mb = read_mask(os.path.join(a.a, f)), read_mask(os.path.join(a.b, f))
        img = find_image(a.images, os.path.splitext(f)[0])
        g = gray(read_rgb(os.path.join(a.images, img)))
        rows.append(dict(image=img, dice=dice(ma, mb), iou=iou(ma, mb),
                         abs_median_diff=abs(median_intensity(g, ma) - median_intensity(g, mb))))
    rep = {"n_shared": len(rows), "n_total": len(A | B)}
    if rows:
        for k in ("dice", "iou", "abs_median_diff"):
            v = np.array([r[k] for r in rows])
            rep[f"{k}_mean"], rep[f"{k}_sd"] = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
    rep["per_image"] = rows
    os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
    json.dump(rep, open(a.report, "w"), indent=2)
    print({k: v for k, v in rep.items() if k != "per_image"})


if __name__ == "__main__":
    main()
