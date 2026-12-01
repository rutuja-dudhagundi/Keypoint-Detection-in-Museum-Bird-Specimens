"""Training-free baseline: PCA ellipse on the bird silhouette (from the proposal).

1. Segment the bird inside its crop with the same Otsu (dark | saturated) rule as crop.py.
2. Fit the silhouette's principal axes (PCA of foreground pixel coordinates).
3. The belly is an ellipse centred on the silhouette centroid (+ offset along the major
   axis), with semi-axes a*sigma_major and b*sigma_minor.
4. (a, b, offset) are chosen by grid search to maximise mean Dice on the TRAIN masks only.

Writes masks in the same layout as predict.py, so evaluate.py works unchanged:
  python baseline_ellipse.py --images data/images --masks data/masks --crops runs/crops.csv \
                             --split runs/splits/split_0.csv --out runs/base_s0
  python evaluate.py --images data/images --masks data/masks --pred runs/base_s0 \
                     --split runs/splits/split_0.csv --out runs/eval_base_s0
"""
import argparse
import itertools
import json
import os

import cv2
import numpy as np
import pandas as pd

from common import dice, largest_component, load_crops, mask_path, read_mask, read_rgb


def silhouette(crop_rgb):
    bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
    blur = cv2.GaussianBlur(bgr, (7, 7), 0)
    g = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)[..., 1]
    _, a = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, b = cv2.threshold(sat, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx((a | b).astype(np.uint8), cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return largest_component(m)


def axes(sil):
    ys, xs = np.nonzero(sil)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    mu = pts.mean(0)
    w, v = np.linalg.eigh(np.cov((pts - mu).T))
    order = np.argsort(w)[::-1]
    return mu, np.sqrt(w[order]), v[:, order]  # centre, (sd_major, sd_minor), columns = axes


def ellipse_mask(shape, mu, sd, vec, a, b, off):
    c = mu + off * sd[0] * vec[:, 0]
    ang = np.degrees(np.arctan2(vec[1, 0], vec[0, 0]))
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (int(round(c[0])), int(round(c[1]))),
                (max(1, int(a * sd[0])), max(1, int(b * sd[1]))), ang, 0, 360, 1, -1)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--crops", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sp = pd.read_csv(a.split)
    crops = load_crops(a.crops)

    WORK = 512  # grid search and silhouette at this resolution, final mask upsampled

    def prep(n):
        img = read_rgb(os.path.join(a.images, n))
        x0, y0, x1, y1 = crops.get(n, (0, 0, img.shape[1], img.shape[0]))
        crop = img[y0:y1, x0:x1]
        sc = WORK / max(crop.shape[:2])
        small = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        sil = silhouette(small)
        return img.shape[:2], (x0, y0, x1, y1), small.shape[:2], axes(sil)

    # grid search on train
    train = []
    for n in sp[sp.split == "train"].image:
        if not os.path.exists(mask_path(a.masks, n)):
            continue
        hw, box, shp, ax_ = prep(n)
        x0, y0, x1, y1 = box
        gt = cv2.resize(read_mask(mask_path(a.masks, n))[y0:y1, x0:x1], (shp[1], shp[0]),
                        interpolation=cv2.INTER_NEAREST)
        train.append((shp, ax_, gt))
    grid = list(itertools.product(np.arange(0.6, 2.01, 0.2), np.arange(0.4, 1.61, 0.2), np.arange(-1.0, 1.01, 0.25)))
    best, best_p = -1, None
    for p in grid:
        sc = [dice(ellipse_mask(shp, mu, sd, vec, *p), gt) for shp, (mu, sd, vec), gt in train]
        if np.mean(sc) > best:
            best, best_p = float(np.mean(sc)), p
    print(f"best train Dice {best:.3f} at a={best_p[0]:.1f} b={best_p[1]:.1f} offset={best_p[2]:.2f}")

    os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
    for n in sp.image:
        hw, (x0, y0, x1, y1), shp, (mu, sd, vec) = prep(n)
        m = ellipse_mask(shp, mu, sd, vec, *best_p)
        full = np.zeros(hw, np.uint8)
        full[y0:y1, x0:x1] = cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(a.out, "masks", os.path.splitext(n)[0] + ".png"), full * 255)
    json.dump(dict(a=best_p[0], b=best_p[1], offset=best_p[2], train_dice=best),
              open(os.path.join(a.out, "params.json"), "w"), indent=2)
    print(f"-> {a.out}/masks")


if __name__ == "__main__":
    main()
