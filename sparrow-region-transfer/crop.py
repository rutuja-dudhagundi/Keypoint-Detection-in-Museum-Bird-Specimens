"""Module 1: broad OpenCV crop around each specimen.

Writes crops.csv (image, x0, y0, x1, y1, area_frac, flag) in ORIGINAL pixel coordinates
and, with --preview, a JPEG per image showing the box so crops can be reviewed.
Edit crops.csv by hand for any bad box; every later step reads it.

  python crop.py --images data/images --out runs/crops.csv --preview runs/crop_preview
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd

from common import list_images


def find_box(bgr, margin=0.15, work=1024, min_frac=0.002, ratio_thr=0.88):
    """Bird = the darkest large blob relative to a locally estimated background.

    The background (light, slightly vignetted) is estimated with a large grey-level closing,
    which removes anything darker and smaller than the kernel (the bird). Pixels more than
    (1 - ratio_thr) darker than the background are foreground. Cream tags are only slightly
    darker than the background and their text is thin, so the component with the largest
    summed darkness is the bird.
    """
    H, W = bgr.shape[:2]
    s = work / max(H, W)
    small = cv2.resize(bgr, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101)))
    bg = cv2.GaussianBlur(bg, (51, 51), 0)
    ratio = g / np.maximum(bg, 1)
    fg = (ratio < ratio_thr).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))

    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    h, w = fg.shape
    dark = np.clip(1 - ratio, 0, None)
    best, best_score = None, 0
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < min_frac * h * w:
            continue
        sc = float(dark[lab == k].sum())
        if sc > best_score:
            best, best_score = k, sc
    if best is None:
        return (0, 0, W, H), 1.0, "no_foreground"
    x, y, bw, bh = stats[best, :4]
    mx, my = int(bw * margin), int(bh * margin)
    m = max(mx, my)  # equal margin so a thin bird keeps room above and below
    x0, y0 = max(0, x - m), max(0, y - m)
    x1, y1 = min(w, x + bw + m), min(h, y + bh + m)
    box = (int(x0 / s), int(y0 / s), min(W, int(np.ceil(x1 / s))), min(H, int(np.ceil(y1 / s))))
    frac = (box[2] - box[0]) * (box[3] - box[1]) / (W * H)
    flag = "check_large" if frac > 0.5 else ("check_small" if frac < 0.01 else "")
    return box, frac, flag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="runs/crops.csv")
    ap.add_argument("--margin", type=float, default=0.15, help="margin around the bird, fraction of box size")
    ap.add_argument("--preview", default=None, help="folder for review JPEGs")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.preview:
        os.makedirs(a.preview, exist_ok=True)
    rows = []
    for name in list_images(a.images):
        bgr = cv2.imread(os.path.join(a.images, name))
        (x0, y0, x1, y1), frac, flag = find_box(bgr, a.margin)
        rows.append(dict(image=name, x0=x0, y0=y0, x1=x1, y1=y1, area_frac=round(frac, 3), flag=flag))
        if a.preview:
            v = bgr.copy()
            cv2.rectangle(v, (x0, y0), (x1, y1), (0, 0, 255), max(3, max(v.shape[:2]) // 300))
            v = cv2.resize(v, None, fx=800 / max(v.shape[:2]), fy=800 / max(v.shape[:2]))
            cv2.imwrite(os.path.join(a.preview, os.path.splitext(name)[0] + ".jpg"), v)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} images -> {a.out}; flagged: {(df.flag != '').sum()}")


if __name__ == "__main__":
    main()
