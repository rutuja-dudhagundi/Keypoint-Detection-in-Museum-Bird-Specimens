"""Draft landmark positions to speed up keypoint annotation in CVAT (NOT ground truth).

From the bird silhouette inside the crop (see draft_masks.py) and its PCA body axis:
bill tip / tail tip = the extreme silhouette points along the axis (bill = left end, as in all the Tring photos),
breast and vent = midline at 30% and 72% of the body length from the bill,
wing bends = silhouette edges at 35% of the length, upper and lower in the image.
Writes a CVAT for images 1.1 XML that CVAT imports (Upload annotations).

  python draft_keypoints.py --images data/JPEG --crops runs/crops.csv --only list.txt --out drafts_kp.xml
"""
import argparse
import os
from xml.sax.saxutils import quoteattr

import cv2
import numpy as np
import pandas as pd

from draft_masks import silhouette
from kp_common import KP_NAMES


def draft_points(sil):
    ys, xs = np.nonzero(sil)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    mu = pts.mean(0)
    _, v = np.linalg.eigh(np.cov((pts - mu).T))
    ax, perp = v[:, 1], v[:, 0]
    t, u = (pts - mu) @ ax, (pts - mu) @ perp
    lo, hi = np.percentile(t, 0.5), np.percentile(t, 99.5)
    if ax[0] < 0:  # the Tring photos all have the bill on the left: make the bill the low-t end
        ax, t = -ax, -t
        lo, hi = -hi, -lo
    L = hi - lo

    def at(frac):
        sel = np.abs(t - (lo + frac * L)) < 0.02 * L
        return pts[sel], u[sel]

    bill = pts[np.argmin(t)]
    tail = pts[np.argmax(t)]

    def mid(frac):
        p, uu = at(frac)
        if len(p) == 0:
            return mu + (lo + frac * L) * ax
        c = 0.5 * (uu.min() + uu.max())
        return mu + (lo + frac * L) * ax + c * perp

    p, uu = at(0.35)
    if len(p):
        e1, e2 = p[np.argmin(uu)], p[np.argmax(uu)]
        top, bot = (e1, e2) if e1[1] < e2[1] else (e2, e1)
        # pull the wing points 10% inward from the outline
        c = mid(0.35)
        top, bot = top + 0.1 * (c - top), bot + 0.1 * (c - bot)
    else:
        top = bot = mid(0.35)
    return np.array([bill, mid(0.30), top, bot, mid(0.72), tail])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--crops", required=True)
    ap.add_argument("--only", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    crops = pd.read_csv(a.crops).fillna("").set_index("image")
    names = [x.strip() for x in open(a.only) if x.strip()]
    lines = ['<?xml version="1.0" encoding="utf-8"?>', "<annotations>", "  <version>1.1</version>"]
    for i, n in enumerate(names):
        img = cv2.imread(os.path.join(a.images, n))
        H, W = img.shape[:2]
        b = crops.loc[n]
        crop = img[b.y0:b.y1, b.x0:b.x1]
        sil, s = silhouette(crop)
        p = draft_points(sil) / s + np.array([b.x0, b.y0])
        lines.append(f'  <image id="{i}" name={quoteattr(n)} width="{W}" height="{H}">')
        for k, (x, y) in zip(KP_NAMES, p):
            lines.append(f'    <points label="{k}" source="manual" occluded="0" points="{x:.1f},{y:.1f}" z_order="0"></points>')
        lines.append("  </image>")
    lines.append("</annotations>")
    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"{len(names)} images -> {a.out}")


if __name__ == "__main__":
    main()
