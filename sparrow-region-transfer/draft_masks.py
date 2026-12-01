"""Draft belly masks to speed up annotation (NOT ground truth).

Assumes the Tring photos' layout: specimen belly-up, roughly horizontal.
1. Bird silhouette inside the crop: pixels >= 8% darker than the local background,
   opened to remove label text and string, largest component.
2. Body axis by PCA of the silhouette; the bill end is the narrower end.
3. Draft belly = silhouette between 30% and 72% of the body length from the bill,
   shrunk laterally to the middle 70% of the local width.
Writes PNG masks (original resolution) and a COCO file with one polygon per image,
which can be imported into CVAT (Upload annotations -> COCO 1.0) and corrected there.

  python draft_masks.py --images data/images --crops runs/crops.csv --out runs/drafts \
                        [--only list.txt]
"""
import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd

from common import largest_component


def silhouette(crop_bgr, work=1024, thr=0.86):
    h, w = crop_bgr.shape[:2]
    s = work / max(h, w)
    sm = cv2.resize(crop_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    # background = bright border statistics (crop has a margin of background all round)
    border = np.concatenate([g[:8].ravel(), g[-8:].ravel(), g[:, :8].ravel(), g[:, -8:].ravel()])
    bg = np.percentile(border, 60)
    fg = (g < thr * bg).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    fg = largest_component(fg)
    # fill holes (pale belly patches inside the outline)
    cs, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    full = np.zeros_like(fg)
    cv2.drawContours(full, cs, -1, 1, -1)
    return full, s


def draft(sil, t0=0.30, t1=0.72, wfrac=0.70):
    ys, xs = np.nonzero(sil)
    if len(xs) < 50:
        return np.zeros_like(sil)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    mu = pts.mean(0)
    _, v = np.linalg.eigh(np.cov((pts - mu).T))
    ax, perp = v[:, 1], v[:, 0]
    t = (pts - mu) @ ax
    u = (pts - mu) @ perp
    lo, hi = np.percentile(t, 1), np.percentile(t, 99)
    # bill end = narrower end: compare width in the first and last 15%
    def width(sel):
        return np.ptp(u[sel]) if sel.any() else 0
    a = width(t < lo + 0.15 * (hi - lo))
    b = width(t > hi - 0.15 * (hi - lo))
    if a > b:  # bill should be at the low end
        t = -t
        lo, hi = -hi, -lo
    L = hi - lo
    keep = (t >= lo + t0 * L) & (t <= lo + t1 * L)
    # per-slice lateral shrink
    nb = 30
    edges = np.linspace(lo + t0 * L, lo + t1 * L, nb + 1)
    out = np.zeros_like(sil)
    for i in range(nb):
        sel = keep & (t >= edges[i]) & (t < edges[i + 1])
        if sel.sum() < 5:
            continue
        uu = u[sel]
        c = 0.5 * (np.percentile(uu, 2) + np.percentile(uu, 98))
        half = 0.5 * wfrac * (np.percentile(uu, 98) - np.percentile(uu, 2))
        ok = np.abs(uu - c) <= half
        out[pts[sel][ok][:, 1].astype(int), pts[sel][ok][:, 0].astype(int)] = 1
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return largest_component(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--crops", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="text file with one image name per line")
    a = ap.parse_args()
    crops = pd.read_csv(a.crops).fillna("")
    crops = crops[crops.flag != "empty_frame"]
    if a.only:
        keep = set(x.strip() for x in open(a.only) if x.strip())
        crops = crops[crops.image.isin(keep)]
    os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "overlays"), exist_ok=True)
    coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "belly"}, {"id": 2, "name": "exclude"}]}
    for i, r in enumerate(crops.itertuples(), 1):
        img = cv2.imread(os.path.join(a.images, r.image))
        H, W = img.shape[:2]
        crop = img[r.y0:r.y1, r.x0:r.x1]
        sil, s = silhouette(crop)
        m_small = draft(sil)
        m = cv2.resize(m_small, (r.x1 - r.x0, r.y1 - r.y0), interpolation=cv2.INTER_NEAREST)
        full = np.zeros((H, W), np.uint8)
        full[r.y0:r.y1, r.x0:r.x1] = m
        stem = os.path.splitext(r.image)[0]
        cv2.imwrite(os.path.join(a.out, "masks", stem + ".png"), full * 255)
        coco["images"].append({"id": i, "file_name": r.image, "width": W, "height": H})
        cs, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cs:
            c = max(cs, key=cv2.contourArea)
            c = cv2.approxPolyDP(c, 0.004 * cv2.arcLength(c, True), True)
            if len(c) >= 3:
                x, y, bw, bh = cv2.boundingRect(c)
                coco["annotations"].append({"id": i, "image_id": i, "category_id": 1, "iscrowd": 0,
                                            "segmentation": [c.reshape(-1).astype(float).tolist()],
                                            "area": float(cv2.contourArea(c)), "bbox": [x, y, bw, bh]})
        v = crop.copy()
        sc, _ = cv2.findContours(cv2.resize(sil, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST),
                                 cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(v, sc, -1, (255, 160, 0), 6)
        mc, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(v, mc, -1, (0, 0, 255), 8)
        v = cv2.resize(v, None, fx=900 / max(v.shape[:2]), fy=900 / max(v.shape[:2]))
        cv2.imwrite(os.path.join(a.out, "overlays", stem + ".jpg"), v)
        if i % 50 == 0:
            print(i)
    json.dump(coco, open(os.path.join(a.out, "drafts_coco.json"), "w"))
    print(f"{len(coco['images'])} drafts -> {a.out}")


if __name__ == "__main__":
    main()
