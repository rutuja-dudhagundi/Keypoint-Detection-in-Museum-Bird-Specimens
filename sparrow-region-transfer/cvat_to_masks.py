"""Convert a CVAT export to one binary PNG mask per image (original resolution).

Supported:
  * COCO 1.0 export (instances_default.json)       --coco path/to/instances_default.json
  * CVAT for images 1.1 export (annotations.xml)   --cvat-xml path/to/annotations.xml
Only shapes whose label matches --label (default "belly") are drawn.
Polygons drawn inside the belly with label --hole-label (default "exclude") are subtracted,
e.g. feather gaps or a tag lying on the belly.

If you already have PNG masks (white = belly), skip this script: put them in
data/masks/<image_stem>.png.
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET

import cv2
import numpy as np


def draw(mask, pts, value):
    pts = np.round(np.asarray(pts, dtype=np.float64).reshape(-1, 2)).astype(np.int32)
    cv2.fillPoly(mask, [pts], value)


def from_coco(path, label, hole):
    js = json.load(open(path))
    cats = {c["id"]: c["name"] for c in js["categories"]}
    imgs = {i["id"]: i for i in js["images"]}
    out = {}
    for iid, im in imgs.items():
        out[os.path.basename(im["file_name"])] = (np.zeros((im["height"], im["width"]), np.uint8), [], [])
    for an in js["annotations"]:
        name = cats[an["category_id"]]
        im = imgs[an["image_id"]]
        m, pos, neg = out[os.path.basename(im["file_name"])]
        segs = an["segmentation"]
        if isinstance(segs, dict):  # RLE
            from pycocotools import mask as mu  # optional dependency
            rle = mu.frPyObjects(segs, im["height"], im["width"]) if isinstance(segs["counts"], list) else segs
            dec = mu.decode(rle).astype(bool)
            (pos if name == label else neg if name == hole else []).append(dec)
            continue
        for poly in segs:
            if name == label:
                pos.append(poly)
            elif name == hole:
                neg.append(poly)
    return out


def from_cvat_xml(path, label, hole):
    root = ET.parse(path).getroot()
    out = {}
    for im in root.iter("image"):
        w, h = int(im.get("width")), int(im.get("height"))
        pos, neg = [], []
        for p in im.iter("polygon"):
            pts = [float(v) for xy in p.get("points").split(";") for v in xy.split(",")]
            if p.get("label") == label:
                pos.append(pts)
            elif p.get("label") == hole:
                neg.append(pts)
        out[os.path.basename(im.get("name"))] = (np.zeros((h, w), np.uint8), pos, neg)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco")
    ap.add_argument("--cvat-xml")
    ap.add_argument("--out", default="data/masks")
    ap.add_argument("--label", default="belly")
    ap.add_argument("--hole-label", default="exclude")
    a = ap.parse_args()
    if not (a.coco or a.cvat_xml):
        ap.error("give --coco or --cvat-xml")
    data = from_coco(a.coco, a.label, a.hole_label) if a.coco else from_cvat_xml(a.cvat_xml, a.label, a.hole_label)
    os.makedirs(a.out, exist_ok=True)
    n = 0
    for fname, (m, pos, neg) in data.items():
        if not pos:
            continue  # image not annotated
        for p in pos:
            if isinstance(p, np.ndarray):
                m[p] = 1
            else:
                draw(m, p, 1)
        for p in neg:
            if isinstance(p, np.ndarray):
                m[p] = 0
            else:
                draw(m, p, 0)
        cv2.imwrite(os.path.join(a.out, os.path.splitext(fname)[0] + ".png"), m * 255)
        n += 1
    print(f"wrote {n} masks to {a.out}")


if __name__ == "__main__":
    main()
