"""Predict landmarks for a set of photos and write them in original-image coordinates.

  python predict_kp.py --images data/JPEG --crops runs/crops.csv --ckpt runs/kp_heat_s0/best.pt \
       --split runs/kp_splits/split_0.csv --only test --out runs/kp_pred_heat_s0.csv
  (no --split: every photo in --images)
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from common import get_device, list_images, load_crops, normalise, read_rgb, to_net
from kp_common import K, save_kp_csv
from train_kp import build_kp_model, decode_batch, run_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--crops", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu")
    head = ck["head"]
    model = build_kp_model(head, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    device = get_device()
    model.to(device).eval()
    crops = load_crops(a.crops)
    names = list_images(a.images)
    if a.split:
        sp = pd.read_csv(a.split)
        names = list(sp[sp.split == a.only].image) if a.only else list(sp.image)
    names = [n for n in names if n in crops or not crops]
    out = {}
    with torch.no_grad():
        for i, n in enumerate(names, 1):
            img = read_rgb(os.path.join(a.images, n))
            x0, y0, x1, y1 = crops.get(n, (0, 0, img.shape[1], img.shape[0]))
            x, lb = to_net(img[y0:y1, x0:x1])
            t = torch.from_numpy(normalise(x))[None].to(device)
            p = decode_batch(head, run_model(head, model, t))[0]
            xy = (p[:, :2] - np.array([lb.pad_x, lb.pad_y])) / lb.scale + np.array([x0, y0])
            out[n] = np.concatenate([xy, p[:, 2:3]], 1).astype(np.float32)
            if i % 50 == 0:
                print(i, flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    save_kp_csv(out, a.out)
    print(f"{len(out)} photos -> {a.out}")


if __name__ == "__main__":
    main()
