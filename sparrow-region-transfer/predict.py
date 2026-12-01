"""Module 2 inference + Module 3 measurement on any set of photographs.

For each image: crop (crops.csv) -> letterbox 512 -> U-Net -> probability map ->
remove padding, resize to crop (bilinear) -> threshold tau -> largest component ->
fill holes < 0.5% of mask area -> paste into original coordinates -> core mask ->
median gray level of ORIGINAL pixels inside the full and core masks.

Outputs in --out:
  masks/<stem>.png       predicted mask, original resolution
  overlays/<stem>.jpg    red outline on the photo (green = manual mask if --masks given)
  measurements.csv       image, median_full, median_core, mask_area, mean_prob, flag

  python predict.py --images data/images --crops runs/crops.csv --ckpt runs/unet_s0/best.pt \
                    --out runs/pred_s0 [--masks data/masks] [--split runs/splits/split_0.csv --only test]
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd
import torch

from common import (build_model, core_mask, find_image, from_net, get_device, gray, list_images, load_crops,
                    mask_path, median_intensity, normalise, overlay, paste, postprocess, read_mask, read_rgb,
                    to_net)


@torch.no_grad()
def predict_prob(model, crop_rgb, device, tta=True):
    x, lb = to_net(crop_rgb)
    t = torch.from_numpy(normalise(x))[None].to(device)
    p = torch.sigmoid(model(t))
    if tta:
        p = 0.5 * (p + torch.flip(torch.sigmoid(model(torch.flip(t, dims=[3]))), dims=[3]))
    return from_net(p[0, 0].cpu().numpy(), lb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--crops", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--masks", default=None, help="manual masks, only used to draw green outlines")
    ap.add_argument("--split", default=None)
    ap.add_argument("--only", default=None, help="train / val / test (needs --split)")
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--core-frac", type=float, default=0.05)
    ap.add_argument("--min-conf", type=float, default=0.8)
    ap.add_argument("--no-tta", action="store_true")
    a = ap.parse_args()

    names = list_images(a.images)
    area_lo = area_hi = None
    if a.split:
        sp = pd.read_csv(a.split)
        if a.only:
            names = sp[sp.split == a.only].image.tolist()
        # plausible mask-area range (fraction of crop) from the TRAIN manual masks
        if a.masks:
            crops_ = load_crops(a.crops)
            fr = []
            for n in sp[sp.split == "train"].image:
                x0, y0, x1, y1 = crops_[n]
                fr.append(read_mask(mask_path(a.masks, n))[y0:y1, x0:x1].mean())
            if fr:
                area_lo, area_hi = 0.5 * min(fr), 1.5 * max(fr)

    ck = torch.load(a.ckpt, map_location="cpu")
    device = get_device()
    model = build_model(pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    crops = load_crops(a.crops)

    for sub in ("masks", "overlays"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    rows = []
    for i, n in enumerate(names, 1):
        img = read_rgb(os.path.join(a.images, n))
        H, W = img.shape[:2]
        box = crops.get(n, (0, 0, W, H))
        x0, y0, x1, y1 = box
        prob = predict_prob(model, img[y0:y1, x0:x1], device, tta=not a.no_tta)
        m_crop = postprocess(prob, a.tau)
        m = paste(m_crop, box, (H, W))
        core = core_mask(m, a.core_frac)
        g = gray(img)

        conf = float(prob[m_crop.astype(bool)].mean()) if m_crop.any() else 0.0
        frac = float(m_crop.mean())
        flags = []
        if not m.any():
            flags.append("empty")
        if conf < a.min_conf:
            flags.append("low_conf")
        if area_lo is not None and not (area_lo <= frac <= area_hi):
            flags.append("odd_area")

        stem = os.path.splitext(n)[0]
        cv2.imwrite(os.path.join(a.out, "masks", stem + ".png"), m * 255)
        gt = read_mask(mask_path(a.masks, n)) if a.masks and os.path.exists(mask_path(a.masks, n)) else None
        ov = overlay(img, m, gt)
        ov = cv2.resize(ov, None, fx=1200 / max(H, W), fy=1200 / max(H, W)) if max(H, W) > 1200 else ov
        cv2.imwrite(os.path.join(a.out, "overlays", stem + ".jpg"), ov)
        rows.append(dict(image=n, median_full=median_intensity(g, m), median_core=median_intensity(g, core),
                         mask_area=int(m.sum()), mask_frac_of_crop=round(frac, 4), mean_prob=round(conf, 4),
                         flag=";".join(flags)))
        if i % 25 == 0 or i == len(names):
            print(f"{i}/{len(names)}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "measurements.csv"), index=False)
    print(f"-> {a.out}/measurements.csv   flagged for review: {(df.flag != '').sum()}")


if __name__ == "__main__":
    main()
