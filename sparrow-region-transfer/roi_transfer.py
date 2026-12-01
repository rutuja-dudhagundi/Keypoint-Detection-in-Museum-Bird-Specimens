"""Landmark-based registration and region-of-interest transfer, then darkness measurement.

1. Reference: among TRAINING photos that have both manual landmarks and a manual belly mask, pick
   the one whose belly region, transferred with the MANUAL landmarks, best matches the other
   training masks (mean Dice). Its belly outline is the region defined once on the reference.
2. For every target photo, estimate the transform reference landmarks -> target landmarks
   (similarity = rotation + scale + translation, the Procrustes fit, as in the proposal;
   --affine for a full affine fit) and warp the reference region onto the target.
3. Measure the median gray level of the original pixels inside the transferred region
   (full and eroded core), as in predict.py.

Writes <out>/masks/*.png, <out>/overlays/*.jpg and <out>/measurements.csv, so evaluate.py can score it.

  python roi_transfer.py --images data/JPEG --kp runs/kp_pred_heat_s0.csv --ref-kp runs/keypoints.csv \
       --masks data/masks --split runs/kp_splits/split_0.csv --out runs/roi_heat_s0
"""
import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd

from common import core_mask, dice, gray, mask_path, median_intensity, overlay, read_mask, read_rgb
from kp_common import KP_NAMES, load_kp_csv, similarity, warp_mask


def choose_reference(train, kps, masks_dir, affine, scale=0.125):
    """Return the training photo whose region transfers best to the other training photos."""
    small = {}
    for n in train:
        m = read_mask(mask_path(masks_dir, n))
        small[n] = cv2.resize(m, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    best, best_s = None, -1
    for r in train:
        sc = []
        for t in train:
            if t == r:
                continue
            M = similarity(kps[r][:, :2] * scale, kps[t][:, :2] * scale, affine)
            if M is None:
                continue
            sc.append(dice(warp_mask(small[r], M, small[t].shape), small[t]))
        if sc and np.mean(sc) > best_s:
            best, best_s = r, float(np.mean(sc))
    return best, best_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--kp", required=True, help="landmarks of the target photos (predicted or manual)")
    ap.add_argument("--ref-kp", required=True, help="MANUAL landmarks, used to choose the reference")
    ap.add_argument("--masks", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="test", help="test / val / all")
    ap.add_argument("--affine", action="store_true")
    ap.add_argument("--core-frac", type=float, default=0.05)
    ap.add_argument("--no-overlays", action="store_true")
    ap.add_argument("--ref-image", default=None,
                    help="use THIS photo as the reference instead of choosing one (needs its manual landmarks)")
    ap.add_argument("--ref-region", default=None,
                    help="the area selected on --ref-image: a mask PNG, a rectangle 'x0,y0,x1,y1' or a polygon "
                         "'x1,y1;x2,y2;...' in original pixels. Default: that photo's manual belly mask")
    ap.add_argument("--crops", default=None, help="crops.csv: overlays are cut to the bird")
    ap.add_argument("--sheet", default=None, help="write a contact sheet of the transferred area on every photo")
    a = ap.parse_args()
    sp = pd.read_csv(a.split)
    ref_kps = load_kp_csv(a.ref_kp)
    kps = load_kp_csv(a.kp)
    has = lambda n: os.path.exists(mask_path(a.masks, n))
    if a.ref_image:
        ref, s = a.ref_image, float("nan")
        H0, W0 = read_rgb(os.path.join(a.images, ref)).shape[:2]
        if a.ref_region is None:
            ref_mask = read_mask(mask_path(a.masks, ref))
        elif a.ref_region.lower().endswith(".png"):
            ref_mask = read_mask(a.ref_region)
        else:
            ref_mask = np.zeros((H0, W0), np.uint8)
            if ";" in a.ref_region:
                poly = np.array([[float(v) for v in p.split(",")] for p in a.ref_region.split(";")], np.int32)
                cv2.fillPoly(ref_mask, [poly], 1)
            else:
                x0, y0, x1, y1 = [int(float(v)) for v in a.ref_region.split(",")]
                ref_mask[y0:y1, x0:x1] = 1
        print(f"reference {ref}, user-selected region of {int(ref_mask.sum())} px")
    else:
        train = [n for n in sp[sp.split == "train"].image if n in ref_kps and has(n)]
        ref, s = choose_reference(train, ref_kps, a.masks, a.affine)
        print(f"reference {ref} (mean train Dice of transfer {s:.3f}, from {len(train)} candidates)")
        ref_mask = read_mask(mask_path(a.masks, ref))
    ref_pts = ref_kps[ref][:, :2]

    targets = list(kps) if a.only == "all" else [n for n in sp[sp.split == a.only].image if n in kps]
    if a.sheet and ref in kps and ref not in targets:
        targets = [ref] + targets  # show the reference itself on the contact sheet
    os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
    if not a.no_overlays:
        os.makedirs(os.path.join(a.out, "overlays"), exist_ok=True)
    from common import load_crops
    crops = load_crops(a.crops) if a.crops else {}
    rows = []
    for i, n in enumerate(targets, 1):
        img = read_rgb(os.path.join(a.images, n))
        H, W = img.shape[:2]
        M = similarity(ref_pts, kps[n][:, :2], a.affine)
        m = warp_mask(ref_mask, M, (H, W)) if M is not None else np.zeros((H, W), np.uint8)
        stem = os.path.splitext(n)[0]
        cv2.imwrite(os.path.join(a.out, "masks", stem + ".png"), m * 255)
        g = gray(img)
        conf = float(np.mean(kps[n][:, 2]))
        rows.append(dict(image=n, median_full=median_intensity(g, m), median_core=median_intensity(g, core_mask(m, a.core_frac)),
                         mask_area=int(m.sum()), kp_confidence=round(conf, 4), flag="empty" if not m.any() else ""))
        if not a.no_overlays:
            gt = read_mask(mask_path(a.masks, n)) if has(n) else None
            ov = overlay(img, m, gt)
            r = max(10, W // 250)
            for (x, y, _) in kps[n]:
                cv2.circle(ov, (int(x), int(y)), r, (255, 120, 0), -1)  # landmarks (blue)
            if n in crops:
                x0, y0, x1, y1 = crops[n]
                ov = ov[y0:y1, x0:x1]
            sc = 1200 / max(ov.shape[:2])
            cv2.imwrite(os.path.join(a.out, "overlays", stem + ".jpg"), cv2.resize(ov, None, fx=sc, fy=sc))
        if i % 50 == 0:
            print(i, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "measurements.csv"), index=False)
    if a.sheet and not a.no_overlays:
        tiles = []
        for n in [ref] + [t for t in targets if t != ref][:23]:
            f = os.path.join(a.out, "overlays", os.path.splitext(n)[0] + ".jpg")
            if os.path.exists(f):
                im = cv2.resize(cv2.imread(f), (480, 320))
                cv2.putText(im, "REFERENCE" if n == ref else n.replace("Tring_HOSP", "").strip(" ,.jpg"),
                            (8, 28), 0, 0.8, (0, 0, 0), 2)
                tiles.append(im)
        while len(tiles) % 4:
            tiles.append(np.full_like(tiles[0], 255))
        cv2.imwrite(a.sheet, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    json.dump({"reference": ref, "reference_train_dice": s, "affine": a.affine},
              open(os.path.join(a.out, "reference.json"), "w"), indent=2)
    print(f"{len(rows)} photos -> {a.out}")


if __name__ == "__main__":
    main()
