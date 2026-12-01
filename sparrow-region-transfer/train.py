"""Module 2 training: U-Net (ResNet34 encoder) belly segmentation.

Loss  = 0.5 * BCE + 0.5 * soft Dice          (Eqs. 4-5 in the report)
Optim = Adam, lr 1e-4, batch 8, <=100 epochs, early stopping on validation Dice.
Augmentation: flips, rotation +-15 deg, scale 0.9-1.1, translation (image + mask),
plus brightness / contrast / gamma on the image only, so the model cannot use
darkness as a cue. Darkness is never measured on these augmented inputs.

  python train.py --images data/images --masks data/masks --crops runs/crops.csv \
                  --split runs/splits/split_0.csv --out runs/unet_s0
  # baseline: same network, random encoder
  python train.py ... --random-init --out runs/unet_s0_random
"""
import argparse
import json
import os
import time

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common import SIZE, build_model, get_device, load_crops, mask_path, normalise, read_mask, read_rgb, to_net

CACHE_SIDE = 640  # crops are cached at this longer side, a bit above SIZE so scale-aug stays sharp


def load_pair(images, masks, crops, name):
    img = read_rgb(os.path.join(images, name))
    m = read_mask(mask_path(masks, name))
    if m.shape != img.shape[:2]:
        raise ValueError(f"{name}: mask {m.shape} != image {img.shape[:2]}")
    x0, y0, x1, y1 = crops.get(name, (0, 0, img.shape[1], img.shape[0]))
    img, m = img[y0:y1, x0:x1], m[y0:y1, x0:x1]
    s = CACHE_SIDE / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return img, m


class BellyDS(Dataset):
    def __init__(self, names, images, masks, crops, train):
        self.items = [load_pair(images, masks, crops, n) for n in names]
        self.names = names
        self.train = train
        self.aug = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Affine(rotate=(-15, 15), scale=(0.9, 1.1), translate_percent=(-0.05, 0.05),
                     border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.9),
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.8),
            A.RandomGamma(gamma_limit=(70, 150), p=0.5),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, m = self.items[i]
        if self.train:
            r = self.aug(image=img, mask=m)
            img, m = r["image"], r["mask"]
        x, _ = to_net(img)
        y, _ = to_net(m, interp=cv2.INTER_NEAREST)
        return torch.from_numpy(normalise(x)), torch.from_numpy(y[None].astype(np.float32))


def bce_dice_loss(logits, target, lam=0.5, eps=1.0):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (p * target).sum(dims)
    dl = 1 - (2 * inter + eps) / (p.sum(dims) + target.sum(dims) + eps)
    return lam * bce + (1 - lam) * dl.mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    scores = []
    for x, y in loader:
        p = (torch.sigmoid(model(x.to(device))) >= 0.5).float().cpu()
        inter = (p * y).sum((1, 2, 3))
        s = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
        scores += torch.where(s > 0, 2 * inter / s.clamp(min=1), torch.ones_like(s)).tolist()
    return float(np.mean(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--crops", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--random-init", action="store_true", help="baseline: no ImageNet weights")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    split = pd.read_csv(a.split)
    crops = load_crops(a.crops)
    has = lambda n: os.path.exists(mask_path(a.masks, n))
    tr = [n for n in split[split.split == "train"].image if has(n)]
    va = [n for n in split[split.split == "val"].image if has(n)]
    print(f"train {len(tr)}  val {len(va)}  (test held out: {(split.split == 'test').sum()})")

    ds_tr = BellyDS(tr, a.images, a.masks, crops, train=True)
    ds_va = BellyDS(va, a.images, a.masks, crops, train=False)
    dl_tr = DataLoader(ds_tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=len(tr) > a.batch)
    dl_va = DataLoader(ds_va, batch_size=a.batch, shuffle=False, num_workers=a.workers)

    device = get_device()
    model = build_model(pretrained=not a.random_init).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, bad, log = -1.0, 0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = bce_dice_loss(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(x)
        vd = evaluate(model, dl_va, device)
        log.append(dict(epoch=ep, train_loss=tot / len(ds_tr), val_dice=vd, sec=time.time() - t0))
        print(f"ep {ep:3d}  loss {tot / len(ds_tr):.4f}  val Dice {vd:.4f}  ({time.time() - t0:.0f}s)")
        if vd > best:
            best, bad = vd, 0
            torch.save({"state_dict": model.state_dict(), "random_init": a.random_init, "epoch": ep,
                        "val_dice": vd}, os.path.join(a.out, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop at epoch {ep}")
                break
        pd.DataFrame(log).to_csv(os.path.join(a.out, "log.csv"), index=False)
    json.dump(dict(vars(a), best_val_dice=best), open(os.path.join(a.out, "config.json"), "w"), indent=2)
    print(f"best val Dice {best:.4f} -> {a.out}/best.pt")


if __name__ == "__main__":
    main()
