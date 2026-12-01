"""Train the landmark detector.

--head heatmap (ours): ResNet34 encoder (ImageNet) + U-Net decoder predicting one heatmap per
    landmark; trained with a spatial-softmax cross-entropy against Gaussian targets on a 128x128
    grid (stride 4), decoded by argmax with sub-pixel refinement. Same idea as DeepLabCut /
    SimpleBaselines: a pretrained ResNet with an upsampling head.
--head regress (baseline): ResNet34 (ImageNet) + global pooling + a linear layer that regresses the
    12 normalised coordinates directly, L1 loss.

Selection metric: mean landmark error on the validation photos as % of bill-to-tail length.

  python train_kp.py --images data/JPEG --crops runs/crops.csv --kp runs/keypoints.csv \
       --split runs/kp_splits/split_0.csv --head heatmap --out runs/kp_heat_s0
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common import SIZE, get_device, load_crops, normalise, read_rgb, to_net
from kp_common import K, KP_NAMES, load_kp_csv

GRID = 128          # heatmap resolution
SIGMA = 2.0         # Gaussian sigma in grid cells (= 8 px at 512)
CACHE_SIDE = 640


def build_kp_model(head, pretrained=True):
    if head == "heatmap":
        import segmentation_models_pytorch as smp
        return smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None,
                        decoder_channels=(256, 128, 64, 32, 16), classes=K)
    import torchvision
    m = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, 2 * K)
    return m


def forward_grid(model, x):
    """heatmap model -> (B,K,GRID,GRID) logits."""
    return F.adaptive_avg_pool2d(model(x), GRID)


def load_item(images, crops, kps, name):
    img = read_rgb(os.path.join(images, name))
    x0, y0, x1, y1 = crops.get(name, (0, 0, img.shape[1], img.shape[0]))
    crop = img[y0:y1, x0:x1]
    kp = kps[name].copy()
    kp[:, 0] -= x0
    kp[:, 1] -= y0
    s = CACHE_SIDE / max(crop.shape[:2])
    if s < 1:
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        kp[:, :2] *= s
    return crop, kp


class KPDS(Dataset):
    def __init__(self, names, images, crops, kps, train):
        self.items = [load_item(images, crops, kps, n) for n in names]
        self.train = train
        self.aug = A.Compose([
            A.Affine(rotate=(-20, 20), scale=(0.85, 1.15), translate_percent=(-0.05, 0.05),
                     border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.9),
            A.RandomBrightnessContrast(0.25, 0.25, p=0.8),
            A.RandomGamma((70, 150), p=0.5),
        ], keypoint_params=A.KeypointParams(format="xy", remove_invisible=False))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, kp = self.items[i]
        xy = kp[:, :2].copy()
        if self.train:
            r = self.aug(image=img, keypoints=xy)
            img, xy = r["image"], np.array(r["keypoints"], np.float32).reshape(K, 2)
        x, lb = to_net(img)
        xy = xy * lb.scale + np.array([lb.pad_x, lb.pad_y])
        vis = kp[:, 2:3].copy()
        inside = ((xy >= 0) & (xy < SIZE)).all(1, keepdims=True)
        vis = vis * inside
        return torch.from_numpy(normalise(x)), torch.from_numpy(np.concatenate([xy, vis], 1).astype(np.float32))


def target_dist(kp, device):
    """(B,K,3) net coords -> (B,K,GRID*GRID) normalised Gaussian targets."""
    g = torch.arange(GRID, device=device, dtype=torch.float32)
    cx = kp[..., 0] * GRID / SIZE - 0.5 + 0.0
    cy = kp[..., 1] * GRID / SIZE - 0.5
    d = (g.view(1, 1, 1, GRID) - cx[..., None, None]) ** 2 + (g.view(1, 1, GRID, 1) - cy[..., None, None]) ** 2
    t = torch.exp(-d / (2 * SIGMA ** 2)).flatten(2)
    return t / t.sum(-1, keepdim=True).clamp(min=1e-8)


def loss_fn(head, out, kp):
    vis = kp[..., 2]
    if head == "heatmap":
        logp = F.log_softmax(out.flatten(2), -1)
        ce = -(target_dist(kp, out.device) * logp).sum(-1)
        return (ce * vis).sum() / vis.sum().clamp(min=1)
    pred = torch.sigmoid(out).view(-1, K, 2) * SIZE
    l1 = (pred - kp[..., :2]).abs().sum(-1) / SIZE
    return (l1 * vis).sum() / vis.sum().clamp(min=1)


def decode_batch(head, out):
    """-> (B,K,3) net coordinates + confidence."""
    if head == "heatmap":
        B = out.shape[0]
        p = F.softmax(out.flatten(2), -1).view(B, K, GRID, GRID).cpu().numpy()
        res = np.zeros((B, K, 3), np.float32)
        for b in range(B):
            for k in range(K):
                m = p[b, k]
                y, x = np.unravel_index(np.argmax(m), m.shape)
                # sub-pixel: local weighted mean in a 5x5 window
                y0, y1, x0, x1 = max(0, y - 2), min(GRID, y + 3), max(0, x - 2), min(GRID, x + 3)
                w = m[y0:y1, x0:x1]
                yy, xx = np.mgrid[y0:y1, x0:x1]
                fx, fy = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
                res[b, k] = [(fx + 0.5) * SIZE / GRID, (fy + 0.5) * SIZE / GRID, w.sum()]
        return res
    pred = (torch.sigmoid(out).view(-1, K, 2) * SIZE).cpu().numpy()
    return np.concatenate([pred, np.ones(pred.shape[:2] + (1,), np.float32)], -1)


def run_model(head, model, x):
    return forward_grid(model, x) if head == "heatmap" else model(x)


@torch.no_grad()
def val_error(head, model, loader, device):
    model.eval()
    errs = []
    for x, kp in loader:
        pr = decode_batch(head, run_model(head, model, x.to(device)))
        kp = kp.numpy()
        for b in range(len(kp)):
            L = np.linalg.norm(kp[b, 0, :2] - kp[b, -1, :2])
            errs.append(np.mean(np.linalg.norm(pr[b, :, :2] - kp[b, :, :2], axis=1)) / max(L, 1) * 100)
    return float(np.mean(errs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--crops", required=True)
    ap.add_argument("--kp", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--head", choices=["heatmap", "regress"], default="heatmap")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random-init", action="store_true", help="no ImageNet weights")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    sp = pd.read_csv(a.split)
    kps = load_kp_csv(a.kp)
    crops = load_crops(a.crops)
    tr = [n for n in sp[sp.split == "train"].image if n in kps]
    va = [n for n in sp[sp.split == "val"].image if n in kps]
    print(f"{a.head}: train {len(tr)}  val {len(va)}")
    dl_tr = DataLoader(KPDS(tr, a.images, crops, kps, True), batch_size=a.batch, shuffle=True,
                       num_workers=a.workers, drop_last=len(tr) > a.batch)
    dl_va = DataLoader(KPDS(va, a.images, crops, kps, False), batch_size=a.batch, num_workers=a.workers)
    device = get_device()
    model = build_kp_model(a.head, pretrained=not a.random_init).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)
    best, bad, log = 1e9, 0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, kp in dl_tr:
            x, kp = x.to(device), kp.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(a.head, run_model(a.head, model, x), kp)
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
            n += len(x)
        ve = val_error(a.head, model, dl_va, device)
        sched.step(ve)
        log.append(dict(epoch=ep, train_loss=tot / max(n, 1), val_error_pct=ve, sec=time.time() - t0))
        print(f"ep {ep:3d}  loss {tot / max(n, 1):.4f}  val error {ve:.2f}% of body length  ({time.time() - t0:.0f}s)", flush=True)
        if ve < best:
            best, bad = ve, 0
            torch.save({"state_dict": model.state_dict(), "head": a.head, "epoch": ep, "val_error_pct": ve},
                       os.path.join(a.out, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop at epoch {ep}")
                break
        pd.DataFrame(log).to_csv(os.path.join(a.out, "log.csv"), index=False)
    json.dump(dict(vars(a), best_val_error_pct=best), open(os.path.join(a.out, "config.json"), "w"), indent=2)
    print(f"best val error {best:.2f}% -> {a.out}/best.pt")


if __name__ == "__main__":
    main()
