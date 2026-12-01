"""Shared pieces of the belly segmentation pipeline.

Coordinate systems used throughout:
  original : full JPEG as delivered (masks are annotated / measured here)
  crop     : original[y0:y1, x0:x1]  (from crop.py, stored in crops.csv)
  net      : crop resized so its longer side = SIZE, zero-padded to SIZE x SIZE
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

SIZE = 512
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


# --------------------------------------------------------------------------- I/O
def list_images(folder: str) -> list[str]:
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS))


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return (m > 127).astype(np.uint8)


def find_image(folder: str, stem: str) -> str | None:
    for e in IMG_EXTS + tuple(x.upper() for x in IMG_EXTS):
        if os.path.exists(os.path.join(folder, stem + e)):
            return stem + e
    return None


def mask_path(mask_dir: str, image_name: str) -> str:
    return os.path.join(mask_dir, os.path.splitext(image_name)[0] + ".png")


def load_crops(csv_path: str) -> dict[str, tuple[int, int, int, int]]:
    df = pd.read_csv(csv_path)
    return {r.image: (int(r.x0), int(r.y0), int(r.x1), int(r.y1)) for r in df.itertuples()}


# ---------------------------------------------------------------- letterboxing
@dataclass
class Letterbox:
    """Everything needed to undo crop -> net (Eq. 6 in the report)."""
    scale: float
    pad_x: int
    pad_y: int
    crop_w: int
    crop_h: int


def to_net(img: np.ndarray, size: int = SIZE, interp=cv2.INTER_AREA) -> tuple[np.ndarray, Letterbox]:
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    px, py = (size - nw) // 2, (size - nh) // 2
    out = np.zeros((size, size) + img.shape[2:], dtype=img.dtype)
    out[py:py + nh, px:px + nw] = resized
    return out, Letterbox(s, px, py, w, h)


def from_net(prob: np.ndarray, lb: Letterbox) -> np.ndarray:
    """Remove padding and resize a net-space map back to crop size (bilinear)."""
    nw, nh = round(lb.crop_w * lb.scale), round(lb.crop_h * lb.scale)
    inner = prob[lb.pad_y:lb.pad_y + nh, lb.pad_x:lb.pad_x + nw]
    return cv2.resize(inner.astype(np.float32), (lb.crop_w, lb.crop_h), interpolation=cv2.INTER_LINEAR)


def normalise(img_rgb_uint8: np.ndarray) -> np.ndarray:
    x = img_rgb_uint8.astype(np.float32) / 255.0
    return ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)  # CHW


# --------------------------------------------------------------- post-process
def largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask.astype(np.uint8)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (lab == k).astype(np.uint8)


def fill_small_holes(mask: np.ndarray, max_frac: float = 0.005) -> np.ndarray:
    """Fill holes smaller than max_frac of mask area; keep larger gaps (missing feathers)."""
    area = int(mask.sum())
    if area == 0:
        return mask
    inv = (1 - mask).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    out = mask.copy()
    h, w = mask.shape
    for k in range(1, n):
        x, y, bw, bh, a = stats[k]
        touches_border = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches_border and a < max_frac * area:
            out[lab == k] = 1
    return out


def postprocess(prob_crop: np.ndarray, tau: float = 0.5, hole_frac: float = 0.005) -> np.ndarray:
    m = (prob_crop >= tau).astype(np.uint8)
    m = largest_component(m)
    return fill_small_holes(m, hole_frac)


def paste(mask_crop: np.ndarray, box: tuple[int, int, int, int], shape_hw: tuple[int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    full = np.zeros(shape_hw, dtype=np.uint8)
    full[y0:y1, x0:x1] = mask_crop
    return full


def core_mask(mask: np.ndarray, frac: float = 0.05) -> np.ndarray:
    """Erode by `frac` of the mask's equivalent diameter (sqrt(4A/pi))."""
    area = mask.sum()
    if area == 0:
        return mask
    r = max(1, int(round(frac * np.sqrt(4 * area / np.pi))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    eroded = cv2.erode(mask.astype(np.uint8), k)
    return eroded if eroded.sum() > 0 else mask


# ------------------------------------------------------------------ measuring
def gray(img_rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)


def median_intensity(gray_img: np.ndarray, mask: np.ndarray) -> float:
    v = gray_img[mask.astype(bool)]
    return float(np.median(v)) if v.size else float("nan")


def dice(p: np.ndarray, g: np.ndarray) -> float:
    p, g = p.astype(bool), g.astype(bool)
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else 2.0 * (p & g).sum() / s


def iou(p: np.ndarray, g: np.ndarray) -> float:
    p, g = p.astype(bool), g.astype(bool)
    u = (p | g).sum()
    return 1.0 if u == 0 else (p & g).sum() / u


def overlay(img_rgb: np.ndarray, pred: np.ndarray, gt: np.ndarray | None = None) -> np.ndarray:
    """Predicted outline in red, manual outline in green."""
    out = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR).copy()
    t = max(2, max(img_rgb.shape[:2]) // 400)
    for m, col in ((gt, (0, 200, 0)), (pred, (0, 0, 255))):
        if m is None:
            continue
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, col, t)
    return out


# ---------------------------------------------------------------------- model
def build_model(pretrained: bool = True):
    import segmentation_models_pytorch as smp
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet" if pretrained else None,
        decoder_channels=(256, 128, 64, 32, 16),
        in_channels=3,
        classes=1,
    )


def get_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
