"""Shared pieces for the keypoint (landmark) pipeline.

Landmarks, defined for the Tring photographs (specimen belly-up, bill to the left):
  bill_tip     tip of the bill
  breast       midline point where the throat/bib ends and the breast begins
  wing_top     bend of the wing on the upper side of the image (the "shoulder")
  wing_bottom  bend of the wing on the lower side of the image
  vent         the vent (cloaca), on the midline
  tail_tip     tip of the longest tail feather
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import cv2
import numpy as np

KP_NAMES = ["bill_tip", "breast", "wing_top", "wing_bottom", "vent", "tail_tip"]
K = len(KP_NAMES)


def read_cvat_points(xml_path: str) -> dict[str, np.ndarray]:
    """CVAT for images 1.1 export -> {image file name: (K,3) array of x, y, visible}."""
    root = ET.parse(xml_path).getroot()
    out = {}
    for im in root.iter("image"):
        arr = np.zeros((K, 3), np.float32)
        for p in im.iter("points"):
            lab = p.get("label")
            if lab not in KP_NAMES:
                continue
            xy = p.get("points").split(";")[0].split(",")
            arr[KP_NAMES.index(lab)] = [float(xy[0]), float(xy[1]), 1.0]
        if arr[:, 2].sum() > 0:
            out[os.path.basename(im.get("name"))] = arr
    return out


def save_kp_csv(kps: dict[str, np.ndarray], path: str):
    import pandas as pd
    rows = []
    for n, a in kps.items():
        r = {"image": n}
        for i, k in enumerate(KP_NAMES):
            r[f"{k}_x"], r[f"{k}_y"], r[f"{k}_v"] = float(a[i, 0]), float(a[i, 1]), int(a[i, 2])
        rows.append(r)
    pd.DataFrame(rows).to_csv(path, index=False)


def load_kp_csv(path: str) -> dict[str, np.ndarray]:
    import pandas as pd
    df = pd.read_csv(path)
    out = {}
    for r in df.itertuples(index=False):
        d = r._asdict()
        out[d["image"]] = np.array([[d[f"{k}_x"], d[f"{k}_y"], d[f"{k}_v"]] for k in KP_NAMES], np.float32)
    return out


def body_length(kp: np.ndarray) -> float:
    """Bill tip to tail tip distance, used to normalise errors."""
    return float(np.linalg.norm(kp[KP_NAMES.index("bill_tip"), :2] - kp[KP_NAMES.index("tail_tip"), :2]))


def heatmaps(kp_net: np.ndarray, size: int, out: int, sigma: float) -> np.ndarray:
    """(K,3) keypoints in net coordinates -> (K,out,out) Gaussian heatmaps at stride size/out."""
    s = out / size
    ys, xs = np.mgrid[0:out, 0:out].astype(np.float32)
    hm = np.zeros((K, out, out), np.float32)
    for i, (x, y, v) in enumerate(kp_net):
        if v > 0:
            hm[i] = np.exp(-((xs - x * s) ** 2 + (ys - y * s) ** 2) / (2 * (sigma * s) ** 2))
    return hm


def decode(hm: np.ndarray, size: int) -> np.ndarray:
    """(K,h,w) heatmaps -> (K,3) net coordinates with sub-pixel refinement; 3rd column = peak value."""
    k, h, w = hm.shape
    out = np.zeros((k, 3), np.float32)
    for i in range(k):
        m = hm[i]
        y, x = np.unravel_index(np.argmax(m), m.shape)
        dx = 0.25 * np.sign(m[y, min(x + 1, w - 1)] - m[y, max(x - 1, 0)])
        dy = 0.25 * np.sign(m[min(y + 1, h - 1), x] - m[max(y - 1, 0), x])
        out[i] = [(x + dx + 0.5) * size / w - 0.5, (y + dy + 0.5) * size / h - 0.5, m[y, x]]
    return out


def similarity(src: np.ndarray, dst: np.ndarray, affine: bool = False) -> np.ndarray:
    """2x3 transform mapping src (N,2) onto dst (N,2): similarity (4 DoF, Procrustes) or full affine."""
    src, dst = src.astype(np.float32), dst.astype(np.float32)
    if affine:
        M, _ = cv2.estimateAffine2D(src, dst, method=cv2.LMEDS)
    else:
        M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    return M


def warp_mask(mask: np.ndarray, M: np.ndarray, shape_hw) -> np.ndarray:
    """Warp a binary mask from the reference image into a target image (by its contour, fast at 8k)."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(shape_hw, np.uint8)
    for c in cs:
        pts = c.reshape(-1, 2).astype(np.float32)
        w = pts @ M[:, :2].T + M[:, 2]
        cv2.fillPoly(out, [np.round(w).astype(np.int32)], 1)
    return out
