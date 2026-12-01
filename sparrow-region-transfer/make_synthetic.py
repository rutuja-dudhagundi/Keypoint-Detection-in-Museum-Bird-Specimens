"""Tiny synthetic dataset for smoke-testing the pipeline (not real birds).

  python make_synthetic.py --out data_synth --n 30
"""
import argparse
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synth")
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    os.makedirs(f"{a.out}/images", exist_ok=True)
    os.makedirs(f"{a.out}/masks", exist_ok=True)
    for i in range(a.n):
        spec = i // 2 if i < 10 else i  # first 10 images: 5 specimens photographed twice
        H, W = 1000, 1500
        img = np.full((H, W, 3), rng.integers(215, 240), np.uint8)
        img = (img + rng.normal(0, 3, img.shape)).clip(0, 255).astype(np.uint8)
        cx, cy = W // 2 + rng.integers(-150, 150), H // 2 + rng.integers(-80, 80)
        ang = float(rng.uniform(-20, 20))
        L, R = int(rng.integers(330, 420)), int(rng.integers(110, 150))
        cv2.ellipse(img, (cx, cy), (L, R), ang, 0, 360, (70, 90, 120), -1)            # body
        cv2.circle(img, (int(cx + (L + 30) * np.cos(np.radians(ang))),
                         int(cy + (L + 30) * np.sin(np.radians(ang)))), 55, (60, 80, 110), -1)  # head
        dark = int(rng.integers(90, 200))                                               # belly darkness
        m = np.zeros((H, W), np.uint8)
        cv2.ellipse(m, (cx, cy), (int(L * 0.55), int(R * 0.7)), ang, 0, 360, 1, -1)
        belly = np.array([dark, dark, int(dark * 0.95)], np.uint8)
        img[m.astype(bool)] = belly
        img = (img + rng.normal(0, 6, img.shape)).clip(0, 255).astype(np.uint8)
        tx, ty = cx - L - 120, cy + R + 40                                              # tag + string
        cv2.rectangle(img, (tx, ty), (tx + 140, ty + 60), (245, 245, 235), -1)
        cv2.rectangle(img, (tx, ty), (tx + 140, ty + 60), (80, 80, 80), 2)
        cv2.line(img, (tx + 140, ty), (cx - L + 40, cy + 30), (150, 150, 150), 2)
        name = f"SPEC{spec:03d}_{i}"
        cv2.imwrite(f"{a.out}/images/{name}.jpg", img)
        cv2.imwrite(f"{a.out}/masks/{name}.png", m * 255)
    print(f"wrote {a.n} images to {a.out}")


if __name__ == "__main__":
    main()
