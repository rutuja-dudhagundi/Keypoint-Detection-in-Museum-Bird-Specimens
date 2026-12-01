"""Test-set evaluation (report Section 4).

Per image: Dice, IoU (original resolution), manual / predicted median gray level
(full and core masks). Summary: mean +- SD of Dice and IoU, MAD (Eq. 3) in gray
levels and relative to the SD of manual medians, Dice-vs-darkness trend (Spearman),
repeatability for specimens photographed more than once.

  python evaluate.py --images data/images --masks data/masks --pred runs/pred_s0 \
                     --split runs/splits/split_0.csv --out runs/eval_s0
  # pool several seeds:
  python evaluate.py --combine runs/eval_s0 runs/eval_s1 runs/eval_s2 --out runs/eval_all
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import core_mask, dice, gray, iou, mask_path, median_intensity, read_mask, read_rgb


def evaluate(a):
    sp = pd.read_csv(a.split)
    test = sp[sp.split == a.part]
    rows = []
    for r in test.itertuples():
        if not os.path.exists(mask_path(a.masks, r.image)):
            continue  # photo has landmarks but no manual belly mask
        stem = os.path.splitext(r.image)[0]
        img = read_rgb(os.path.join(a.images, r.image))
        g = gray(img)
        gt = read_mask(mask_path(a.masks, r.image))
        pr = read_mask(os.path.join(a.pred, "masks", stem + ".png"))
        rows.append(dict(
            image=r.image, specimen_id=r.specimen_id,
            dice=dice(pr, gt), iou=iou(pr, gt),
            man_full=median_intensity(g, gt), pred_full=median_intensity(g, pr),
            man_core=median_intensity(g, core_mask(gt, a.core_frac)),
            pred_core=median_intensity(g, core_mask(pr, a.core_frac)),
        ))
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "per_image.csv"), index=False)
    return df


def summarise(df, out):
    s = {"n_images": int(len(df)), "n_specimens": int(df.specimen_id.nunique())}
    for k in ("dice", "iou"):
        s[f"{k}_mean"], s[f"{k}_sd"] = float(df[k].mean()), float(df[k].std(ddof=1)) if len(df) > 1 else 0.0
    sd_man = float(df.man_full.std(ddof=1)) if len(df) > 1 else float("nan")
    for v in ("full", "core"):
        d = (df[f"pred_{v}"] - df[f"man_{v}"]).abs()
        s[f"mad_{v}_gray"] = float(d.mean())
        s[f"mad_{v}_sd"] = float(d.std(ddof=1)) if len(df) > 1 else 0.0
        s[f"mad_{v}_rel_to_manual_sd"] = float(d.mean() / sd_man) if sd_man and sd_man > 0 else float("nan")
    s["manual_median_sd_across_test"] = sd_man
    if len(df) > 2:
        rho, p = spearmanr(df.man_full, df.dice)
        s["spearman_dice_vs_manual_darkness"], s["spearman_p"] = float(rho), float(p)

    # repeatability: specimens with >1 photo
    rep = df.groupby("specimen_id").filter(lambda x: len(x) > 1)
    if len(rep):
        s["repeat_specimens"] = int(rep.specimen_id.nunique())
        s["repeat_within_specimen_sd_manual"] = float(rep.groupby("specimen_id").man_full.std().mean())
        s["repeat_within_specimen_sd_pred"] = float(rep.groupby("specimen_id").pred_full.std().mean())

    json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].scatter(df.man_full, df.dice, s=14)
    ax[0].set(xlabel="manual-mask median gray level (lower = darker)", ylabel="Dice",
              title="Segmentation quality vs darkness")
    lim = [min(df.man_full.min(), df.pred_full.min()) - 3, max(df.man_full.max(), df.pred_full.max()) + 3]
    ax[1].scatter(df.man_full, df.pred_full, s=14, label="full mask")
    ax[1].scatter(df.man_core, df.pred_core, s=14, marker="x", label="core mask")
    ax[1].plot(lim, lim, "k--", lw=0.8)
    ax[1].set(xlim=lim, ylim=lim, xlabel="median, manual mask", ylabel="median, predicted mask",
              title="Measurement agreement")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "evaluation.png"), dpi=150)
    for k, v in s.items():
        print(f"{k:40s} {v:.4f}" if isinstance(v, float) else f"{k:40s} {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images")
    ap.add_argument("--masks")
    ap.add_argument("--pred")
    ap.add_argument("--split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--core-frac", type=float, default=0.05)
    ap.add_argument("--part", default="test", help="which split partition to evaluate (test, or val for ablations)")
    ap.add_argument("--combine", nargs="+", help="eval folders from several seeds to pool")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.combine:
        dfs = [pd.read_csv(os.path.join(d, "per_image.csv")).assign(run=os.path.basename(d)) for d in a.combine]
        df = pd.concat(dfs, ignore_index=True)
        per_run = df.groupby("run")[["dice", "iou"]].mean()
        per_run.to_csv(os.path.join(a.out, "per_run.csv"))
        print("per-run means:\n", per_run, "\n")
        df["specimen_id"] = df.run + ":" + df.specimen_id.astype(str)
        summarise(df, a.out)
    else:
        summarise(evaluate(a), a.out)


if __name__ == "__main__":
    main()
