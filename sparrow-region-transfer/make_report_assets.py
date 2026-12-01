"""Turn the experiment folders into the report's tables and figures.

Expects the layout produced by colab_run.ipynb:
  runs/eval_unet_s{seed}/, runs/eval_rand_s{seed}/, runs/eval_base_s{seed}/   (test set)
  runs/abl/tau{t}_s{seed}/, runs/abl/notta_s{seed}/                        (validation set)
  runs/unet_s{seed}/log.csv, runs/inter_annotator.json, runs/pred_all/measurements.csv
Writes runs/report_assets/: tables.tex (rows to paste into Tables 1-3), numbers.txt,
training_curves.pdf, evaluation.pdf (copied from the pooled evaluation), overlays.jpg.

  python make_report_assets.py --runs runs --seeds 0 1 2
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load(d):
    return pd.read_csv(os.path.join(d, "per_image.csv"))


def seed_stats(dirs, col):
    per_seed = [load(d)[col].mean() for d in dirs if os.path.exists(os.path.join(d, "per_image.csv"))]
    return (np.mean(per_seed), np.std(per_seed, ddof=1) if len(per_seed) > 1 else 0.0) if per_seed else (np.nan, np.nan)


def mad(dirs, v):
    vals, rel = [], []
    for d in dirs:
        if not os.path.exists(os.path.join(d, "per_image.csv")):
            continue
        df = load(d)
        m = (df[f"pred_{v}"] - df[f"man_{v}"]).abs().mean()
        vals.append(m)
        rel.append(m / df.man_full.std(ddof=1))
    return np.mean(vals) if vals else np.nan, np.mean(rel) if rel else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    R = a.runs
    out = os.path.join(R, "report_assets")
    os.makedirs(out, exist_ok=True)
    S = a.seeds
    methods = [("PCA ellipse (training-free)", "base"), ("U-Net, random init", "rand"),
               ("U-Net, ImageNet ResNet34 (ours)", "unet")]
    L = ["% ---- Table 1 (segmentation) ----"]
    for name, k in methods:
        dirs = [f"{R}/eval_{k}_s{s}" for s in S]
        dm, ds = seed_stats(dirs, "dice")
        im, is_ = seed_stats(dirs, "iou")
        L.append(f"{name} & {dm:.3f} $\\pm$ {ds:.3f} & {im:.3f} $\\pm$ {is_:.3f} \\\\")
    ia = json.load(open(f"{R}/inter_annotator.json")) if os.path.exists(f"{R}/inter_annotator.json") else {}
    L.append(f"Inter-annotator agreement & {ia.get('dice_mean', np.nan):.3f} & {ia.get('iou_mean', np.nan):.3f} \\\\")
    L.append("% ---- Table 2 (measurement) ----")
    short = {"base": "PCA ellipse", "rand": "U-Net, random init", "unet": "U-Net, pretrained (ours)"}
    for _, k in methods:
        dirs = [f"{R}/eval_{k}_s{s}" for s in S]
        f1, f2 = mad(dirs, "full")
        c1, c2 = mad(dirs, "core")
        L.append(f"{short[k]} & {f1:.2f} & {f2:.2f} & {c1:.2f} & {c2:.2f} \\\\")
    L.append("% ---- Table 3 (ablation, validation) ----")
    for t in (0.3, 0.4, 0.5, 0.6, 0.7):
        dirs = [f"{R}/abl/tau{t}_s{s}" for s in S]
        d, _ = seed_stats(dirs, "dice")
        m, _ = mad(dirs, "full")
        L.append(f"$\\tau = {t}$ & {d:.3f} & {m:.2f} \\\\")
    dirs = [f"{R}/abl/notta_s{s}" for s in S]
    d, _ = seed_stats(dirs, "dice")
    m, _ = mad(dirs, "full")
    L.append(f"without flip TTA & {d:.3f} & {m:.2f} \\\\")
    open(f"{out}/tables.tex", "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    # numbers for the text
    N = []
    pooled = f"{R}/eval_all/summary.json"
    if os.path.exists(pooled):
        sm = json.load(open(pooled))
        for k in ("n_images", "n_specimens", "spearman_dice_vs_manual_darkness", "spearman_p",
                  "repeat_specimens", "repeat_within_specimen_sd_manual", "repeat_within_specimen_sd_pred",
                  "manual_median_sd_across_test"):
            N.append(f"{k}: {sm.get(k)}")
    if ia:
        N.append(f"inter-annotator: n={ia['n_shared']} Dice {ia.get('dice_mean'):.3f}+-{ia.get('dice_sd'):.3f}, "
                 f"|median diff| {ia.get('abs_median_diff_mean'):.2f}")
    mp = f"{R}/pred_all/measurements.csv"
    if os.path.exists(mp):
        mm = pd.read_csv(mp).fillna("")
        N.append(f"all photos measured: {len(mm)}, flagged: {(mm.flag != '').sum()}")
    open(f"{out}/numbers.txt", "w").write("\n".join(N) + "\n")
    print("\n".join(N))

    # training curves
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    for s in S:
        p = f"{R}/unet_s{s}/log.csv"
        if os.path.exists(p):
            lg = pd.read_csv(p)
            ax[0].plot(lg.epoch, lg.train_loss, label=f"split {s}")
            ax[1].plot(lg.epoch, lg.val_dice, label=f"split {s}")
    ax[0].set(xlabel="epoch", ylabel="training loss")
    ax[1].set(xlabel="epoch", ylabel="validation Dice")
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{out}/training_curves.pdf")
    if os.path.exists(f"{R}/eval_all/evaluation.png"):
        import shutil
        shutil.copy(f"{R}/eval_all/evaluation.png", f"{out}/evaluation.png")

    # qualitative: best 2 and worst 4 test images of split 0
    p0 = f"{R}/eval_unet_s{S[0]}/per_image.csv"
    if os.path.exists(p0):
        df = load(f"{R}/eval_unet_s{S[0]}").sort_values("dice")
        pick = list(df.image.iloc[-2:][::-1]) + list(df.image.iloc[:4])
        tiles = []
        for n in pick:
            f = f"{R}/pred_unet_s{S[0]}/overlays/{os.path.splitext(n)[0]}.jpg"
            if os.path.exists(f):
                im = cv2.imread(f)
                h, w = im.shape[:2]
                im = cv2.resize(im, (600, int(600 * h / w)))
                d_ = df[df.image == n].dice.iloc[0]
                cv2.putText(im, f"Dice {d_:.2f}", (10, 35), 0, 1.0, (0, 0, 0), 3)
                tiles.append(im)
        if tiles:
            hh = min(t.shape[0] for t in tiles)
            tiles = [t[:hh] for t in tiles]
            while len(tiles) % 3:
                tiles.append(np.full_like(tiles[0], 255))
            grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
            cv2.imwrite(f"{out}/overlays.jpg", grid)
            open(f"{out}/overlays.txt", "w").write("\n".join(pick) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
