"""Tables and figures for the keypoint version of the report and slides.

Reads (layout written by colab_keypoints.ipynb):
  runs/kpeval_{heat,reg}_s{seed}/          landmark accuracy (test)
  runs/eval_roi_{heat,heataff,reg,oracle}_s{seed}/, runs/eval_base_s{seed}/, runs/eval_seg_s{seed}/ (optional)
  runs/kp_agreement.json, runs/kp_heat_s{seed}/log.csv, runs/measure_all/measurements.csv, runs/demo_sheet.jpg
Writes runs/report_assets/: tables.tex, numbers.txt, landmark_errors.pdf, training_curves.pdf,
qualitative.jpg (best and worst test transfers).

  python make_report_assets_kp.py --runs runs --seeds 0 1 2
"""
import argparse
import glob
import json
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kp_common import KP_NAMES


def per_seed(dirs, fn):
    v = [fn(d) for d in dirs if os.path.exists(d)]
    v = [x for x in v if x is not None and not np.isnan(x)]
    return (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0) if v else (np.nan, np.nan)


def kp_stat(key):
    return lambda d: json.load(open(f"{d}/summary.json"))[key] if os.path.exists(f"{d}/summary.json") else None


def roi_stat(col):
    def f(d):
        p = f"{d}/per_image.csv"
        if not os.path.exists(p):
            return None
        df = pd.read_csv(p)
        if col.startswith("mad_"):
            v = col[4:]
            return (df[f"pred_{v}"] - df[f"man_{v}"]).abs().mean()
        if col == "rel":
            return (df.pred_full - df.man_full).abs().mean() / df.man_full.std(ddof=1)
        return df[col].mean()
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    R, S = a.runs, a.seeds
    out = f"{R}/report_assets"
    os.makedirs(out, exist_ok=True)
    f3 = lambda m, s: f"{m:.1f} $\\pm$ {s:.1f}"
    L = ["% ---- Table: landmark accuracy (test, mean over splits) ----"]
    for name, k in (("ResNet34 regression (baseline)", "reg"), ("ResNet34 heatmaps (ours)", "heat")):
        d = [f"{R}/kpeval_{k}_s{s}" for s in S]
        e = per_seed(d, kp_stat("mean_error_pct"))
        p5 = per_seed(d, kp_stat("pck5"))
        p10 = per_seed(d, kp_stat("pck10"))
        L.append(f"{name} & {f3(*e)} & {100 * p5[0]:.0f} & {100 * p10[0]:.0f} \\\\")
    ag = json.load(open(f"{R}/kp_agreement.json")) if os.path.exists(f"{R}/kp_agreement.json") else {}
    L.append(f"Second annotator (n={ag.get('n_shared', 0)}) & {ag.get('mean_error_pct', np.nan):.1f} & -- & -- \\\\")
    L.append("% ---- Table: region transfer vs manual belly masks (test) ----")
    rows = [("PCA ellipse (training-free)", "eval_base"), ("Landmarks from regression, similarity", "eval_roi_reg"),
            ("Landmarks from heatmaps, affine", "eval_roi_heataff"), ("Landmarks from heatmaps, similarity (ours)", "eval_roi_heat"),
            ("Manual landmarks, similarity (upper bound)", "eval_roi_oracle"), ("Direct belly segmentation (U-Net, midterm)", "eval_seg")]
    for name, k in rows:
        d = [f"{R}/{k}_s{s}" for s in S]
        if not any(os.path.exists(x) for x in d):
            continue
        dm = per_seed(d, roi_stat("dice"))
        im = per_seed(d, roi_stat("iou"))
        L.append(f"{name} & {dm[0]:.3f} $\\pm$ {dm[1]:.3f} & {im[0]:.3f} $\\pm$ {im[1]:.3f} \\\\")
    open(f"{out}/tables.tex", "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    # numbers for the text
    N = [f"annotator agreement: {ag}"]
    pooled = f"{R}/eval_roi_heat_all/summary.json"
    if os.path.exists(pooled):
        N.append("pooled region transfer (heatmaps, similarity): " + json.dumps(json.load(open(pooled))))
    kpp = f"{R}/kpeval_heat_all/summary.json"
    if os.path.exists(kpp):
        N.append("pooled landmark accuracy (heatmaps): " + json.dumps(json.load(open(kpp))))
    mp = f"{R}/measure_all/measurements.csv"
    if os.path.exists(mp):
        mm = pd.read_csv(mp)
        N.append(f"region transferred to all photos: {len(mm)} (empty: {(mm.mask_area == 0).sum()})")
    for s in S:
        rj = f"{R}/roi_heat_s{s}/reference.json"
        if os.path.exists(rj):
            N.append(f"split {s} reference: {json.load(open(rj))}")
    open(f"{out}/numbers.txt", "w").write("\n".join(N) + "\n")
    print("\n".join(N))

    # per-landmark error bars
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    w = 0.38
    for j, (k, lab) in enumerate((("reg", "regression"), ("heat", "heatmaps (ours)"))):
        vals = []
        for name in KP_NAMES:
            vals.append(per_seed([f"{R}/kpeval_{k}_s{s}" for s in S],
                                 lambda d: json.load(open(f"{d}/summary.json"))["per_landmark_pct"][name]
                                 if os.path.exists(f"{d}/summary.json") else None)[0])
        ax.bar(np.arange(len(KP_NAMES)) + (j - 0.5) * w, vals, w, label=lab, color=["#B9A27E", "#9E4E1C"][j])
    if ag.get("per_landmark_pct"):
        ax.plot(np.arange(len(KP_NAMES)), [ag["per_landmark_pct"][n] for n in KP_NAMES], "k_", ms=18, mew=2,
                label="second annotator")
    ax.set_xticks(range(len(KP_NAMES)), [n.replace("_", " ") for n in KP_NAMES])
    ax.set_ylabel("error (% body length)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/landmark_errors.pdf")
    fig.savefig(f"{out}/landmark_errors.png", dpi=200)

    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    for s in S:
        p = f"{R}/kp_heat_s{s}/log.csv"
        if os.path.exists(p):
            lg = pd.read_csv(p)
            ax.plot(lg.epoch, lg.val_error_pct, label=f"split {s}")
    ax.set(xlabel="epoch", ylabel="val. error (% body length)", ylim=(0, None))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/training_curves.pdf")
    fig.savefig(f"{out}/training_curves.png", dpi=200)

    # qualitative: 3 best + 3 worst transfers of split S[0]
    p0 = f"{R}/eval_roi_heat_s{S[0]}/per_image.csv"
    if os.path.exists(p0):
        df = pd.read_csv(p0).sort_values("dice")
        pick = list(df.image.iloc[-3:][::-1]) + list(df.image.iloc[:3])
        tiles = []
        for n in pick:
            f = f"{R}/roi_heat_s{S[0]}/overlays/{os.path.splitext(n)[0]}.jpg"
            if os.path.exists(f):
                im = cv2.resize(cv2.imread(f), (600, 400))
                cv2.putText(im, f"Dice {df[df.image == n].dice.iloc[0]:.2f}", (10, 36), 0, 1.0, (0, 0, 0), 3)
                tiles.append(im)
        if tiles:
            while len(tiles) % 3:
                tiles.append(np.full_like(tiles[0], 255))
            cv2.imwrite(f"{out}/qualitative.jpg", np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
    for f in ("demo_sheet.jpg",):
        if os.path.exists(f"{R}/{f}"):
            shutil.copy(f"{R}/{f}", f"{out}/{f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
