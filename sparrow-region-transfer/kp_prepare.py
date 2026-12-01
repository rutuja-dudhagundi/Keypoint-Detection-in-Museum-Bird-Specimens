"""Convert CVAT keypoint exports to one CSV, measure annotator agreement, and make splits.

  python kp_prepare.py --xml rutuja_kp.xml shaik_kp.xml --meta data/meta.csv \
         --darkness data/draft_stats.csv --masks data/masks --out runs --seeds 0 1 2

Writes runs/keypoints.csv (for photos annotated twice, the first file's points are used),
runs/kp_agreement.json (error between the two annotators on shared photos, as % of body length)
and runs/kp_splits/split_<seed>.csv: specimen-level 70/15/15 splits, stratified by darkness and by
whether the photo has a manual belly mask (so every test set can score the transferred region).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from kp_common import KP_NAMES, body_length, read_cvat_points, save_kp_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", nargs="+", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--darkness", required=True, help="CSV with image, draft_median")
    ap.add_argument("--masks", default=None)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sets = [read_cvat_points(x) for x in a.xml]
    for x, s in zip(a.xml, sets):
        print(f"{x}: {len(s)} photos")
    kps = {}
    for s in reversed(sets):
        kps.update(s)  # first file wins on overlap
    save_kp_csv(kps, os.path.join(a.out, "keypoints.csv"))

    # agreement on shared photos
    rep = {"n_shared": 0}
    if len(sets) >= 2:
        shared = sorted(set(sets[0]) & set(sets[1]))
        errs = []
        for n in shared:
            A, B = sets[0][n], sets[1][n]
            L = 0.5 * (body_length(A) + body_length(B))
            errs.append(np.linalg.norm(A[:, :2] - B[:, :2], axis=1) / L * 100)
        if errs:
            E = np.array(errs)
            rep = {"n_shared": len(shared), "mean_error_pct": float(E.mean()),
                   "per_landmark_pct": {k: float(E[:, i].mean()) for i, k in enumerate(KP_NAMES)}}
    json.dump(rep, open(os.path.join(a.out, "kp_agreement.json"), "w"), indent=2)
    print("annotator agreement:", rep)

    meta = pd.read_csv(a.meta).set_index("image").specimen_id.to_dict()
    dark = pd.read_csv(a.darkness).set_index("image").draft_median.to_dict()
    df = pd.DataFrame({"image": sorted(kps)})
    df["specimen_id"] = df.image.map(lambda n: meta.get(n, n))
    df["darkness"] = df.image.map(lambda n: dark.get(n, np.nan))
    df["has_mask"] = df.image.map(lambda n: bool(a.masks) and os.path.exists(
        os.path.join(a.masks, os.path.splitext(n)[0] + ".png")))
    sp = df.groupby("specimen_id").agg(dark=("darkness", "mean"), has_mask=("has_mask", "max")).reset_index()
    sp["dbin"] = pd.qcut(sp.dark.rank(method="first"), min(4, max(1, len(sp) // 8)), labels=False)
    out = os.path.join(a.out, "kp_splits")
    os.makedirs(out, exist_ok=True)
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        assign = {}
        for _, g in sp.groupby(["dbin", "has_mask"]):
            ids = rng.permutation(g.specimen_id.to_numpy())
            n = len(ids)
            n_te = int(round(0.15 * n)) if n >= 4 else (1 if n >= 2 else 0)
            n_va = int(round(0.15 * n)) if n >= 4 else (1 if n >= 3 else 0)
            for i, s in enumerate(ids):
                assign[s] = "test" if i < n_te else "val" if i < n_te + n_va else "train"
        d = df.assign(split=df.specimen_id.map(assign))
        d.to_csv(os.path.join(out, f"split_{seed}.csv"), index=False)
        print(f"seed {seed}:", d.groupby("split").agg(photos=("image", "size"), with_mask=("has_mask", "sum")).to_dict())


if __name__ == "__main__":
    main()
