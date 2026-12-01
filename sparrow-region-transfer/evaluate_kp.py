"""Landmark accuracy on the test photos.

Per photo and landmark: Euclidean error as % of the bill-to-tail length (manual landmarks).
Summary: mean error, per-landmark error, PCK@5% and PCK@10% (share of landmarks within 5% / 10%
of body length).

  python evaluate_kp.py --gt runs/keypoints.csv --pred runs/kp_pred_heat_s0.csv \
       --split runs/kp_splits/split_0.csv --out runs/kpeval_heat_s0
  python evaluate_kp.py --combine runs/kpeval_heat_s0 runs/kpeval_heat_s1 --out runs/kpeval_heat_all
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from kp_common import KP_NAMES, body_length, load_kp_csv


def summarise(df, out):
    E = df[[f"err_{k}" for k in KP_NAMES]].to_numpy()
    s = {"n_photos": int(len(df)), "mean_error_pct": float(E.mean()),
         "pck5": float((E <= 5).mean()), "pck10": float((E <= 10).mean()),
         "per_landmark_pct": {k: float(E[:, i].mean()) for i, k in enumerate(KP_NAMES)}}
    json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(json.dumps(s, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt")
    ap.add_argument("--pred")
    ap.add_argument("--split")
    ap.add_argument("--part", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--combine", nargs="+")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.combine:
        df = pd.concat([pd.read_csv(os.path.join(d, "per_image.csv")).assign(run=os.path.basename(d)) for d in a.combine])
        df.to_csv(os.path.join(a.out, "per_image.csv"), index=False)
        summarise(df, a.out)
        return
    gt, pr = load_kp_csv(a.gt), load_kp_csv(a.pred)
    sp = pd.read_csv(a.split)
    rows = []
    for n in sp[sp.split == a.part].image:
        if n not in gt or n not in pr:
            continue
        L = body_length(gt[n])
        e = np.linalg.norm(gt[n][:, :2] - pr[n][:, :2], axis=1) / L * 100
        rows.append({"image": n, "body_length_px": L, **{f"err_{k}": float(v) for k, v in zip(KP_NAMES, e)}})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "per_image.csv"), index=False)
    summarise(df, a.out)


if __name__ == "__main__":
    main()
