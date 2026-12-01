# Select Once, Find Everywhere: Landmark-Based Region Transfer Across Museum House Sparrow Specimens

CSE 6367 Computer Vision (Fall 2026), University of Texas at Arlington.
Rutuja Dudhagundi and Shaik Faizaanullah.

**Goal:** a researcher draws a region (for example the belly) **once** on one museum House Sparrow photograph,
and the same anatomical region is found automatically on every other photograph.
Measuring plumage darkness inside the regions, as a record of historical soot, is the next stage of the wider project and is not part of this repository.

## How it works

1. **Crop** (`crop.py`): find the specimen against the light background and cut a box around it.
2. **Detect 6 landmarks** (`train_kp.py`, `predict_kp.py`): bill tip, breast, upper and lower wing bend, vent and tail tip,
   with a heatmap network (ImageNet-pretrained ResNet34 encoder and U-Net decoder, as in DeepLabCut / SimpleBaselines).
3. **Align and transfer** (`roi_transfer.py`): fit the similarity transform (Procrustes: rotation, scale, translation) from the
   reference specimen's landmarks to each specimen's landmarks, and move the selected region with it.

## Evaluation

- **Landmarks** (`evaluate_kp.py`): error as % of bill-to-tail length and PCK@5% / PCK@10%, compared with a second annotator.
- **Transferred region** (`evaluate.py`): Dice and IoU against belly regions drawn by hand on unseen specimens.
- **Baselines:** direct coordinate regression (`train_kp.py --head regress`), training-free PCA ellipse (`baseline_ellipse.py`),
  manual landmarks as an upper bound, and the midterm's direct belly segmentation (`train.py`, `predict.py`).
- Specimen-level 70/15/15 splits, repeated with 3 seeds (`kp_prepare.py`).

## Run it

Everything runs in **`colab_keypoints.ipynb`** on a Colab T4 GPU (about 40 minutes). It expects, in `MyDrive/CSE6367/`:
this repository zipped as `belly_seg.zip`, the photographs as `JPEG.zip`, the CVAT exports `rutuja_kp.xml` / `shaik_kp.xml`
(keypoints) and `rutuja_coco.json` (belly masks). Tables and figures for the report are written to `runs/report_assets/`.

Locally:
```bash
pip install -r requirements.txt
python kp_prepare.py --xml annotations/rutuja_kp.xml --meta data/meta.csv --darkness data/draft_stats.csv \
       --masks data/masks --out runs --seeds 0 1 2
python train_kp.py --images data/JPEG --crops runs/crops.csv --kp runs/keypoints.csv \
       --split runs/kp_splits/split_0.csv --head heatmap --out runs/kp_heat_s0
# any region, drawn once on a reference photo, transferred to every photo:
python roi_transfer.py --images data/JPEG --kp runs/kp_pred_all.csv --ref-kp runs/keypoints.csv --masks data/masks \
       --split runs/kp_splits/split_0.csv --only all --ref-image "<reference photo>.jpg" \
       --ref-region "x0,y0,x1,y1" --crops runs/crops.csv --out runs/demo --sheet runs/demo_sheet.jpg
```

## Repository layout

| Path | Contents |
|---|---|
| `*.py` | pipeline, baselines, evaluation, draft generators (`draft_keypoints.py`, `draft_masks.py`) |
| `colab_keypoints.ipynb` | full experiment run |
| `data/meta.csv` | photo → specimen ID (consecutive photos of the same bird matched with ORB + RANSAC) |
| `data/draft_stats.csv` | per-photo plumage tone of the draft belly region, used only to stratify splits |
| `runs/crops.csv` | reviewed crop boxes for the 473 Tring photographs (2 empty frames flagged) |
| `annotations/` | CVAT exports, annotation guides, draft labels and the annotation plan |
| `CSE6367_Final_Report.pdf` | the final report (CVPR 2026 format) |
| `report/` | its LaTeX source |
| `presentation/` | the 10-slide presentation (.pptx) with speaker notes |
| `legacy/` | the midterm's segmentation notebook |

## Data

473 photographs of House Sparrow specimens from the Natural History Museum at Tring, provided by Prof. Shane DuBay.
**The photographs are not included in this repository**; place them in `data/JPEG/`.
