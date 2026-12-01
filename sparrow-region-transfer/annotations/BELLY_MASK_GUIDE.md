# Belly annotation: what to do (about 2–3 hours each)

Each of you has about 50 photos: your own half (48 or 46) plus 5 of the 10 shared photos. **Annotate every photo on your list, including all the shared ones that appear on it.**
The shared photos are on **both** lists. That is deliberate: comparing your two versions gives the inter-annotator agreement number for the report.

## 1. Set up CVAT (app.cvat.ai, free account)
1. Create a Project with two labels, both of type **Polygon**:
   - `belly`
   - `exclude`
2. Create a Task in that project, and upload ONLY the JPEGs listed in your `<name>_images.txt`, from the original `JPEG` folder. Keep the original file names; the drafts match on them.
3. Open the task, then go to Actions → **Upload annotations** → format **COCO 1.0** → upload `<name>_drafts_coco.json`.
   Every image now has a red draft polygon labelled `belly`.

## 2. Fix each draft (about 1–2 min per photo)
The draft is only a starting point. It is often wrong at the breast end (it includes the black bib on males) and near the vent and labels.
Drag the polygon points (or delete the polygon and redraw it) so that it follows these rules:

- **Include:** the ventral contour feathers from the lower breast to the vent, bounded on each side by the flanks and the folded wings. Dark or sooty feathers are ALWAYS included.
- **Exclude:** the bib or throat, the head, legs and feet, tail, wings, labels, string, cotton, and background.
- Where feathers are missing and skin or stuffing shows, either keep it outside the polygon or draw an `exclude` polygon over it.
- Where a label or string lies **on** the belly, draw an `exclude` polygon over it.
- If the bird is twisted or on its side, outline only the belly plumage you can actually see. If none is visible, delete the polygon and note the file name.
- Both photos of the same bird (consecutive numbers) should get the same anatomical region.

## 3. Export
Actions → **Export task dataset** → **COCO 1.0** (you do not need to save the images).
Inside the zip, `annotations/instances_default.json` is your result. Rename it `rutuja_coco.json` or `shaik_coco.json` and put it in Drive at `MyDrive/CSE6367/`.

## 4. Then run `colab_run.ipynb`
It converts both exports to masks, merges them, computes your agreement, and runs every experiment.

Files in this folder:
- `<name>_images.txt` – the photos you annotate
- `<name>_drafts_coco.json` – draft polygons to import into CVAT
- `shared_images.txt` – the 10 photos you both annotate
- `annotation_plan.csv` – the full selection (specimen, annotator, draft darkness)
- `<name>_drafts_preview.jpg` – what your drafts look like, so you know what to expect
