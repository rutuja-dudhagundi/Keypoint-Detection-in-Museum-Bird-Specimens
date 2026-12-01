# Keypoint annotation: 6 points per photo (about 30 min each)

Same photos as before: Rutuja does `rutuja_images.txt` (53), Shaik does `shaik_images.txt` (51).
The 10 shared photos are on both lists. Annotate them on your own, without comparing; your two versions give the agreement number.

## 1. Set up CVAT (5 min)
1. **Projects → + → Create a new project**, named `Sparrow keypoints`.
2. Add **6 labels**, each of type **Points**, spelled exactly like this:
   `bill_tip`  `breast`  `wing_top`  `wing_bottom`  `vent`  `tail_tip`
3. **Create a new task** in that project and upload the same photos as last time (your `cvat_<name>` folder).
   Use a NEW task, not your belly task: uploading annotations replaces what a task already has.
4. In the task, go to **Actions → Upload annotations → format "CVAT 1.1"** and upload `<name>_drafts_kp.xml`.
   Each photo now shows 6 draft points.

## 2. Fix the points (20–30 s per photo)
Drag each point onto its landmark. The bird lies belly-up with the bill to the LEFT.

| Label | Put it on |
|---|---|
| `bill_tip` | the very tip of the bill (far left) |
| `breast` | the midline of the body where the dark throat patch ends (on females or birds with no patch, just below the throat, where the breast feathers start) |
| `wing_top` | the bend of the wing, the "shoulder", on the **upper** side of the photo |
| `wing_bottom` | the bend of the wing on the **lower** side of the photo |
| `vent` | the vent on the midline, just in front of where the legs and tail start |
| `tail_tip` | the tip of the longest tail feather (far right). It's often under a label: put it where the tip is, even if the label covers it |

Tips:
- Zoom with the scroll wheel; it's faster to place points zoomed in.
- If a landmark really can't be seen, put your best estimate and move on. Don't delete points.
- For both photos of the same bird (consecutive numbers), use the same landmarks.
- **Cmd + S** saves; **F** goes to the next photo.

## 3. Export (2 min)
On the Tasks page, choose **Actions → Export task dataset → "CVAT for images 1.1"**, with Save images OFF.
Unzip the export and rename `annotations.xml` to **`rutuja_kp.xml`** (Shaik: **`shaik_kp.xml`**).
Upload it to Google Drive under `MyDrive/CSE6367/`.

![legend](kp_legend.jpg)
