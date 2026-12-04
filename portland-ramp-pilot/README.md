# Portland curb ramp screening — pilot (Montavilla)

Goal: an imagery-based screening tool that pre-fills the curb ramp inventory for an
ADA public right-of-way self-evaluation, so field crews only visit corners the
model flags or is unsure about.

Portland is the training/validation city because PBOT publishes a field-collected
curb ramp inventory. The corner-generation method uses only street centerlines,
so it carries over to cities with no inventory (Gresham, Beaverton, Tigard, ...).

## Pipeline

| Step | Script | Needs | Output |
|---|---|---|---|
| 1 | `src/01_fetch_data.py` | internet | `data/raw.gpkg`: neighborhood, centerlines, PBOT ramps, curbs, corners, sidewalks |
| 2 | `src/02_make_corners.py` | step 1 | `data/corners.gpkg:corners`: one point per intersection corner, from centerlines only |
| 3 | `src/03_label_corners.py` | step 2 | `corners_labeled` layer + `outputs/corners_labeled.csv` |
| 4 | `src/04_select_images.py` | `MAPILLARY_TOKEN` | `data/image_candidates.csv`: up to 4 images per corner |
| 5 | `src/05_make_crops.py` | step 4 | `data/crops/*.jpg`: corner-facing crops |
| 6 | `src/06_make_map.py` | step 3 | `outputs/corner_labels_map.html` |

Run from `src/`: `python 01_fetch_data.py`, then each step in order.
Change the neighborhood in `src/common.py` (`NEIGHBORHOOD`).

## Data sources (PortlandMaps ArcGIS REST, public)

- `Public/PBOT_Sidewalk_Layers/MapServer/46` Curb Ramps (points; `ADAWarnings` Y/N/U = detectable warning surface)
- `.../47` Curbs & Shoulders (lines; `CurbStyle`, `SHOULDER` = no curb)
- `.../49` Corners (polygons; `RampStyle`, `WarningStyle`)
- `Public/Street_Centerlines/MapServer/0` (Metro RLIS centerlines; CFCC A21/A31/A41 kept)
- `Public/Boundaries/MapServer/1` Neighborhoods

## How corners are made (step 2)

Intersections = centerline endpoints where 3+ legs from 2+ named streets meet.
Legs are sorted by bearing; each neighboring pair with a 30–160° gap is a corner
(>160° is the straight side of a T, which has no corner). The point sits on the
bisector at `(half street width + 1.5 m) / sin(gap/2)` from the node.

## Reference labels (step 3)

Each corner owns the wedge between its two legs, out to 25 m. PBOT features in the wedge:

| label | meaning |
|---|---|
| `ramp_with_warning` | ≥1 PBOT ramp, warning surface = Y |
| `ramp_no_or_unknown_warning` | ≥1 PBOT ramp, warning N or U |
| `missing_ramp_curbed` | curbed corner, no PBOT ramp on record |
| `no_curb_unimproved` | only shoulder lines: unimproved street |

### Montavilla results (first run)

1,322 corners at 452 intersections: 588 with a ramp on record (271 with a warning surface),
628 curbed corners with **no ramp on record**, 105 corners on unimproved streets.

**Caveat:** a ramp on record is reliable. "No ramp on record" is not proof of no ramp.
Those corners are mostly local–local intersections, the nearest recorded ramp is a median
76 m away, and 512 of them have `RampStyle = UNKNOWN` in PBOT's corner layer. Some are real
gaps; some are probably not inventoried yet. Hand-check a random sample of ~100 in imagery
before treating them as negatives. That gap is also a selling point for the tool.

## Imagery (steps 4–5, first run)

- Mapillary covers **98% of corners** (1,299 of 1,322); 1,257 corners have 4 candidate images.
- No 360° panos: all regular photos, mostly from an iPhone and a Sony action cam.
- **Old imagery:** median capture year 2018; for 1,079 corners the newest image is from 2018.
- Crops use Mapillary's calibrated focal length (`camera_parameters`) to place the corner in
  the frame. A fixed 90° FOV guess put crops in the sky; see `outputs/sample_crops_sheet.jpg`.
  Roughly 1 in 8 sample crops is unusable (parked car, dashcam hood) → the "can't tell" class.

### Image date vs. label date

PBOT's inventory is current, but most photos are from 2018. Under the CREEC settlement,
171 of 588 ramp corners in Montavilla had ramp work in 2018–2025 (`ramp_work_date`, from
PBOT's yearly "Ensured Ramp" layers). 600 of those corners' candidate images were taken
**before** the work, so they may show no ramp or an old one: drop them from training as
positives. 442 ramp corners keep at least one clean image.

Bonus: pre-construction photos of newly *built* ramps are free hard negatives (same
corner, before vs. after), but only once new builds are separated from upgrades.

Run steps 4–5 with the token set:
`$env:MAPILLARY_TOKEN = "MLY|..."; python 04_select_images.py; python 05_make_crops.py`
(`--sample 8` crops 8 corners per label for a quick look.)

## Zero-shot baseline (steps 7–8, stratified sample)

Model: `facebook/mask2former-swin-large-mapillary-vistas-semantic`, no Portland training.
Per crop it records the pixel share of Vistas classes (Curb Cut, Curb, Sidewalk, Road, vehicles...).
CPU only: ~5.5 s per image, so the full 5,100 images would take ~8 h (use a Colab GPU instead).

Sample: 75 corners per label (300), best post-ramp-work photo per corner. 6 dropped as occluded.
Run: `python 05_make_crops.py --sample 75; python 07_zero_shot_segment.py --from-index --per-corner 1; python 08_score_baseline.py --from-index`

| Task | Score | ROC AUC (95% CI) | At threshold |
|---|---|---|---|
| Curbed vs. unimproved (no curb) | curb + sidewalk share | **0.95** (0.92–0.98) | precision 0.96, recall 0.90 |
| Ramp vs. no ramp on record (curbed corners) | curb-cut share | **0.78** (0.72–0.84) | precision 0.89, recall 0.70 |

Precision here comes from a balanced sample and is not the city-wide figure; AUC is.

What drives the errors (`outputs/review_missed_ramps.jpg`, `outputs/review_unrecorded_ramps.jpg`):
- **Missed ramps** are mostly bad views: fence/wall filling the crop, parked cars, glare,
  dashcam hood, wrong direction. A "can't see the ground" filter (road+sidewalk+curb share)
  only lifts AUC to ~0.80 while dropping 15–30% of photos, so using more photos per corner
  and better aiming matters more than filtering.
- **Ramp-like detections with no ramp on record** (15 in the sample): a few look like real,
  unrecorded ramps (e.g. C00052 appears to have a yellow warning panel); most are rolled curb
  returns the model over-reads. These need a human check either way.

## Full run on Colab (GPU)

Step 7 is ~5.5 s/image on CPU (~8 h for all 5,100 photos). On a free Colab T4 it should take
~20–30 min. Upload `portland-ramp-pilot.zip` (code + data, no crops, no token) to
`colab_full_run.ipynb` in Colab, switch the runtime to T4 GPU, and run the cells top to bottom.
It re-downloads the crops (step 5), segments up to 4 photos per corner (step 7), scores all
corners (step 8), and hands back `results.zip` to unzip into this folder.
Step 7 picks the GPU automatically (`device: cuda` in its first line) and uses fp16 autocast.

## Next steps

1. Run all 4 photos per corner on a GPU (Colab, above) and take the max per corner.
2. Hand-label the ~300 sample crops (ramp / no ramp / can't tell + warning surface) as a clean test set.
3. Fine-tune a small classifier on crops; compare against this baseline's 0.78 AUC.
4. Look at more sample crops; tune `DROP` / `WINDOW_M` in `05_make_crops.py` if needed.
5. Fine-tune a small classifier on PBOT-positive crops + verified negatives; aggregate per corner.
6. Run on a second city with no inventory; estimate field-hours saved.

`outputs/qa_corner_placement.png` shows generated corners vs. PBOT ramps and curbs.
