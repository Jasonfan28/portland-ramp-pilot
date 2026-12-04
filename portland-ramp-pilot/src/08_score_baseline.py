#08 Score Baseline
#scores the step 7 segmentation against the PBOT reference labels
#
#per photo: the Vistas class shares from step 7. photos are dropped when
#- the corner has a ramp on record but the photo is older than PBOT's ramp work there
#- vehicles cover more than MAX_VEHICLE of the crop (can't see the corner)
#per corner: the max over its usable photos
#
#two tasks:
#A. ramp vs. no ramp on record, among curbed corners  (score = curb cut share)
#B. curbed vs. unimproved (no curb)                   (score = curb + sidewalk share)
#
#run with --from-index to only score the crops from the last step 5 run
#(note: a --sample run has equal counts per label, so precision there is NOT what
#you'd see city-wide; ROC AUC is not affected by that)
#
#outputs: outputs/baseline_metrics.json, outputs/corner_scores.csv,
#outputs/possible_unrecorded_ramps.csv (no ramp on record, but the model sees a curb cut)

# %%
import json
import sys

import numpy as np
import pandas as pd
from common import DATA, OUT
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

# %%
#settings
MAX_VEHICLE = 0.30  #drop photos where cars cover more than 30% of the crop
CUT_THRESHOLD = 0.001  #corner counts as "ramp" when its max curb cut share is above this
CURB_THRESHOLD = 0.01  #corner counts as "curbed" when its max curb + sidewalk share is above this
FROM_INDEX = "--from-index" in sys.argv

# %%
#segmentation results from step 7
seg = pd.read_csv(DATA / "seg_fractions.csv")
seg = seg.drop_duplicates("crop_path")

#only the crops from the last step 5 run
if FROM_INDEX:
    crops_index = pd.read_csv(DATA / "crops_index.csv")
    seg = seg[seg["crop_path"].isin(crops_index["crop_path"])]

print("segmented photos", len(seg))

# %%
#photo info from step 4 and corner labels from step 3
cand = pd.read_csv(DATA / "image_candidates.csv")
cand = cand[["corner_id", "image_id", "captured_at", "dist_m", "score"]]

lab = pd.read_csv(OUT / "corners_labeled.csv")
lab_cols = [
    "corner_id",
    "label",
    "ramp_status",
    "curb_status",
    "ramp_work_date",
    "street_a",
    "street_b",
]

# %%
#joining them onto each photo
df = seg.merge(cand, on=["corner_id", "image_id"], how="left")
df = df.merge(lab[lab_cols], on="corner_id")

print(df.head())

# %%
#dropping photos that can't show the right answer
#taken before PBOT built the ramp
pre_work = (
    (df["ramp_status"] == "ramp")
    & df["ramp_work_date"].notna()
    & (df["captured_at"] < df["ramp_work_date"])
)

#blocked by cars
occluded = df["vehicle"] > MAX_VEHICLE

df["usable"] = ~pre_work & ~occluded

print("usable photos", df["usable"].sum(), "of", len(df))

# %%
#curb or sidewalk share together
df["curb_any"] = df["curb"] + df["sidewalk"]

# %%
#one row per corner: the highest share across its usable photos
use = df[df["usable"]]

corner = use.groupby("corner_id").agg(
    n_images=("image_id", "size"),
    cut_max=("curb_cut", "max"),
    cut_low_max=("curb_cut_low", "max"),
    curb_any_max=("curb_any", "max"),
    newest_image=("captured_at", "max"),
)
corner = corner.reset_index()

#adding the labels back on
corner = corner.merge(
    lab[["corner_id", "label", "ramp_status", "curb_status", "street_a", "street_b"]],
    on="corner_id",
)

corner.to_csv(OUT / "corner_scores.csv", index=False)

print("corners scored", len(corner))

# %%
#scoring one task
#y = true answer (1 or 0), s = model score, thr = cutoff for calling it a 1
def evaluate(y, s, thr):
    pred = (s > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    #bootstrap 95% interval for ROC AUC
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        #needs both classes in the resample
        if 0 < y[i].sum() < len(i):
            boots.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    return {
        "n": len(y),
        "positives": int(y.sum()),
        "roc_auc": round(float(roc_auc_score(y, s)), 3),
        "roc_auc_95ci": [round(float(lo), 3), round(float(hi), 3)],
        "avg_precision": round(float(average_precision_score(y, s)), 3),
        "base_rate": round(float(y.mean()), 3),
        "threshold": thr,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "precision": round(tp / max(tp + fp, 1), 3),
        "recall": round(tp / max(tp + fn, 1), 3),
    }

# %%
#task A: ramp vs. no ramp on record, curbed corners only
curbed = corner[corner["curb_status"] == "curb"]
y_a = (curbed["ramp_status"] == "ramp").astype(int).values
s_a = curbed["cut_max"].values

a = evaluate(y_a, s_a, CUT_THRESHOLD)
print(a)

# %%
#task B: curbed vs. no curb, corners where PBOT knows
known = corner[corner["curb_status"].isin(["curb", "no_curb"])]
y_b = (known["curb_status"] == "curb").astype(int).values
s_b = known["curb_any_max"].values

b = evaluate(y_b, s_b, CURB_THRESHOLD)
print(b)

# %%
#finding the task A cutoff with the best F1, for reference
#trying 37 cutoffs spread across the scores
ths = np.unique(np.quantile(curbed["cut_max"], np.linspace(0.05, 0.95, 37)))

f1 = []
for t in ths:
    e = evaluate(y_a, s_a, float(t))
    p = e["precision"]
    r = e["recall"]
    f1.append(2 * p * r / max(p + r, 1e-9))

best_t = float(ths[int(np.argmax(f1))])
a_best = evaluate(y_a, s_a, best_t)

print("best threshold", best_t)
print(a_best)

# %%
#saving the metrics
metrics = {
    "images_segmented": len(df),
    "images_usable": int(df["usable"].sum()),
    "dropped_pre_ramp_work": int(pre_work.sum()),
    "dropped_occluded": int((occluded & ~pre_work).sum()),
    "corners_scored": len(corner),
    "corners_total": len(lab),
    "task_A_ramp_vs_no_ramp_on_record": a,
    "task_A_best_f1_threshold": round(best_t, 5),
    "task_A_at_best_threshold": a_best,
    "task_B_curbed_vs_unimproved": b,
}
(OUT / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2))

print(json.dumps(metrics, indent=2))

# %%
#corners with no ramp on record where the model sees a curb cut (worth a look)
flags = curbed[(curbed["ramp_status"] == "no_ramp") & (curbed["cut_max"] > best_t)]
flags = flags.sort_values("cut_max", ascending=False)
flags.to_csv(OUT / "possible_unrecorded_ramps.csv", index=False)

print("possible unrecorded ramps", len(flags))
