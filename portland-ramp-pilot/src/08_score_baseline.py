"""Step 8: score the zero-shot segmentation baseline against PBOT reference labels.

Per image: Vistas class shares from step 7. Images are dropped when
  - the corner has a ramp on record but the photo predates PBOT's ramp work there, or
  - vehicles cover more than MAX_VEHICLE of the crop (can't see the corner).
Per corner: the max over its usable images.

Two tasks:
  A. ramp vs. no ramp on record, among curbed corners   (score = curb-cut share)
  B. curbed vs. unimproved (no curb)                    (score = curb + sidewalk share)

Outputs: outputs/baseline_metrics.json, outputs/corner_scores.csv,
         outputs/possible_unrecorded_ramps.csv (no ramp on record, model sees a curb cut)
"""

import json

import numpy as np
import pandas as pd
from common import DATA, OUT
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

MAX_VEHICLE = 0.30
CUT_THRESHOLD = 0.001  # corner predicted "ramp" when max curb-cut share exceeds this
CURB_THRESHOLD = (
    0.01  # corner predicted "curbed" when max curb+sidewalk share exceeds this
)

import sys

seg = pd.read_csv(DATA / "seg_fractions.csv").drop_duplicates("crop_path")
if "--from-index" in sys.argv:
    # score only the crops from the last step-5 run (e.g. the stratified --sample run).
    # Note: a stratified sample has equal class counts, so precision here is NOT the
    # precision you'd see city-wide; ROC AUC is unaffected by class balance.
    seg = seg[seg.crop_path.isin(pd.read_csv(DATA / "crops_index.csv").crop_path)]
cand = pd.read_csv(DATA / "image_candidates.csv")[
    ["corner_id", "image_id", "captured_at", "dist_m", "score"]
]
lab = pd.read_csv(OUT / "corners_labeled.csv")
df = seg.merge(cand, on=["corner_id", "image_id"], how="left").merge(
    lab[
        [
            "corner_id",
            "label",
            "ramp_status",
            "curb_status",
            "ramp_work_date",
            "street_a",
            "street_b",
        ]
    ],
    on="corner_id",
)

pre_work = (
    (df.ramp_status == "ramp")
    & df.ramp_work_date.notna()
    & (df.captured_at < df.ramp_work_date)
)
occluded = df.vehicle > MAX_VEHICLE
df["usable"] = ~pre_work & ~occluded
df["curb_any"] = df.curb + df.sidewalk
use = df[df.usable]

corner = (
    use.groupby("corner_id")
    .agg(
        n_images=("image_id", "size"),
        cut_max=("curb_cut", "max"),
        cut_low_max=("curb_cut_low", "max"),
        curb_any_max=("curb_any", "max"),
        newest_image=("captured_at", "max"),
    )
    .reset_index()
    .merge(
        lab[
            ["corner_id", "label", "ramp_status", "curb_status", "street_a", "street_b"]
        ],
        on="corner_id",
    )
)
corner.to_csv(OUT / "corner_scores.csv", index=False)


def evaluate(y, s, thr):
    pred = (s > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(1000):  # bootstrap 95% interval for ROC AUC
        i = rng.integers(0, len(y), len(y))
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


curbed = corner[corner.curb_status == "curb"]
a = evaluate(
    (curbed.ramp_status == "ramp").astype(int).values,
    curbed.cut_max.values,
    CUT_THRESHOLD,
)
known = corner[corner.curb_status.isin(["curb", "no_curb"])]
b = evaluate(
    (known.curb_status == "curb").astype(int).values,
    known.curb_any_max.values,
    CURB_THRESHOLD,
)

# best threshold for task A by F1, for reference
ths = np.unique(np.quantile(curbed.cut_max, np.linspace(0.05, 0.95, 37)))
f1 = []
for t in ths:
    e = evaluate(
        (curbed.ramp_status == "ramp").astype(int).values,
        curbed.cut_max.values,
        float(t),
    )
    f1.append(
        2 * e["precision"] * e["recall"] / max(e["precision"] + e["recall"], 1e-9)
    )
best_t = float(ths[int(np.argmax(f1))])

metrics = {
    "images_segmented": len(df),
    "images_usable": int(df.usable.sum()),
    "dropped_pre_ramp_work": int(pre_work.sum()),
    "dropped_occluded": int((occluded & ~pre_work).sum()),
    "corners_scored": len(corner),
    "corners_total": len(lab),
    "task_A_ramp_vs_no_ramp_on_record": a,
    "task_A_best_f1_threshold": round(best_t, 5),
    "task_A_at_best_threshold": evaluate(
        (curbed.ramp_status == "ramp").astype(int).values, curbed.cut_max.values, best_t
    ),
    "task_B_curbed_vs_unimproved": b,
}
(OUT / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2))

flags = curbed[
    (curbed.ramp_status == "no_ramp") & (curbed.cut_max > best_t)
].sort_values("cut_max", ascending=False)
flags.to_csv(OUT / "possible_unrecorded_ramps.csv", index=False)

print(json.dumps(metrics, indent=2))
print(
    f"\nno-ramp-on-record corners where the model sees a curb cut: {len(flags)}  -> outputs/possible_unrecorded_ramps.csv"
)
