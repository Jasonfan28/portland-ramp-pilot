#05 Make Crops
#downloads the photos picked in step 4 and cuts a corner-facing crop from each
#
#360 panos: renders a normal-looking view aimed at the corner (turned toward the
#corner and tilted down so the curb is in frame). this assumes the center of the pano
#faces the photo's compass heading, so check a few crops by eye the first time
#regular photos: cuts a square around where the corner should be in the frame
#
#run with --sample N to only crop N corners per label (best photo each) for a quick look
#
#output: data/crops/<corner_id>__<image_id>.jpg and data/crops_index.csv

# %%
import argparse
import io
import math
import os

import numpy as np
import pandas as pd
import requests
from common import DATA, OUT
from PIL import Image

# %%
#settings
CROPS = DATA / "crops"
OUT_SIZE = 512  #crop size in pixels

#360 panos
FOV_DEG = 75  #how wide the rendered view is
PITCH_DEG = -18  #tilting down toward the curb

#regular photos
CAMERA_HEIGHT_M = 1.7  #typical car roof / handheld height
WINDOW_M = 8.0  #how much ground the crop should cover around the corner
DROP = 1.4  #curbs sit a bit lower than a level camera predicts (checked by eye)
DEFAULT_FOCAL = 0.8  #focal length (x the long side) when Mapillary has none

# %%
#--sample from the command line (0 = crop every photo)
ap = argparse.ArgumentParser()
ap.add_argument(
    "--sample",
    type=int,
    default=0,
    help="only crop N corners per reference label (best image each), for a quick review",
)
args, _ = ap.parse_known_args()
SAMPLE = args.sample

# %%
#Mapillary token, only used to look up each camera's focal length
token = os.environ.get("MAPILLARY_TOKEN")
if not token:
    print("MAPILLARY_TOKEN not set: using a default focal length, crops will be less accurate")

CROPS.mkdir(exist_ok=True)

# %%
#photo list from step 4
cands = pd.read_csv(DATA / "image_candidates.csv")

#counting spherical cameras as panos too
cands["is_pano"] = cands["is_pano"].astype(bool) | (cands["camera_type"] == "spherical")

print("photos", len(cands))

# %%
#sample mode: the best usable photo for N random corners of each label
if SAMPLE:
    labels = pd.read_csv(OUT / "corners_labeled.csv")
    labels = labels[["corner_id", "label", "ramp_status", "ramp_work_date"]]

    c = cands.merge(labels, on="corner_id")

    #skipping corners where PBOT doesn't know if there's a curb
    c = c[c["label"] != "no_ramp_unknown"]

    #a photo of a ramp corner taken before PBOT built the ramp can't show the ramp
    pre_work = (
        (c["ramp_status"] == "ramp")
        & c["ramp_work_date"].notna()
        & (c["captured_at"] < c["ramp_work_date"])
    )
    c = c[~pre_work]

    #best photo per corner
    best = c.sort_values("score", ascending=False)
    best = best.drop_duplicates("corner_id")

    #N random corners from each label
    parts = []
    for label, g in best.groupby("label"):
        n = min(SAMPLE, len(g))
        parts.append(g.sample(n, random_state=0))
    cands = pd.concat(parts)

    print("sampled photos", len(cands))
    print(cands["label"].value_counts())

# %%
#turning a 360 pano into a normal view
#yaw_deg is how far to turn from the pano's center (positive = right)
def pano_to_view(pano, yaw_deg, pitch_deg=PITCH_DEG, fov_deg=FOV_DEG, size=OUT_SIZE):
    h, w = pano.shape[:2]
    f = (size / 2) / math.tan(math.radians(fov_deg) / 2)

    #a ray for every output pixel: x right, y down, z forward
    u, v = np.meshgrid(
        np.arange(size) - size / 2 + 0.5,
        np.arange(size) - size / 2 + 0.5,
    )
    x = u
    y = v
    z = np.full_like(u, f)

    #tilting the rays down
    p = math.radians(-pitch_deg)
    y2 = y * math.cos(p) + z * math.sin(p)
    z2 = -y * math.sin(p) + z * math.cos(p)

    #turning the rays left/right
    yaw = math.radians(yaw_deg)
    x3 = x * math.cos(yaw) + z2 * math.sin(yaw)
    z3 = -x * math.sin(yaw) + z2 * math.cos(yaw)

    #ray direction -> spot in the pano
    lon = np.arctan2(x3, z3)  #0 at the pano center
    lat = np.arctan2(-y2, np.hypot(x3, z3))
    px = ((lon / (2 * math.pi) + 0.5) * w).astype(int) % w
    py = np.clip(((0.5 - lat / math.pi) * h).astype(int), 0, h - 1)
    return pano[py, px]

# %%
#Mapillary's focal length for a regular photo (default if it has none)
def camera_focal(image_id):
    try:
        r = requests.get(
            f"https://graph.mapillary.com/{image_id}",
            params={"access_token": token, "fields": "camera_parameters"},
            timeout=30,
        )
        params = r.json().get("camera_parameters") or []
        if params:
            return float(params[0])
        return DEFAULT_FOCAL
    except (requests.RequestException, ValueError):
        return DEFAULT_FOCAL

# %%
#cutting a square around the corner in a regular photo
#angle is how far the corner is left/right of center, dist_m is how far away it is
def crop_regular(img, angle, dist_m, focal_norm=DEFAULT_FOCAL):
    h, w = img.shape[:2]
    f = focal_norm * max(w, h)

    #keeping the corner inside the frame
    half_fov = math.degrees(math.atan((w / 2) / f))
    a = math.radians(float(np.clip(angle, -half_fov, half_fov)))

    #where the corner lands in the photo
    cx = w / 2 + f * math.tan(a)
    cy = h / 2 + f * CAMERA_HEIGHT_M / dist_m * DROP  #ground sits below the horizon

    #crop size that covers about WINDOW_M of ground
    side = int(np.clip(f * WINDOW_M / dist_m, 384, 0.9 * h))

    #top-left of the crop, kept inside the photo
    x0 = int(np.clip(cx - side / 2, 0, w - side))
    y0 = int(np.clip(cy - side / 2, 0, h - side))
    return img[y0 : y0 + side, x0 : x0 + side]

# %%
#downloading and cropping every photo (already-made crops are skipped)
rows = []

for c in cands.itertuples():
    out = CROPS / f"{c.corner_id}__{c.image_id}.jpg"

    if not out.exists():
        #downloading the photo (links expire, re-run step 4 if many fail)
        try:
            r = requests.get(c.thumb_2048_url, timeout=60)
            r.raise_for_status()
        except requests.RequestException as e:
            print("skip", c.image_id, e)
            continue

        img = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))

        #how far to turn from the photo's heading to face the corner (-180 to 180)
        heading = c.image_heading if pd.notna(c.image_heading) else 0
        yaw = (c.bearing_to_corner - heading + 180) % 360 - 180

        if c.is_pano:
            crop = pano_to_view(img, yaw)
        else:
            focal = camera_focal(c.image_id) if token else DEFAULT_FOCAL
            crop = crop_regular(img, yaw, c.dist_m, focal)

        Image.fromarray(crop).resize((OUT_SIZE, OUT_SIZE)).save(out, quality=90)

    rows.append({
        "corner_id": c.corner_id,
        "image_id": c.image_id,
        "crop_path": out.relative_to(DATA).as_posix(),
    })

# %%
#saving the list of crops
crops_index = pd.DataFrame(rows)
crops_index.to_csv(DATA / "crops_index.csv", index=False)

print("crops ready", len(crops_index))
