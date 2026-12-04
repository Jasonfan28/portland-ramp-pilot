#04 Select Images
#finds Mapillary street photos that look at each corner
#
#needs a free Mapillary token in the MAPILLARY_TOKEN environment variable
#(mapillary.com -> Dashboard -> Developers -> register an application -> client token)
#
#how it works:
#one API call per intersection pulls every photo within SEARCH_M of the node
#a photo counts for a corner when the camera is MIN_D to MAX_D meters away and
#the corner is inside its view (always true for 360 panos)
#each photo gets a score for distance, viewing angle and how recent it is,
#and the best IMAGES_PER_CORNER are kept (from different drives where possible)
#
#output: data/image_candidates.csv

# %%
import math
import os
import sys
import time
from datetime import UTC, datetime

import geopandas as gpd
import pandas as pd
import requests
from common import CORNERS_GPKG, DATA, WORK_CRS
from pyproj import Transformer

# %%
#settings
SEARCH_M = 45  #search radius around each intersection
MIN_D = 4.0  #closest a camera can be to the corner
MAX_D = 35.0  #farthest a camera can be from the corner
HALF_FOV = 40.0  #assumed half field of view for regular (non-pano) photos
IMAGES_PER_CORNER = 4
API = "https://graph.mapillary.com/images"
FIELDS = (
    "id,computed_geometry,geometry,compass_angle,computed_compass_angle,"
    "captured_at,is_pano,camera_type,sequence,thumb_2048_url,width,height"
)

# %%
#Mapillary token
token = os.environ.get("MAPILLARY_TOKEN")
if not token:
    sys.exit("Set MAPILLARY_TOKEN first (see the notes at the top of this file).")

# %%
#labeled corners from step 3
corners = gpd.read_file(CORNERS_GPKG, layer="corners_labeled")

#converters between meters (UTM) and lat/lon
to_ll = Transformer.from_crs(WORK_CRS, 4326, always_xy=True)
to_m = Transformer.from_crs(4326, WORK_CRS, always_xy=True)

now = datetime.now(UTC)

print("corners", len(corners))
print("intersections", corners["intersection_id"].nunique())

# %%
#asking Mapillary for every photo inside a lat/lon box
def fetch_images(lon, lat, d_lon, d_lat):
    params = {
        "access_token": token,
        "fields": FIELDS,
        "limit": 500,
        "bbox": f"{lon - d_lon},{lat - d_lat},{lon + d_lon},{lat + d_lat}",
    }

    #trying up to 4 times, waiting a bit longer each time
    for attempt in range(4):
        r = requests.get(API, params=params, timeout=60)
        if r.status_code == 200:
            return r.json().get("data", [])
        if r.status_code in (401, 403):
            sys.exit(f"Mapillary rejected the token ({r.status_code}): {r.text[:200]}")
        time.sleep(3 * (attempt + 1))
    r.raise_for_status()

# %%
#adding the camera position in meters, its heading and the capture date to each photo
#photos with no location are dropped
def prepare_images(images):
    out = []
    for im in images:
        g = im.get("computed_geometry") or im.get("geometry")
        if not g:
            continue

        x, y = to_m.transform(*g["coordinates"])
        heading = im.get("computed_compass_angle", im.get("compass_angle"))
        captured = datetime.fromtimestamp(im["captured_at"] / 1000, tz=UTC)

        im = dict(im)
        im["_x"] = x
        im["_y"] = y
        im["_heading"] = heading
        im["_captured"] = captured
        out.append(im)
    return out

# %%
#scoring a photo from 0 to about 1
#best around 10-15m away, facing the corner, and recent
#panos get a small bonus since they always see the corner
def score_image(dist, angle, age_years, is_pano):
    s_dist = math.exp(-(((dist - 12.0) / 10.0) ** 2))

    if is_pano:
        s_ang = 1.0
    else:
        s_ang = max(0.0, 1 - angle / HALF_FOV)

    s_age = math.exp(-age_years / 4.0)

    pano_bonus = 0.05 if is_pano else 0
    return round(0.45 * s_dist + 0.3 * s_ang + 0.25 * s_age + pano_bonus, 4)

# %%
#picking the best photos for one corner
def pick_images(corner, images):
    cx = corner.geometry.x
    cy = corner.geometry.y

    #every photo that can see the corner
    cands = []
    for im in images:
        x = im["_x"]
        y = im["_y"]
        heading = im["_heading"]

        #distance from camera to corner
        dist = math.hypot(cx - x, cy - y)
        if dist < MIN_D or dist > MAX_D:
            continue

        #compass direction from camera to corner
        b = math.degrees(math.atan2(cx - x, cy - y)) % 360

        #how far off center the corner is in the photo (180 if no heading)
        if heading is not None:
            angle = abs((b - heading + 180) % 360 - 180)
        else:
            angle = 180

        #regular photos have to be pointing at the corner, panos see everything
        is_pano = bool(im.get("is_pano")) or im.get("camera_type") == "spherical"
        if not is_pano and angle > HALF_FOV:
            continue

        age = (now - im["_captured"]).days / 365.25

        cands.append({
            "corner_id": corner.corner_id,
            "image_id": im["id"],
            "sequence": im.get("sequence"),
            "is_pano": is_pano,
            "camera_type": im.get("camera_type"),
            "dist_m": round(dist, 1),
            "bearing_to_corner": round(b, 1),
            "image_heading": None if heading is None else round(heading, 1),
            "angle_off_center": round(angle, 1),
            "captured_at": im["_captured"].date().isoformat(),
            "thumb_2048_url": im.get("thumb_2048_url"),
            "width": im.get("width"),
            "height": im.get("height"),
            "score": score_image(dist, angle, age, is_pano),
        })

    #best score first
    cands = sorted(cands, key=lambda c: -c["score"])

    #first pass: one photo per sequence (different drives / dates)
    picked = []
    seqs = set()
    for c in cands:
        if c["sequence"] not in seqs:
            picked.append(c)
            seqs.add(c["sequence"])
        if len(picked) == IMAGES_PER_CORNER:
            break

    #second pass: fill up with the next best if there weren't enough sequences
    if len(picked) < IMAGES_PER_CORNER:
        for c in cands:
            if c not in picked:
                picked.append(c)
            if len(picked) == IMAGES_PER_CORNER:
                break

    return picked

# %%
#going through every intersection (this takes a while)
rows = []
n_with = 0  #corners with at least one photo

groups = list(corners.groupby("intersection_id"))

for i, (iid, grp) in enumerate(groups, 1):
    #intersection node in meters and in lat/lon
    nx = grp["node_x"].iloc[0]
    ny = grp["node_y"].iloc[0]
    lon, lat = to_ll.transform(nx, ny)

    #how many degrees SEARCH_M meters is at this spot
    lon2, lat2 = to_ll.transform(nx + SEARCH_M, ny + SEARCH_M)

    images = fetch_images(lon, lat, lon2 - lon, lat2 - lat)
    images = prepare_images(images)

    for corner in grp.itertuples():
        picked = pick_images(corner, images)
        if picked:
            n_with += 1
        rows.extend(picked)

    if i % 25 == 0:
        print(f"{i}/{len(groups)} intersections, {n_with} corners with imagery so far")

    time.sleep(0.1)  #going easy on the API

# %%
#saving
df = pd.DataFrame(rows)
df.to_csv(DATA / "image_candidates.csv", index=False)

print("photos", len(df))
print("corners with >=1 photo", n_with, "of", len(corners))
print("percent", round(100 * n_with / len(corners)))

# %%
#checking the results
if len(df):
    #how many photos each corner got
    print(df.groupby("corner_id").size().value_counts().sort_index())

    #share of 360 panos and the typical year
    print("pano share", round(df["is_pano"].mean(), 2))
    print("median capture year", pd.to_datetime(df["captured_at"]).dt.year.median())
