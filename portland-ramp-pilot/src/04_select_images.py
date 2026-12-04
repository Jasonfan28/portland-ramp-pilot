"""Step 4: find Mapillary images that look at each corner.

Needs a free Mapillary access token in the MAPILLARY_TOKEN environment variable
(mapillary.com -> Dashboard -> Developers -> register an application -> client token).

One API call per intersection pulls every image within SEARCH_M of the node.
For each corner, an image is a candidate when the camera is MIN_D..MAX_D meters
from the corner and the corner falls inside its view (always true for 360 panos).
Candidates are scored on distance, viewing angle and recency; the best
IMAGES_PER_CORNER (from different sequences where possible) are kept.

Output: data/image_candidates.csv
"""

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

SEARCH_M = 45
MIN_D, MAX_D = 4.0, 35.0
HALF_FOV = 40.0  # assumed half field of view for non-pano images
IMAGES_PER_CORNER = 4
FIELDS = (
    "id,computed_geometry,geometry,compass_angle,computed_compass_angle,"
    "captured_at,is_pano,camera_type,sequence,thumb_2048_url,width,height"
)
API = "https://graph.mapillary.com/images"


def bearing_m(x0, y0, x1, y1):
    return math.degrees(math.atan2(x1 - x0, y1 - y0)) % 360


def ang_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


def fetch_images(token, lon, lat, d_deg_lon, d_deg_lat):
    params = {
        "access_token": token,
        "fields": FIELDS,
        "limit": 500,
        "bbox": f"{lon - d_deg_lon},{lat - d_deg_lat},{lon + d_deg_lon},{lat + d_deg_lat}",
    }
    for attempt in range(4):
        r = requests.get(API, params=params, timeout=60)
        if r.status_code == 200:
            return r.json().get("data", [])
        if r.status_code in (401, 403):
            sys.exit(f"Mapillary rejected the token ({r.status_code}): {r.text[:200]}")
        time.sleep(3 * (attempt + 1))
    r.raise_for_status()


def score(dist, angle, age_years, is_pano):
    # best around 10-15 m, facing the corner, recent; panos get a small bonus (always see the corner)
    s_dist = math.exp(-(((dist - 12.0) / 10.0) ** 2))
    s_ang = 1.0 if is_pano else max(0.0, 1 - angle / HALF_FOV)
    s_age = math.exp(-age_years / 4.0)
    return round(
        0.45 * s_dist + 0.3 * s_ang + 0.25 * s_age + (0.05 if is_pano else 0), 4
    )


def select_for_corner(corner, images, now):
    cands = []
    for im in images:
        x, y, heading = im["_x"], im["_y"], im["_heading"]
        dist = math.hypot(corner.geometry.x - x, corner.geometry.y - y)
        if not (MIN_D <= dist <= MAX_D):
            continue
        b = bearing_m(x, y, corner.geometry.x, corner.geometry.y)
        angle = ang_diff(b, heading) if heading is not None else 180
        im["is_pano"] = bool(im.get("is_pano")) or im.get("camera_type") == "spherical"
        if not im.get("is_pano") and angle > HALF_FOV:
            continue
        age = (now - im["_captured"]).days / 365.25
        cands.append(
            {
                "corner_id": corner.corner_id,
                "image_id": im["id"],
                "sequence": im.get("sequence"),
                "is_pano": bool(im.get("is_pano")),
                "camera_type": im.get("camera_type"),
                "dist_m": round(dist, 1),
                "bearing_to_corner": round(b, 1),
                "image_heading": None if heading is None else round(heading, 1),
                "angle_off_center": round(angle, 1),
                "captured_at": im["_captured"].date().isoformat(),
                "thumb_2048_url": im.get("thumb_2048_url"),
                "width": im.get("width"),
                "height": im.get("height"),
                "score": score(dist, angle, age, im.get("is_pano")),
            }
        )
    cands.sort(key=lambda c: -c["score"])
    picked, seqs = [], set()
    for c in cands:  # first pass: one per sequence (different drives / dates)
        if c["sequence"] not in seqs:
            picked.append(c)
            seqs.add(c["sequence"])
        if len(picked) == IMAGES_PER_CORNER:
            return picked
    for c in cands:
        if c not in picked:
            picked.append(c)
        if len(picked) == IMAGES_PER_CORNER:
            break
    return picked


def prepare(images, to_m):
    out = []
    for im in images:
        g = im.get("computed_geometry") or im.get("geometry")
        if not g:
            continue
        x, y = to_m.transform(*g["coordinates"])
        heading = im.get("computed_compass_angle", im.get("compass_angle"))
        out.append(
            {
                **im,
                "_x": x,
                "_y": y,
                "_heading": heading,
                "_captured": datetime.fromtimestamp(im["captured_at"] / 1000, tz=UTC),
            }
        )
    return out


def main():
    token = os.environ.get("MAPILLARY_TOKEN")
    if not token:
        sys.exit(
            "Set MAPILLARY_TOKEN first (see the docstring at the top of this file)."
        )
    corners = gpd.read_file(CORNERS_GPKG, layer="corners_labeled")
    to_ll = Transformer.from_crs(WORK_CRS, 4326, always_xy=True)
    to_m = Transformer.from_crs(4326, WORK_CRS, always_xy=True)
    now = datetime.now(UTC)

    rows, n_with = [], 0
    groups = list(corners.groupby("intersection_id"))
    for i, (iid, grp) in enumerate(groups, 1):
        nx, ny = grp.node_x.iloc[0], grp.node_y.iloc[0]
        lon, lat = to_ll.transform(nx, ny)
        lon2, lat2 = to_ll.transform(nx + SEARCH_M, ny + SEARCH_M)
        images = prepare(fetch_images(token, lon, lat, lon2 - lon, lat2 - lat), to_m)
        for corner in grp.itertuples():
            picked = select_for_corner(corner, images, now)
            n_with += bool(picked)
            rows.extend(picked)
        if i % 25 == 0:
            print(
                f"{i}/{len(groups)} intersections, {n_with} corners with imagery so far"
            )
        time.sleep(0.1)

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "image_candidates.csv", index=False)
    print(
        f"corners with >=1 image: {n_with} of {len(corners)}  ({100 * n_with / len(corners):.0f}%)"
    )
    if len(df):
        print(
            df.groupby("corner_id")
            .size()
            .value_counts()
            .sort_index()
            .rename("images per corner")
        )
        print(
            "pano share:",
            round(df.is_pano.mean(), 2),
            " median capture year:",
            pd.to_datetime(df.captured_at).dt.year.median(),
        )


if __name__ == "__main__":
    main()
