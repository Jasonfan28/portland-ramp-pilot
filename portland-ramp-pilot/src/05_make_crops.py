"""Step 5: download the selected images and cut a corner-facing crop from each.

360 panos: render a perspective view aimed at the corner (yaw = bearing to the
corner, pitched down so the curb is in frame). The equirectangular image's
center column is assumed to face the image's compass heading; check a few
crops by eye the first time you run this.
Regular photos: cut a window around where the corner should appear horizontally.

Output: data/crops/<corner_id>__<image_id>.jpg and data/crops_index.csv
"""

import io
import math

import numpy as np
import pandas as pd
import requests
from common import DATA
from PIL import Image

CROPS = DATA / "crops"
OUT_SIZE = 512
FOV_DEG = 75
PITCH_DEG = -18
ASSUMED_HFOV = 90  # for regular photos, used only to place the crop window


def equirect_to_perspective(
    pano, yaw_deg, pitch_deg=PITCH_DEG, fov_deg=FOV_DEG, size=OUT_SIZE
):
    """yaw_deg is relative to the pano's center column (positive = clockwise/right)."""
    h, w = pano.shape[:2]
    f = (size / 2) / math.tan(math.radians(fov_deg) / 2)
    u, v = np.meshgrid(
        np.arange(size) - size / 2 + 0.5, np.arange(size) - size / 2 + 0.5
    )
    # camera rays: x right, y down, z forward
    x, y, z = u, v, np.full_like(u, f)
    p = math.radians(-pitch_deg)  # pitch down => rotate rays downward
    y2 = y * math.cos(p) + z * math.sin(p)
    z2 = -y * math.sin(p) + z * math.cos(p)
    yaw = math.radians(yaw_deg)
    x3 = x * math.cos(yaw) + z2 * math.sin(yaw)
    z3 = -x * math.sin(yaw) + z2 * math.cos(yaw)
    lon = np.arctan2(x3, z3)  # 0 at pano center
    lat = np.arctan2(-y2, np.hypot(x3, z3))
    px = ((lon / (2 * math.pi) + 0.5) * w).astype(int) % w
    py = np.clip(((0.5 - lat / math.pi) * h).astype(int), 0, h - 1)
    return pano[py, px]


CAMERA_HEIGHT_M = 1.7  # typical car-roof / handheld height
WINDOW_M = 8.0  # ground width the crop should cover around the corner
DROP = (
    1.4  # curbs sit a bit lower than a level pinhole camera predicts (checked by eye)
)
DEFAULT_FOCAL = 0.8  # normalized focal (x max(w, h)) when Mapillary has no calibration


def camera_focal(image_id, token):
    """Mapillary's calibrated normalized focal length for a perspective image."""
    try:
        r = requests.get(
            f"https://graph.mapillary.com/{image_id}",
            params={"access_token": token, "fields": "camera_parameters"},
            timeout=30,
        )
        params = r.json().get("camera_parameters") or []
        return float(params[0]) if params else DEFAULT_FOCAL
    except (requests.RequestException, ValueError):
        return DEFAULT_FOCAL


def crop_regular(img, angle_signed, dist_m, focal_norm=DEFAULT_FOCAL):
    """Pinhole model: place the corner in the frame and cut a window ~WINDOW_M wide around it."""
    h, w = img.shape[:2]
    f = focal_norm * max(w, h)
    half_fov = math.degrees(math.atan((w / 2) / f))
    a = math.radians(float(np.clip(angle_signed, -half_fov, half_fov)))
    cx = w / 2 + f * math.tan(a)
    cy = (
        h / 2 + f * CAMERA_HEIGHT_M / dist_m * DROP
    )  # ground at the corner sits below the horizon
    side = int(np.clip(f * WINDOW_M / dist_m, 384, 0.9 * h))
    x0 = int(np.clip(cx - side / 2, 0, w - side))
    y0 = int(np.clip(cy - side / 2, 0, h - side))
    return img[y0 : y0 + side, x0 : x0 + side]


def signed_diff(target, heading):
    return (target - heading + 180) % 360 - 180


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sample",
        type=int,
        default=0,
        help="only crop N corners per reference label (best image each), for a quick review",
    )
    args = ap.parse_args()

    import os

    token = os.environ.get("MAPILLARY_TOKEN")
    if not token:
        print(
            "MAPILLARY_TOKEN not set: using a default focal length, crops will be less accurate"
        )
    CROPS.mkdir(exist_ok=True)
    cands = pd.read_csv(DATA / "image_candidates.csv")
    cands["is_pano"] = cands["is_pano"].astype(bool) | cands["camera_type"].eq(
        "spherical"
    )
    if args.sample:
        labels = pd.read_csv(DATA.parent / "outputs" / "corners_labeled.csv")[
            ["corner_id", "label", "ramp_status", "ramp_work_date"]
        ]
        c = cands.merge(labels, on="corner_id")
        c = c[c.label != "no_ramp_unknown"]
        # a photo of a ramp corner taken before PBOT's ramp work there can't show the ramp
        pre = (
            (c.ramp_status == "ramp")
            & c.ramp_work_date.notna()
            & (c.captured_at < c.ramp_work_date)
        )
        best = (
            c[~pre].sort_values("score", ascending=False).drop_duplicates("corner_id")
        )
        cands = pd.concat(
            [
                g.sample(min(args.sample, len(g)), random_state=0)
                for _, g in best.groupby("label")
            ]
        )
    rows = []
    for c in cands.itertuples():
        out = CROPS / f"{c.corner_id}__{c.image_id}.jpg"
        if not out.exists():
            try:
                r = requests.get(c.thumb_2048_url, timeout=60)
                r.raise_for_status()
            except (
                requests.RequestException
            ) as e:  # thumbnail URLs expire; re-run step 4 if many fail
                print("skip", c.image_id, e)
                continue
            img = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
            yaw = signed_diff(
                c.bearing_to_corner, c.image_heading if pd.notna(c.image_heading) else 0
            )
            if c.is_pano:
                crop = equirect_to_perspective(img, yaw)
            else:
                focal = camera_focal(c.image_id, token) if token else DEFAULT_FOCAL
                crop = crop_regular(img, yaw, c.dist_m, focal)
            Image.fromarray(crop).resize((OUT_SIZE, OUT_SIZE)).save(out, quality=90)
        rows.append(
            {
                "corner_id": c.corner_id,
                "image_id": c.image_id,
                "crop_path": out.relative_to(DATA).as_posix(),
            }
        )
    pd.DataFrame(rows).to_csv(DATA / "crops_index.csv", index=False)
    print(f"crops ready: {len(rows)}")


if __name__ == "__main__":
    main()
