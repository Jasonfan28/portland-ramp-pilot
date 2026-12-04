"""Step 2: generate intersection corners from street centerlines alone.

This step uses only the street network (no PBOT asset data), so the same method
works in a city that has no sidewalk or ramp inventory.

For each intersection (3+ street legs meeting), legs are sorted by bearing.
Each pair of neighboring legs whose angular gap is between MIN_GAP and MAX_GAP
is one corner. The corner point sits on the gap's bisector, far enough out to
clear both streets' half-widths plus a sidewalk setback.
"""

import math
from collections import defaultdict

import geopandas as gpd
from common import CORNERS_GPKG, RAW_GPKG, WORK_CRS
from shapely.geometry import Point
from shapely.ops import substring

KEEP_CFCC = {"A21", "A31", "A41"}  # primary, secondary, local streets
HALF_WIDTH_M = {"A21": 9.0, "A31": 7.0, "A41": 4.5}
SETBACK_M = 1.5  # curb face to likely ramp location
LEG_SAMPLE_M = 12.0  # distance along a leg used to measure its bearing
MIN_GAP, MAX_GAP = 30.0, 160.0  # degrees; >160 is the straight side of a T
SNAP_M = 1.0

streets = gpd.read_file(RAW_GPKG, layer="centerlines")
streets = (
    streets[streets["CFCC"].isin(KEEP_CFCC)]
    .explode(index_parts=False)
    .reset_index(drop=True)
)
hood = gpd.read_file(RAW_GPKG, layer="neighborhood").geometry.iloc[0]


def key(pt):
    return (round(pt[0] / SNAP_M), round(pt[1] / SNAP_M))


def bearing(p0, p1):
    return math.degrees(math.atan2(p1[0] - p0[0], p1[1] - p0[1])) % 360


# collect the legs that start at each line endpoint
legs = defaultdict(list)
for idx, row in streets.iterrows():
    line = row.geometry
    if line.length < 1:
        continue
    L = min(LEG_SAMPLE_M, line.length)
    for at_start in (True, False):
        node = line.coords[0] if at_start else line.coords[-1]
        piece = (
            substring(line, 0, L)
            if at_start
            else substring(line, line.length - L, line.length)
        )
        far = piece.coords[-1] if at_start else piece.coords[0]
        legs[key(node)].append(
            {
                "node": node,
                "bearing": bearing(node, far),
                "street": row.get("FULL_NAME"),
                "cfcc": row["CFCC"],
                "seg": idx,
            }
        )

rows = []
for k, lg in legs.items():
    # collapse duplicate legs (same street split at the node twice is fine; exact duplicates are not)
    lg = sorted(lg, key=lambda d: d["bearing"])
    if len(lg) < 3:
        continue
    node = lg[0]["node"]
    if not hood.contains(Point(node)):
        continue
    names = {d["street"] for d in lg}
    if len(names) < 2:  # a street that just splits (e.g. median) is not an intersection
        continue
    n = len(lg)
    for i in range(n):
        a, b = lg[i], lg[(i + 1) % n]
        gap = (b["bearing"] - a["bearing"]) % 360
        if not (MIN_GAP <= gap <= MAX_GAP):
            continue
        mid = math.radians((a["bearing"] + gap / 2) % 360)
        hw = (HALF_WIDTH_M[a["cfcc"]] + HALF_WIDTH_M[b["cfcc"]]) / 2
        d = min((hw + SETBACK_M) / math.sin(math.radians(gap / 2)), 30.0)
        pt = Point(node[0] + d * math.sin(mid), node[1] + d * math.cos(mid))
        rows.append(
            {
                "intersection_id": f"{k[0]}_{k[1]}",
                "node_x": node[0],
                "node_y": node[1],
                "leg_a_bearing": round(a["bearing"], 1),
                "leg_b_bearing": round(b["bearing"], 1),
                "gap_deg": round(gap, 1),
                "street_a": a["street"],
                "street_b": b["street"],
                "cfcc_a": a["cfcc"],
                "cfcc_b": b["cfcc"],
                "legs": n,
                "dist_from_node_m": round(d, 1),
                "geometry": pt,
            }
        )

corners = gpd.GeoDataFrame(rows, crs=WORK_CRS)
corners.insert(0, "corner_id", [f"C{i:05d}" for i in range(len(corners))])
corners.to_file(CORNERS_GPKG, layer="corners", driver="GPKG")
print(f"intersections: {corners.intersection_id.nunique()}  corners: {len(corners)}")
print(
    corners.groupby("intersection_id")
    .size()
    .value_counts()
    .sort_index()
    .rename("corners per intersection")
)
