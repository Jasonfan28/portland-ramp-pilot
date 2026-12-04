#02 Make Corners
#builds intersection corners from the street centerlines only (no PBOT data),
#so the same method works in a city that has no sidewalk or ramp inventory
#
#how it works:
#an intersection is a point where 3+ street legs meet
#the legs are sorted by compass bearing, and each pair of neighboring legs is one corner
#(as long as the angle between them is between MIN_GAP and MAX_GAP)
#the corner point sits halfway between the two legs, pushed out far enough
#to clear both streets plus a bit of sidewalk

# %%
import math
from collections import defaultdict

import geopandas as gpd
from common import CORNERS_GPKG, RAW_GPKG, WORK_CRS
from shapely.geometry import Point
from shapely.ops import substring

# %%
#settings
KEEP_CFCC = ["A21", "A31", "A41"]  #primary, secondary, local streets
HALF_WIDTH_M = {"A21": 9.0, "A31": 7.0, "A41": 4.5}  #half the street width for each type
SETBACK_M = 1.5  #curb face to where a ramp usually is
LEG_SAMPLE_M = 12.0  #how far along a leg to look when measuring its bearing
MIN_GAP = 30.0  #degrees
MAX_GAP = 160.0  #degrees, anything wider is the straight side of a T
SNAP_M = 1.0  #line ends within 1m of each other count as the same node

# %%
#street centerlines, keeping only real streets
streets = gpd.read_file(RAW_GPKG, layer="centerlines")
streets = streets[streets["CFCC"].isin(KEEP_CFCC)]

#splitting multi-part lines into single lines
streets = streets.explode(index_parts=False)
streets = streets.reset_index(drop=True)

print(len(streets))
print(streets["CFCC"].value_counts())

# %%
#neighborhood boundary as a single shape
hood = gpd.read_file(RAW_GPKG, layer="neighborhood")
hood_shape = hood.geometry.iloc[0]

# %%
#rounding a point to the nearest meter so line ends that touch get the same key
def node_key(pt):
    return (round(pt[0] / SNAP_M), round(pt[1] / SNAP_M))


#compass bearing from p0 to p1 (0 = north, 90 = east)
def bearing(p0, p1):
    return math.degrees(math.atan2(p1[0] - p0[0], p1[1] - p0[1])) % 360

# %%
#collecting the legs that leave each line end
#legs[node] is a list of every street leg that starts at that node
legs = defaultdict(list)

for idx, row in streets.iterrows():
    line = row.geometry

    #skipping tiny slivers
    if line.length < 1:
        continue

    #how far along the line to measure the bearing
    sample = min(LEG_SAMPLE_M, line.length)

    #leg at the start of the line
    node = line.coords[0]
    piece = substring(line, 0, sample)
    far = piece.coords[-1]
    legs[node_key(node)].append({
        "node": node,
        "bearing": bearing(node, far),
        "street": row.get("FULL_NAME"),
        "cfcc": row["CFCC"],
        "seg": idx,
    })

    #leg at the end of the line
    node = line.coords[-1]
    piece = substring(line, line.length - sample, line.length)
    far = piece.coords[0]
    legs[node_key(node)].append({
        "node": node,
        "bearing": bearing(node, far),
        "street": row.get("FULL_NAME"),
        "cfcc": row["CFCC"],
        "seg": idx,
    })

print("nodes", len(legs))

# %%
#turning each intersection into corners
rows = []

for k, node_legs in legs.items():
    #sorting the legs clockwise by bearing
    node_legs = sorted(node_legs, key=lambda leg: leg["bearing"])

    #need at least 3 legs to be an intersection
    if len(node_legs) < 3:
        continue

    #skipping intersections outside the neighborhood
    node = node_legs[0]["node"]
    if not hood_shape.contains(Point(node)):
        continue

    #a street that just splits (like around a median) is not an intersection
    names = set()
    for leg in node_legs:
        names.add(leg["street"])
    if len(names) < 2:
        continue

    #each leg pairs with the next one clockwise, the last one pairs with the first
    n = len(node_legs)
    for i in range(n):
        a = node_legs[i]
        b = node_legs[(i + 1) % n]

        #angle between the two legs
        gap = (b["bearing"] - a["bearing"]) % 360
        if gap < MIN_GAP or gap > MAX_GAP:
            continue

        #direction halfway between the two legs
        mid = math.radians((a["bearing"] + gap / 2) % 360)

        #average half-width of the two streets
        hw = (HALF_WIDTH_M[a["cfcc"]] + HALF_WIDTH_M[b["cfcc"]]) / 2

        #how far out from the node so the point clears both curbs (capped at 30m)
        d = (hw + SETBACK_M) / math.sin(math.radians(gap / 2))
        d = min(d, 30.0)

        pt = Point(node[0] + d * math.sin(mid), node[1] + d * math.cos(mid))

        rows.append({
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
        })

# %%
#making the corners layer
corners = gpd.GeoDataFrame(rows, crs=WORK_CRS)

#giving each corner an id like C00001
corner_ids = "C" + corners.index.astype(str).str.zfill(5)
corners.insert(0, "corner_id", corner_ids)

print(corners.head())

# %%
#saving
corners.to_file(CORNERS_GPKG, layer="corners", driver="GPKG")

print("intersections", corners["intersection_id"].nunique())
print("corners", len(corners))

# %%
#checking how many corners each intersection got (most should be 4)
per_intersection = corners.groupby("intersection_id").size()
print(per_intersection.value_counts().sort_index())
