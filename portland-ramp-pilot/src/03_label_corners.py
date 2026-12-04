#03 Label Corners
#attaches PBOT reference labels to each corner from step 2
#
#each corner owns the wedge between its two street legs, out to WEDGE_R meters
#from the intersection; PBOT features inside that wedge belong to that corner
#
#columns added:
#ramp_status : ramp | no_ramp            (any PBOT curb ramp point in the wedge)
#warning     : Y | N | U | n/a           (detectable warning surface on those ramps)
#curb_status : curb | no_curb | unknown  (PBOT corner polygon or curb lines vs. only shoulder lines)
#label       : the class used for training and scoring

# %%
import math

import geopandas as gpd
import pandas as pd
from common import CORNERS_GPKG, OUT, RAW_GPKG
from shapely.geometry import Polygon

# %%
#settings
WEDGE_R = 25.0  #meters out from the intersection
NO_CURB_STYLES = ["SHOULDER", "UNIMPROV", "ACBERM", "EDGE"]  #curb types that mean no real curb

# %%
#loading corners and the PBOT layers
corners = gpd.read_file(CORNERS_GPKG, layer="corners")
ramps = gpd.read_file(RAW_GPKG, layer="ramps")
curbs = gpd.read_file(RAW_GPKG, layer="curbs")
pcorners = gpd.read_file(RAW_GPKG, layer="pbot_corners")
ens = gpd.read_file(RAW_GPKG, layer="ensured_ramps")
hood = gpd.read_file(RAW_GPKG, layer="neighborhood")

print("corners", len(corners))
print("ramps", len(ramps))
print("curbs", len(curbs))
print("pbot corners", len(pcorners))
print("ensured ramps", len(ens))

# %%
#drawing a pie-slice wedge from the intersection, between leg a and leg b
def make_wedge(row, steps=12):
    x = row.node_x
    y = row.node_y
    start = row.leg_a_bearing
    gap = row.gap_deg

    pts = [(x, y)]
    for i in range(steps + 1):
        t = math.radians(start + gap * i / steps)
        pts.append((x + WEDGE_R * math.sin(t), y + WEDGE_R * math.cos(t)))
    return Polygon(pts)


wedges = corners.copy()
wedges["geometry"] = wedges.apply(make_wedge, axis=1)
wedges = wedges[["corner_id", "geometry"]]

# %%
#PBOT curb ramps inside each wedge
r = gpd.sjoin(ramps[["ADAWarnings", "geometry"]], wedges, predicate="within")

#number of ramps per corner
n_ramps = r.groupby("corner_id").size().rename("n_ramps")

#warning surface: Y if any ramp has one, N if all ramps say no, U otherwise
any_y = r["ADAWarnings"].eq("Y").groupby(r["corner_id"]).any()
all_n = r["ADAWarnings"].eq("N").groupby(r["corner_id"]).all()

warning = pd.Series("U", index=any_y.index, name="warning")
warning[all_n] = "N"
warning[any_y] = "Y"

print(warning.value_counts())

# %%
#PBOT corner polygons touching each wedge
pc = gpd.sjoin(
    pcorners[["RampStyle", "WarningStyle", "geometry"]], wedges, predicate="intersects"
)

#number of PBOT corner polygons per corner
pbot_corner = pc.groupby("corner_id").size().rename("pbot_corner")

#list of PBOT ramp styles in the corner, like "PARALLEL,PERP"
pbot_ramp_style = pc.groupby("corner_id")["RampStyle"].agg(
    lambda s: ",".join(sorted(s.dropna().unique()))
)
pbot_ramp_style = pbot_ramp_style.rename("pbot_ramp_style")

# %%
#PBOT curb lines touching each wedge
cb = gpd.sjoin(curbs[["CurbStyle", "geometry"]], wedges, predicate="intersects")

#real curb vs. shoulder / unimproved edge
cb["is_curb"] = ~cb["CurbStyle"].isin(NO_CURB_STYLES)
cb["is_shoulder"] = ~cb["is_curb"]

curb_lines = cb.groupby("corner_id")["is_curb"].sum().rename("curb_lines")
shoulder_lines = cb.groupby("corner_id")["is_shoulder"].sum().rename("shoulder_lines")

# %%
#latest ensured-ramp work date in each corner
en = gpd.sjoin(ens[["work_date", "geometry"]], wedges, predicate="within")
ramp_work_date = en.groupby("corner_id")["work_date"].max().rename("ramp_work_date")

# %%
#joining everything back onto the corners
lab = corners.set_index("corner_id")
lab = lab.join(n_ramps)
lab = lab.join(warning)
lab = lab.join(pbot_corner)
lab = lab.join(pbot_ramp_style)
lab = lab.join(curb_lines)
lab = lab.join(shoulder_lines)
lab = lab.join(ramp_work_date)

print(lab.head())

# %%
#ramp status
lab["n_ramps"] = lab["n_ramps"].fillna(0).astype(int)
lab["ramp_status"] = "no_ramp"
lab.loc[lab["n_ramps"] > 0, "ramp_status"] = "ramp"

#warning is n/a when there is no ramp
lab["warning"] = lab["warning"].fillna("n/a")

# %%
#curb status
#curb: PBOT has a corner polygon or a real curb line here
has_curb = (lab["pbot_corner"].fillna(0) > 0) | (lab["curb_lines"].fillna(0) > 0)

#no_curb: no curb at all, only shoulder lines
only_shoulder = ~has_curb & (lab["shoulder_lines"].fillna(0) > 0)

lab["curb_status"] = "unknown"
lab.loc[has_curb, "curb_status"] = "curb"
lab.loc[only_shoulder, "curb_status"] = "no_curb"

# %%
#final label
is_ramp = lab["ramp_status"] == "ramp"
is_no_ramp = lab["ramp_status"] == "no_ramp"
has_warning = lab["warning"] == "Y"

lab["label"] = "no_ramp_unknown"
lab.loc[is_no_ramp & (lab["curb_status"] == "curb"), "label"] = "missing_ramp_curbed"
lab.loc[is_no_ramp & (lab["curb_status"] == "no_curb"), "label"] = "no_curb_unimproved"
lab.loc[is_ramp & ~has_warning, "label"] = "ramp_no_or_unknown_warning"
lab.loc[is_ramp & has_warning, "label"] = "ramp_with_warning"

# %%
#saving as a map layer and as a csv
lab = lab.reset_index()
lab.to_file(CORNERS_GPKG, layer="corners_labeled", driver="GPKG")
lab.drop(columns="geometry").to_csv(OUT / "corners_labeled.csv", index=False)

print("corners", len(lab))

# %%
#checking the results
print(pd.crosstab(lab["ramp_status"], lab["curb_status"], margins=True))
print()
print(lab["label"].value_counts())

# %%
#how many of the PBOT ramps in the neighborhood ended up in a corner
ramps_in_hood = gpd.sjoin(ramps, hood, predicate="within")
ramps_in_corners = r.index.nunique()

print("PBOT ramps assigned to a corner:", ramps_in_corners, "of", len(ramps_in_hood))
