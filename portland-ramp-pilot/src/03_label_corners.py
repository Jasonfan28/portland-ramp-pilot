"""Step 3: attach PBOT reference labels to each generated corner.

Each corner owns the wedge between its two street legs, out to WEDGE_R meters
from the intersection node. PBOT features falling in that wedge are assigned to it:

  ramp_status : ramp | no_ramp           (any PBOT curb ramp point in the wedge)
  warning     : Y | N | U | n/a          (ADAWarnings of the ramps found: detectable warning surface)
  curb_status : curb | no_curb | unknown (PBOT corner polygon or curb lines vs. only shoulder lines)
  label       : the class used for training / evaluation
"""

import math

import geopandas as gpd
import pandas as pd
from common import CORNERS_GPKG, OUT, RAW_GPKG
from shapely.geometry import Polygon

WEDGE_R = 25.0
NO_CURB_STYLES = {"SHOULDER", "UNIMPROV", "ACBERM", "EDGE"}

corners = gpd.read_file(CORNERS_GPKG, layer="corners")
ramps = gpd.read_file(RAW_GPKG, layer="ramps")
curbs = gpd.read_file(RAW_GPKG, layer="curbs")
pcorners = gpd.read_file(RAW_GPKG, layer="pbot_corners")


def wedge(row, steps=12):
    x, y = row.node_x, row.node_y
    a, gap = row.leg_a_bearing, row.gap_deg
    pts = [(x, y)]
    for i in range(steps + 1):
        t = math.radians(a + gap * i / steps)
        pts.append((x + WEDGE_R * math.sin(t), y + WEDGE_R * math.cos(t)))
    return Polygon(pts)


wedges = corners.copy()
wedges["geometry"] = wedges.apply(wedge, axis=1)
wedges = wedges[["corner_id", "geometry"]]

r = gpd.sjoin(ramps[["ADAWarnings", "geometry"]], wedges, predicate="within")
ramp_agg = r.groupby("corner_id").agg(
    n_ramps=("ADAWarnings", "size"),
    warning=(
        "ADAWarnings",
        lambda s: "Y" if (s == "Y").any() else ("N" if (s == "N").all() else "U"),
    ),
)

pc = gpd.sjoin(
    pcorners[["RampStyle", "WarningStyle", "geometry"]], wedges, predicate="intersects"
)
pc_agg = pc.groupby("corner_id").agg(
    pbot_corner=("RampStyle", "size"),
    pbot_ramp_style=("RampStyle", lambda s: ",".join(sorted(set(s.dropna())))),
)

cb = gpd.sjoin(curbs[["CurbStyle", "geometry"]], wedges, predicate="intersects")
cb["is_curb"] = ~cb["CurbStyle"].isin(NO_CURB_STYLES)
cb_agg = cb.groupby("corner_id").agg(
    curb_lines=("is_curb", "sum"), shoulder_lines=("is_curb", lambda s: (~s).sum())
)

ens = gpd.read_file(RAW_GPKG, layer="ensured_ramps")
en = gpd.sjoin(ens[["work_date", "geometry"]], wedges, predicate="within")
en_agg = en.groupby("corner_id").agg(
    ramp_work_date=("work_date", "max")
)  # latest build/upgrade in the corner

lab = corners.set_index("corner_id").join([ramp_agg, pc_agg, cb_agg, en_agg])
lab["n_ramps"] = lab["n_ramps"].fillna(0).astype(int)
lab["ramp_status"] = lab["n_ramps"].gt(0).map({True: "ramp", False: "no_ramp"})
lab["warning"] = lab["warning"].fillna("n/a")
has_curb = lab["pbot_corner"].fillna(0).gt(0) | lab["curb_lines"].fillna(0).gt(0)
only_shoulder = ~has_curb & lab["shoulder_lines"].fillna(0).gt(0)
lab["curb_status"] = "unknown"
lab.loc[has_curb, "curb_status"] = "curb"
lab.loc[only_shoulder, "curb_status"] = "no_curb"


def to_label(row):
    if row.ramp_status == "ramp":
        return (
            "ramp_with_warning" if row.warning == "Y" else "ramp_no_or_unknown_warning"
        )
    return {"curb": "missing_ramp_curbed", "no_curb": "no_curb_unimproved"}.get(
        row.curb_status, "no_ramp_unknown"
    )


lab["label"] = lab.apply(to_label, axis=1)
lab = lab.reset_index()
lab.to_file(CORNERS_GPKG, layer="corners_labeled", driver="GPKG")
lab.drop(columns="geometry").to_csv(OUT / "corners_labeled.csv", index=False)

print(f"corners: {len(lab)}")
print(pd.crosstab(lab["ramp_status"], lab["curb_status"], margins=True))
print()
print(lab["label"].value_counts())
print()
print(
    "PBOT ramps in neighborhood assigned to a corner:",
    f"{r.index.nunique()} of {len(gpd.sjoin(ramps, gpd.read_file(RAW_GPKG, layer='neighborhood'), predicate='within'))}",
)
