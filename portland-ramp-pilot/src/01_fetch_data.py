"""Step 1: download the neighborhood boundary, street centerlines and PBOT ground-truth layers."""

import geopandas as gpd
from common import LAYERS, NEIGHBORHOOD, PM, RAW_GPKG, WORK_CRS, arcgis_query

ENSURED_RAMP_LAYERS = {
    2018: 2,
    2019: 3,
    2020: 4,
    2021: 5,
    2022: 6,
    2023: 7,
    2024: 8,
    2025: 9,
}

BUFFER_M = 60  # grab a bit beyond the boundary so edge intersections are complete

hood = arcgis_query(LAYERS["neighborhoods"], where=f"NAME='{NEIGHBORHOOD}'")
assert len(hood) == 1, f"expected one neighborhood polygon, got {len(hood)}"
hood_m = hood.to_crs(WORK_CRS)
bbox = hood_m.buffer(BUFFER_M).to_crs(4326).total_bounds

hood_m.to_file(RAW_GPKG, layer="neighborhood", driver="GPKG")
print("neighborhood", NEIGHBORHOOD)

for name in ["centerlines", "ramps", "curbs", "pbot_corners", "sidewalks"]:
    gdf = arcgis_query(LAYERS[name], bbox=bbox).to_crs(WORK_CRS)
    gdf.to_file(RAW_GPKG, layer=name, driver="GPKG")
    print(f"{name:13s} {len(gdf):6d} features")

# Ramps built or upgraded under the CREEC settlement, one layer per year. Used to tell
# whether a street-level photo was taken before the ramp existed.
import pandas as pd

parts = []
for year, layer_id in ENSURED_RAMP_LAYERS.items():
    g = arcgis_query(f"{PM}/PBOT_Inspection/MapServer/{layer_id}", bbox=bbox)
    if len(g):
        dates = (
            pd.to_datetime(g.get("InspectionDate"), unit="ms", errors="coerce")
            if "InspectionDate" in g
            else None
        )
        g["work_date"] = dates if dates is not None else pd.NaT
        g["work_date"] = g["work_date"].fillna(pd.Timestamp(f"{year}-01-01"))
        g["work_year"] = year
        parts.append(g[["NonAssetID", "work_year", "work_date", "geometry"]])
ens = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326).to_crs(WORK_CRS)
ens["work_date"] = ens["work_date"].dt.strftime("%Y-%m-%d")
ens.to_file(RAW_GPKG, layer="ensured_ramps", driver="GPKG")
print(f"ensured_ramps {len(ens):6d} features (2018-2025)")
