#01 Fetch Data
#downloads the Montavilla boundary, street centerlines, and the PBOT ground-truth layers

# %%
import geopandas as gpd
import pandas as pd
from common import LAYERS, NEIGHBORHOOD, PM, RAW_GPKG, WORK_CRS, arcgis_query

# %%
#neighborhood boundary
hood = arcgis_query(LAYERS["neighborhoods"], where=f"NAME='{NEIGHBORHOOD}'")

print(hood.head())
print(len(hood))  #should be 1

# %%
#converting to UTM 10N so the buffer is in meters
hood = hood.to_crs(WORK_CRS)

#buffering 60m past the boundary so corners on the edge still get all their streets
hood_buffer = hood.buffer(60)

#ArcGIS wants the search box in lat/lon
bbox = hood_buffer.to_crs(4326).total_bounds
print(bbox)

# %%
#saving the boundary
hood.to_file(RAW_GPKG, layer="neighborhood", driver="GPKG")

# %%
#street centerlines
centerlines = arcgis_query(LAYERS["centerlines"], bbox=bbox)
centerlines = centerlines.to_crs(WORK_CRS)
centerlines.to_file(RAW_GPKG, layer="centerlines", driver="GPKG")

print("centerlines", len(centerlines))

# %%
#PBOT curb ramps
ramps = arcgis_query(LAYERS["ramps"], bbox=bbox)
ramps = ramps.to_crs(WORK_CRS)
ramps.to_file(RAW_GPKG, layer="ramps", driver="GPKG")

print("ramps", len(ramps))

# %%
#PBOT curbs
curbs = arcgis_query(LAYERS["curbs"], bbox=bbox)
curbs = curbs.to_crs(WORK_CRS)
curbs.to_file(RAW_GPKG, layer="curbs", driver="GPKG")

print("curbs", len(curbs))

# %%
#PBOT corners
pbot_corners = arcgis_query(LAYERS["pbot_corners"], bbox=bbox)
pbot_corners = pbot_corners.to_crs(WORK_CRS)
pbot_corners.to_file(RAW_GPKG, layer="pbot_corners", driver="GPKG")

print("pbot_corners", len(pbot_corners))

# %%
#PBOT sidewalks
sidewalks = arcgis_query(LAYERS["sidewalks"], bbox=bbox)
sidewalks = sidewalks.to_crs(WORK_CRS)
sidewalks.to_file(RAW_GPKG, layer="sidewalks", driver="GPKG")

print("sidewalks", len(sidewalks))

# %%
#ensured ramps: ramps built or upgraded under the CREEC settlement, one layer per year
#used later to tell if a street photo was taken before the ramp was built
inspection = f"{PM}/PBOT_Inspection/MapServer"

#2018
e18 = arcgis_query(f"{inspection}/2", bbox=bbox)
e18["work_year"] = 2018

#2019
e19 = arcgis_query(f"{inspection}/3", bbox=bbox)
e19["work_year"] = 2019

#2020
e20 = arcgis_query(f"{inspection}/4", bbox=bbox)
e20["work_year"] = 2020

#2021
e21 = arcgis_query(f"{inspection}/5", bbox=bbox)
e21["work_year"] = 2021

#2022
e22 = arcgis_query(f"{inspection}/6", bbox=bbox)
e22["work_year"] = 2022

#2023
e23 = arcgis_query(f"{inspection}/7", bbox=bbox)
e23["work_year"] = 2023

#2024
e24 = arcgis_query(f"{inspection}/8", bbox=bbox)
e24["work_year"] = 2024

#2025
e25 = arcgis_query(f"{inspection}/9", bbox=bbox)
e25["work_year"] = 2025

print("2018", len(e18))
print("2019", len(e19))
print("2020", len(e20))
print("2021", len(e21))
print("2022", len(e22))
print("2023", len(e23))
print("2024", len(e24))
print("2025", len(e25))

# %%
#stacking all the years into one layer
ens = pd.concat([e18, e19, e20, e21, e22, e23, e24, e25], ignore_index=True)
ens = gpd.GeoDataFrame(ens, crs=4326)

print(ens.head())

# %%
#InspectionDate comes in as milliseconds, converting to a real date
ens["work_date"] = pd.to_datetime(ens["InspectionDate"], unit="ms", errors="coerce")

#if a ramp has no date, use Jan 1 of its year
jan1 = pd.to_datetime(ens["work_year"].astype(str) + "-01-01")
ens["work_date"] = ens["work_date"].fillna(jan1)

#saving as text so it reads back the same from the geopackage
ens["work_date"] = ens["work_date"].dt.strftime("%Y-%m-%d")

print(ens["work_date"].isna().sum())  #should be 0

# %%
#keeping only the columns we need and saving
ens = ens[["NonAssetID", "work_year", "work_date", "geometry"]]
ens = ens.to_crs(WORK_CRS)
ens.to_file(RAW_GPKG, layer="ensured_ramps", driver="GPKG")

print("ensured_ramps", len(ens))

# %%
#quick map to check the downloads
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 10))

#neighborhood boundary and the 60m buffer
hood.boundary.plot(ax=ax, color="black", linewidth=1.5, label="Montavilla")
hood_buffer.boundary.plot(ax=ax, color="black", linewidth=0.8, linestyle="--", label="60m buffer")

#streets, curbs, sidewalks
centerlines.plot(ax=ax, color="lightgray", linewidth=0.8, label="centerlines")
curbs.plot(ax=ax, color="orange", linewidth=0.5, label="curbs")
sidewalks.plot(ax=ax, color="steelblue", linewidth=0.5, label="sidewalks")

#ramps on top so they're visible
ramps.plot(ax=ax, color="green", markersize=4, label="PBOT ramps")
ens.plot(ax=ax, color="red", markersize=10, label="ensured ramps 2018-2025")

ax.set_title("01 fetch data check")
ax.set_aspect("equal")
ax.legend(loc="upper right")
plt.show()

#zoomed in, 150m around the middle of the neighborhood
center = hood.geometry.iloc[0].centroid

ax.set_xlim(center.x - 150, center.x + 150)
ax.set_ylim(center.y - 150, center.y + 150)
fig


# %%
