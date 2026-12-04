"""Shared settings and helpers for the Portland curb ramp pilot."""
#%%
import time
from pathlib import Path

import geopandas as gpd
import requests

#%%
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

NEIGHBORHOOD = "MONTAVILLA"
WORK_CRS = "EPSG:26910"  # NAD83 / UTM 10N, meters
RAW_GPKG = DATA / "raw.gpkg"
CORNERS_GPKG = DATA / "corners.gpkg"

PM = "https://www.portlandmaps.com/arcgis/rest/services/Public"
LAYERS = {
    "neighborhoods": f"{PM}/Boundaries/MapServer/1",
    "centerlines": f"{PM}/Street_Centerlines/MapServer/0",
    "ramps": f"{PM}/PBOT_Sidewalk_Layers/MapServer/46",
    "curbs": f"{PM}/PBOT_Sidewalk_Layers/MapServer/47",
    "pbot_corners": f"{PM}/PBOT_Sidewalk_Layers/MapServer/49",
    "sidewalks": f"{PM}/PBOT_Sidewalk_Layers/MapServer/50",
}
UA = {"User-Agent": "portland-ramp-pilot/0.1"}


def arcgis_query(layer_url, where="1=1", bbox=None, page=1000):
    """Page through an ArcGIS MapServer layer and return a GeoDataFrame (EPSG:4326)."""
    frames, offset = [], 0
    while True:
        params = {
            "where": where,
            "outFields": "*",
            "outSR": 4326,
            "f": "geojson",
            "resultOffset": offset,
            "resultRecordCount": page,
        }
        if bbox is not None:
            params.update(
                {
                    "geometry": ",".join(map(str, bbox)),
                    "geometryType": "esriGeometryEnvelope",
                    "inSR": 4326,
                    "spatialRel": "esriSpatialRelIntersects",
                }
            )
        for attempt in range(4):
            r = requests.post(
                f"{layer_url}/query", data=params, headers=UA, timeout=120
            )
            if r.ok:
                break
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        js = r.json()
        feats = js.get("features", [])
        if feats:
            frames.append(gpd.GeoDataFrame.from_features(feats, crs=4326))
        if len(feats) < page and not js.get("exceededTransferLimit"):
            break
        offset += len(feats)
    if not frames:
        return gpd.GeoDataFrame(geometry=[], crs=4326)
    return gpd.GeoDataFrame(gpd.pd.concat(frames, ignore_index=True), crs=4326)
