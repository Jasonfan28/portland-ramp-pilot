#06 Make Map
#writes an interactive map of the corners colored by their PBOT label
#
#output: outputs/corner_labels_map.html

# %%
import json

import geopandas as gpd
from common import CORNERS_GPKG, NEIGHBORHOOD, OUT, RAW_GPKG

# %%
#color and legend name for each label
COLORS = {
    "ramp_with_warning": "#1a9850",
    "ramp_no_or_unknown_warning": "#91cf60",
    "missing_ramp_curbed": "#d73027",
    "no_curb_unimproved": "#7b3294",
    "no_ramp_unknown": "#999999",
}
NAMES = {
    "ramp_with_warning": "Ramp with warning surface",
    "ramp_no_or_unknown_warning": "Ramp, warning surface no/unknown",
    "missing_ramp_curbed": "No ramp on record (curbed corner)",
    "no_curb_unimproved": "No curb (shoulder / unimproved)",
    "no_ramp_unknown": "No ramp, curb unknown",
}

# %%
#labeled corners from step 3, in lat/lon for the web map
lab = gpd.read_file(CORNERS_GPKG, layer="corners_labeled")
lab = lab.to_crs(4326)

#keeping only what shows up in the popups
keep = [
    "corner_id",
    "street_a",
    "street_b",
    "label",
    "n_ramps",
    "warning",
    "curb_status",
    "pbot_ramp_style",
    "geometry",
]
pts = json.loads(lab[keep].fillna("").to_json())

print(lab["label"].value_counts())

# %%
#neighborhood outline
hood = gpd.read_file(RAW_GPKG, layer="neighborhood")
hood = hood.to_crs(4326)
hood = json.loads(hood.to_json())

# %%
#legend rows with a count for each label (skipping labels with no corners)
counts = lab["label"].value_counts()

legend = ""
for k in COLORS:
    n = counts.get(k, 0)
    if n:
        legend += f'<div><span style="background:{COLORS[k]}"></span>{NAMES[k]} <b>{n}</b></div>'

# %%
#the web page (Leaflet map)
#double braces {{ }} are real braces in the html, single braces { } are filled in by python
html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Montavilla Corner Ramps</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html,body,#map{{height:100%;margin:0;font:14px system-ui,sans-serif}}
  .panel{{position:absolute;z-index:1000;top:12px;right:12px;background:#fff;padding:12px 14px;border-radius:8px;
         box-shadow:0 1px 6px rgba(0,0,0,.25);max-width:290px}}
  .panel h1{{font-size:15px;margin:0 0 4px}} .panel p{{margin:0 0 8px;color:#555;font-size:12px}}
  .panel span{{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px;vertical-align:-1px}}
  .panel div{{margin:3px 0}}
</style></head><body>
<div id="map"></div>
<div class="panel"><h1>{NEIGHBORHOOD.title()}: corner reference labels</h1>
<p>Corners generated from street centerlines; labels from PBOT's curb ramp, corner and curb inventories.
"No ramp on record" still needs field or imagery confirmation.</p>{legend}</div>
<script>
const pts = {json.dumps(pts)};
const hood = {json.dumps(hood)};
const colors = {json.dumps(COLORS)}, names = {json.dumps(NAMES)};
const map = L.map('map');
L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
  {{maxZoom: 20, maxNativeZoom: 19, attribution: '&copy; OpenStreetMap contributors'}}).addTo(map);
const h = L.geoJSON(hood, {{style: {{color: '#333', weight: 2, fill: false, dashArray: '4 4'}}}}).addTo(map);
L.geoJSON(pts, {{pointToLayer: (f, ll) => L.circleMarker(ll, {{radius: 5, weight: 1, color: '#fff',
    fillColor: colors[f.properties.label], fillOpacity: .95}}),
  onEachFeature: (f, l) => {{
    const p = f.properties, [lng, lat] = f.geometry.coordinates;
    l.bindPopup(`<b>${{p.street_a}} &amp; ${{p.street_b}}</b><br>${{names[p.label]}}<br>
      PBOT ramps in corner: ${{p.n_ramps}} (warning: ${{p.warning}})<br>curb: ${{p.curb_status}} · PBOT ramp style: ${{p.pbot_ramp_style || 'n/a'}}<br>
      <a target="_blank" href="https://www.mapillary.com/app/?lat=${{lat}}&lng=${{lng}}&z=19">Mapillary</a> ·
      <a target="_blank" href="https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=${{lat}},${{lng}}">Street View</a>
      <br><small>${{p.corner_id}}</small>`);
  }}}}).addTo(map);
map.fitBounds(h.getBounds());
</script></body></html>"""

# %%
#saving
map_path = OUT / "corner_labels_map.html"
map_path.write_text(html, encoding="utf-8")

print("wrote", map_path)
