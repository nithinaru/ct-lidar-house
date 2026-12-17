"""Known-sites check: is a hit already mapped, listed or on a trail? Writes a private file. Prints no coordinates.
Usage: 06_known.py plate_i plate_ii"""
import json, sys, requests
import numpy as np
from pyproj import Transformer
import lidarlib as L

P = json.load(open("candidates/picks.json")); out = {}
for rank in sys.argv[1:]:
    c = P[rank]; x, y = c["xy"]
    tf = Transformer.from_crs(c["epsg"], 4326, always_xy=True); back = Transformer.from_crs(4326, c["epsg"], always_xy=True)
    lon, lat = tf.transform(x, y); rep = dict(kind=c.get("kind"))
    def dist(el):
        pts = [(g["lon"], g["lat"]) for g in el.get("geometry", [])] or ([(el["lon"], el["lat"])] if "lon" in el else [(el["center"]["lon"], el["center"]["lat"])] if "center" in el else [])
        return int(min((np.hypot(*(np.array(back.transform(*p)) - (x, y))) for p in pts), default=9999))
    a = f"(around:1500,{lat},{lon})"
    q = f"""[out:json][timeout:90];(nwr[historic]{a};nwr[tourism]{a};nwr[memorial]{a};nwr[landuse=cemetery]{a};nwr[amenity=grave_yard]{a};
      way[highway~"path|footway|track|bridleway"]{a};relation[route~"hiking|foot|bicycle|mtb|horse"]{a};nwr[boundary=protected_area]{a};nwr[leisure=nature_reserve]{a};);out tags geom;"""
    el = None
    for host in ("https://overpass-api.de", "https://overpass.kumi.systems", "https://overpass.private.coffee") * 3:
        try: el = requests.post(host + "/api/interpreter", data={"data": q}, headers=L.UA, timeout=100).json()["elements"]; break
        except Exception: pass
    if el is None: rep["osm"] = "server down"
    else:
        rows = []
        for e in el:
            t = e.get("tags", {})
            if e["type"] == "relation":
                ds = [dist(m) for m in e.get("members", []) if m.get("geometry")]; d = min(ds, default=9999)
            else: d = dist(e)
            what = next((f"{k}={t[k]}" for k in ("historic", "memorial", "tourism", "landuse", "amenity", "route", "boundary", "leisure", "highway") if k in t), "?")
            rows.append((d, what, t.get("name", "")))
        rows.sort()
        rep["historic_or_burial_within_1500m"] = [r for r in rows if r[1].split("=")[0] in ("historic", "memorial", "landuse", "amenity")]
        rep["tourism_within_1500m"] = [r for r in rows if r[1].startswith("tourism")]
        rep["named_trails_routes"] = sorted({(r[0], r[1], r[2]) for r in rows if r[2] and r[1].split("=")[0] in ("route", "highway")})[:12]
        rep["nearest_any_path_m"] = min((r[0] for r in rows if r[1].startswith("highway")), default=None)
        rep["nearest_named_trail_m"] = min((r[0] for r in rows if r[2] and r[1].split("=")[0] in ("route", "highway")), default=None)
        rep["protected_land"] = sorted({r[2] for r in rows if r[1].split("=")[0] in ("boundary", "leisure") and r[2]})
    try:                                             # National Register points and areas within 2 km
        hits = []
        for lyr in range(0, 8):
            j = L.get("https://mapservices.nps.gov/arcgis/rest/services/cultural_resources/nrhp_locations/MapServer/%d/query" % lyr, tries=1, timeout=40,
                      params=dict(geometry=f"{lon},{lat}", geometryType="esriGeometryPoint", inSR=4326, distance=2000, units="esriSRUnit_Meter",
                                  spatialRel="esriSpatialRelIntersects", outFields="*", returnGeometry="false", f="json")).json()
            hits += [next((v for k, v in f["attributes"].items() if "NAME" in k.upper() and v), "?") for f in j.get("features", [])]
        rep["nrhp_within_2km"] = sorted(set(hits))
    except Exception as ex:
        rep["nrhp_within_2km"] = f"lookup failed ({type(ex).__name__})"
    try:
        j = L.get("https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Places_CouSub_ConCity_SubMCD/MapServer/1/query", params=dict(geometry=f"{lon},{lat}", geometryType="esriGeometryPoint",
                  inSR=4326, spatialRel="esriSpatialRelIntersects", outFields="BASENAME", returnGeometry="false", f="json")).json()
        rep["town"] = j["features"][0]["attributes"]["BASENAME"]
    except Exception: rep["town"] = "?"
    out[rank] = rep
    print("hit", rank, json.dumps(rep)[:1500])
json.dump(out, open("candidates/known_private.json", "w"), indent=1)
