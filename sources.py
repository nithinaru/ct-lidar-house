"""Data fetchers: CT LiDAR, forest cover, old topo sheets, OSM. Nothing here prints coordinates."""
import io, re
import numpy as np, rasterio, requests
from rasterio.warp import transform_bounds, reproject, Resampling
from rasterio.windows import from_bounds
from rasterio.transform import from_bounds as tf_from_bounds
import lidarlib as L

CT = "https://cteco.uconn.edu/ctraster/rest/services/elevation/{}/ImageServer/exportImage"
USGS = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
PC = "https://planetarycomputer.microsoft.com/api/stac/v1"
TNM = "https://tnmaccess.nationalmap.gov/api/v1/products"
FT = 0.3048


def dem(epsg, b, res=0.5, flight="2023", chunk=2000):
    """Bare-earth DEM in meters for a UTM box. flight: '2023' / '2016' (CT ECO, feet) or '3dep'."""
    x0, y0, x1, y1 = b
    n = int(round((x1 - x0) / res)); m = int(round((y1 - y0) / res))
    url, k = (USGS, 1.0) if flight == "3dep" else (CT.format(f"Statewide{flight}"), FT)
    out = np.full((m, n), np.nan, "float32")
    for r0 in range(0, m, chunk):
        for c0 in range(0, n, chunk):
            h, w = min(chunk, m - r0), min(chunk, n - c0)
            bb = (x0 + c0 * res, y1 - (r0 + h) * res, x0 + (c0 + w) * res, y1 - r0 * res)
            # service wants one size value per axis; ask square-safe
            rr = L.get(url, timeout=300, params=dict(bbox=",".join(map(str, bb)), bboxSR=epsg, imageSR=epsg, size=f"{w},{h}",
                       format="tiff", pixelType="F32", interpolation="RSP_BilinearInterpolation", f="image"))
            with rasterio.open(io.BytesIO(rr.content)) as ds:
                d = ds.read(1).astype("float32")
            d[(d < -100) | (d > 1e5)] = np.nan
            out[r0:r0 + h, c0:c0 + w] = d * k
    return out


def _catalog():
    import pystac_client, planetary_computer as pc
    return pystac_client.Client.open(PC, modifier=pc.sign_inplace)


def _warp_to_box(href, epsg, b, px, bands, resampling=Resampling.bilinear):
    """Read part of a remote raster onto our box grid. Returns (bands, px, px) float32 with nan where empty."""
    dst_tf = tf_from_bounds(*b, px, px)
    with rasterio.open(href) as ds:
        out = np.zeros((len(bands), px, px), "float32")
        for i, bd in enumerate(bands):
            reproject(rasterio.band(ds, bd), out[i], dst_transform=dst_tf, dst_crs=f"EPSG:{epsg}",
                      resampling=resampling, dst_nodata=0)
    return out


def forest_worldcover(epsg, b, px=200):
    """Share of the box that's tree cover (ESA WorldCover class 10, 10 m)."""
    ll = L.to_lonlat(epsg, *b)
    items = list(_catalog().search(collections=["esa-worldcover"], bbox=list(ll)).items())
    yr = lambda i: int(str(i.properties.get("start_datetime") or i.datetime)[:4])
    top = max(yr(i) for i in items)
    a = np.zeros((px, px), "float32")
    for it in [i for i in items if yr(i) == top]:
        t = _warp_to_box(it.assets["map"].href, epsg, b, px, [1], Resampling.nearest)[0]
        a = np.where(a > 0, a, t)
    ok = a > 0
    return dict(tree=round(float((a[ok] == 10).mean()), 3), water_wet=round(float(np.isin(a[ok], (80, 90)).mean()), 3),
                built=round(float((a[ok] == 50).mean()), 3), year=top), a


def forest_ndvi(epsg, b, px=1000):
    """Cross-check from NAIP: mosaic every sheet of the newest year, NDVI from NIR and red."""
    ll = L.to_lonlat(epsg, *b)
    items = list(_catalog().search(collections=["naip"], bbox=list(ll)).items())
    yr = max(i.datetime.year for i in items)
    mos = np.zeros((4, px, px), "float32"); have = np.zeros((px, px), bool)
    for it in [i for i in items if i.datetime.year == yr]:
        a = _warp_to_box(it.assets["image"].href, epsg, b, px, [1, 2, 3, 4])
        new = (a.sum(0) > 0) & ~have
        mos[:, new] = a[:, new]; have |= new
    red, nir = mos[0], mos[3]
    nd = (nir - red) / (nir + red + 1e-6)
    # NAIP numbers aren't calibrated, so forest NDVI sits low (~0.2). 0.1 splits trees from water/roads/bare.
    month = max(i.datetime for i in items).month
    return dict(ndvi_veg=round(float((nd[have] > 0.1).mean()), 3), ndvi_median=round(float(np.median(nd[have])), 2),
                covered=round(float(have.mean()), 3), year=yr, month=month), mos


def topo_sheets(epsg, b):
    """Every historical topo sheet touching the box, with year, scale and how much of the box it covers."""
    w, s, e, n = L.to_lonlat(epsg, *b)
    out, off = [], 0
    while True:
        j = L.get(TNM, params=dict(datasets="Historical Topographic Maps", bbox=f"{w},{s},{e},{n}", prodFormats="GeoTIFF",
                                   max=100, offset=off, outputFormat="JSON")).json()
        out += j.get("items", []); off += 100
        if off >= j.get("total", 0):
            break
    sheets = []
    for i in out:
        t = i["title"]
        url = next((u for u in [i.get("downloadURL")] + list((i.get("urls") or {}).values()) if u and u.lower().endswith(".tif")), None)
        sc = re.search(r"1:(\d+)-scale", t); yr = re.search(r"(\d{4})\s*$", t)
        bb = i.get("boundingBox") or {}
        cover = 0.0
        if bb:
            ox = max(0, min(e, bb["maxX"]) - max(w, bb["minX"])); oy = max(0, min(n, bb["maxY"]) - max(s, bb["minY"]))
            cover = ox * oy / ((e - w) * (n - s))
        if url and sc and yr:
            sheets.append(dict(title=t, year=int(yr.group(1)), scale=int(sc.group(1)), cover=round(cover, 2), url=url))
    return sheets


def pick_topo(sheets, y0, y1):
    """Most detailed sheets in a year range. Finest scale wins; one sheet per quad so a box on a quad edge is covered."""
    c = [s for s in sheets if y0 <= s["year"] <= y1 and s["cover"] > 0.02]
    if not c:
        return []
    scale = min(s["scale"] for s in c)
    if scale <= 31680:  # 24k and 31,680 are the same survey; take the 24k print when both exist
        scale = min(s["scale"] for s in c)
    c = [s for s in c if s["scale"] == scale]
    mid = (y0 + y1) / 2
    by_quad = {}
    for s in sorted(c, key=lambda s: abs(s["year"] - mid)):
        by_quad.setdefault(s["title"].split(" for ")[-1].rsplit(" ", 1)[0], s)
    return sorted(by_quad.values(), key=lambda s: -s["cover"])


def read_topo(picked, epsg, b, px=1000):
    """Mosaic the picked sheets onto the box. Biggest coverage goes on top."""
    out = np.zeros((px, px, 3), "uint8")
    for sh in reversed(picked):
        a = _warp_to_box("/vsicurl/" + sh["url"], epsg, b, px, [1, 2, 3]).transpose(1, 2, 0)
        m = a.sum(2) > 0
        out[m] = a[m].astype("uint8")
    return out


def osm(epsg, b):
    """Modern stuff to stay away from, plus anything already tagged historic."""
    w, s, e, n = L.to_lonlat(epsg, *b)
    bb = f"({s},{w},{n},{e})"
    keys = ("highway", "power", "railway", "building", "waterway", "historic")
    q = "[out:json][timeout:90];(" + "".join(f'nwr["{k}"]{bb};' for k in keys) + ");out tags center;"
    import time
    el = None
    for i, host in enumerate(("https://overpass-api.de", "https://overpass.kumi.systems") * 3):
        try:
            r = requests.post(host + "/api/interpreter", data={"data": q}, headers=L.UA, timeout=120)
            el = r.json()["elements"]
            break
        except Exception:
            time.sleep(5 * (i + 1))
    if el is None:
        raise RuntimeError("overpass down")
    counts = {k: sum(k in x.get("tags", {}) for x in el) for k in keys}
    hist = sorted({x["tags"]["historic"] for x in el if "historic" in x.get("tags", {})})
    return dict(counts=counts, historic_kinds=hist), el


def osm_layers(epsg, b, res=1.0):
    """Rasterised OSM on the box grid: modern (stay away), tracks (old roads maybe), water, plus counts."""
    import time
    from rasterio.features import rasterize
    from shapely.geometry import LineString, Polygon, Point
    from pyproj import Transformer
    w, s, e, n = L.to_lonlat(epsg, *b)
    pad = 0.002
    bb = f"({s - pad},{w - pad},{n + pad},{e + pad})"
    keys = ("highway", "power", "railway", "building", "waterway", "historic", "man_made", "leisure", "landuse")
    q = "[out:json][timeout:120];(" + "".join(f'nwr["{k}"]{bb};' for k in keys) + ");out tags geom;"
    el = None
    for i, host in enumerate(("https://overpass-api.de", "https://overpass.kumi.systems", "https://overpass.private.coffee") * 2):
        try:
            el = requests.post(host + "/api/interpreter", data={"data": q}, headers=L.UA, timeout=100).json()["elements"]
            break
        except Exception:
            time.sleep(5 * (i + 1))
    if el is None:
        raise RuntimeError("overpass down")
    t = Transformer.from_crs(4326, epsg, always_xy=True)
    px = int(round((b[2] - b[0]) / res)); tf = tf_from_bounds(*b, px, px)
    groups = dict(modern=[], tracks=[], water=[], historic=[])
    old_road = ("path", "footway", "track", "bridleway")
    for x in el:
        tg = x.get("tags", {})
        if "geometry" in x:
            pts = [t.transform(p["lon"], p["lat"]) for p in x["geometry"]]
            if len(pts) < 2: continue
            g = Polygon(pts) if (len(pts) > 3 and pts[0] == pts[-1] and "highway" not in tg and "waterway" not in tg) else LineString(pts)
        elif "lon" in x:
            g = Point(*t.transform(x["lon"], x["lat"]))
        else:
            continue
        if "historic" in tg: groups["historic"].append(g.buffer(30))
        if "building" in tg: groups["modern"].append(g.buffer(40))
        elif tg.get("highway") in old_road: groups["tracks"].append(g.buffer(6))
        elif "highway" in tg: groups["modern"].append(g.buffer(18))
        elif "railway" in tg or "power" in tg: groups["modern"].append(g.buffer(25))
        elif tg.get("leisure") in ("pitch", "park", "golf_course") or tg.get("landuse") in ("residential", "cemetery", "quarry", "industrial", "commercial"):
            groups["modern"].append(g.buffer(20))
        elif "waterway" in tg or tg.get("natural") == "water": groups["water"].append(g.buffer(8))
    out = {k: (rasterize(v, out_shape=(px, px), transform=tf, fill=0, default_value=1).astype(bool) if v else np.zeros((px, px), bool))
           for k, v in groups.items()}
    out["n"] = {k: len(v) for k, v in groups.items()}
    return out


def ct_image(layer, epsg, b, px=1400):
    """CT ECO imagery (e.g. 'Historic_1934', 'Ortho_2023') on our box. Returns uint8 RGB."""
    from PIL import Image
    r = L.get(f"https://cteco.uconn.edu/ctraster/rest/services/images/{layer}/ImageServer/exportImage", timeout=240,
              params=dict(bbox=",".join(map(str, b)), bboxSR=epsg, imageSR=epsg, size=f"{px},{px}", format="png", f="image"))
    return np.array(Image.open(io.BytesIO(r.content)).convert("RGB"))


def tiger_roads(epsg, b):
    """Modern public roads from the Census (steadier than the OSM server). Returns shapely lines in our UTM grid.
    Keeps highways and local streets (S1100-S1400); leaves out trails and woods roads, which may be old roads."""
    from shapely.geometry import LineString
    from pyproj import Transformer
    w, s, e, n = L.to_lonlat(epsg, *b)
    base = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Transportation/MapServer"
    t = Transformer.from_crs(4326, epsg, always_xy=True); out = []
    for layer in (2, 6, 8):                         # primary, secondary, local
        try:
            j = L.get(f"{base}/{layer}/query", tries=2, params=dict(geometry=f"{w},{s},{e},{n}", geometryType="esriGeometryEnvelope", inSR=4326,
                      spatialRel="esriSpatialRelIntersects", outFields="MTFCC", returnGeometry="true", outSR=4326, f="json")).json()
        except Exception:
            continue
        for f in j.get("features", []):
            if f["attributes"].get("MTFCC") in ("S1100", "S1200", "S1300", "S1400"):
                for path in f["geometry"].get("paths", []):
                    if len(path) > 1: out.append(LineString([t.transform(*p) for p in path]))
    return out
