"""Step 0b: scan one block at 1 m and score 1 km tiles for wall lines vs swamp and roads, to choose where to look closer.
Usage: 00_block_scan.py <site key from config.local.yaml> [size_m]. Prints tile ids only, no coordinates."""
import sys, json, pathlib
import yaml, numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology
from PIL import Image, ImageDraw
import lidarlib as L, sources as S, style
site, size = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6000
dx, dy = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0, 0)
s = yaml.safe_load(open("config.local.yaml"))["sites"][site]
epsg, x0, y0, x1, y1 = L.box_around(s["lat"], s["lon"], size)
b = (x0 + dx, y0 + dy, x1 + dx, y1 + dy)
tag = f"{site}_{size}_{int(dx)}_{int(dy)}"
out = pathlib.Path("data/scan"); out.mkdir(parents=True, exist_ok=True)
f = out / f"{tag}_1m.npy"
if f.exists(): dem = np.load(f)
else:
    dem = S.dem(epsg, b, res=1.0, flight="2023"); np.save(f, dem)
dem = style.fill_nodata(dem)
slope = style.slope_deg(ndi.gaussian_filter(dem, 2), 1.0)
flat = slope < 0.6                      # water / swamp / fields
# wall-like: thin bumps 15 cm-1.5 m high, long and skinny
th = dem - ndi.grey_opening(dem, size=(7, 7))
m = (th > 0.15) & (th < 1.5) & (slope < 15)
m = morphology.remove_small_objects(m, 20)
lab = measure.label(m, connectivity=2)
keep = np.zeros(lab.max() + 1, bool)
for r in measure.regionprops(lab):
    if r.major_axis_length > 35 and r.minor_axis_length < 9: keep[r.label] = True
wall = keep[lab]
_, wc = S.forest_worldcover(epsg, b, px=size // 10)
tree = np.kron(wc == 10, np.ones((10, 10), bool))
try:
    _, el = S.osm(epsg, b)
    from pyproj import Transformer
    t = Transformer.from_crs(4326, epsg, always_xy=True)
    mod = np.zeros(dem.shape, bool)
    for e in el:
        tg = e.get("tags", {}); c = e.get("center") or e
        if "lon" not in c: continue
        if tg.get("highway") in ("path", "footway", "track", "bridleway") or "waterway" in tg: continue
        px, py = t.transform(c["lon"], c["lat"]); i, j = int(b[3] - py), int(px - b[0])
        if 0 <= i < size and 0 <= j < size: mod[i, j] = True
    mod = ndi.binary_dilation(mod, iterations=60)
    json.dump(el, open(out / f"{tag}_osm.json", "w"))
except Exception as ex:
    mod = np.zeros(dem.shape, bool); print("osm skipped", type(ex).__name__)
rows = []
for i in range(0, size - 999, 500):
    for j in range(0, size - 999, 500):
        w = np.s_[i:i + 1000, j:j + 1000]
        rows.append(dict(id=f"r{i//500}c{j//500}", wall=round(float(wall[w].mean()) * 1000, 1), flat=round(float(flat[w].mean()), 2),
                         tree=round(float(tree[w].mean()), 2), modern=round(float(mod[w].mean()), 2)))
for r in rows: r["score"] = round(r["wall"] * (r["tree"] > 0.9) * (r["flat"] < 0.08) * (1 - r["modern"]), 1)
rows.sort(key=lambda r: -r["score"])
json.dump(dict(epsg=epsg, box=b, rows=rows), open(out / f"{tag}_tiles.json", "w"))
for r in rows[:8]: print(r)
# overview with wall hits in white + top tile ids
im = Image.fromarray(style.render(dem[::3, ::3], 3.0)).convert("RGB")
ov = np.array(im); ov[wall[::3, ::3]] = style.INK; im = Image.fromarray(ov); d = ImageDraw.Draw(im)
for k, r in enumerate(rows[:6]):
    i, j = int(r["id"][1:].split("c")[0]) * 500, int(r["id"].split("c")[1]) * 500
    d.rectangle([j / 3, i / 3, (j + 1000) / 3, (i + 1000) / 3], outline=style.INK); d.text((j / 3 + 4, i / 3 + 4), f"{k+1} {r['id']}", fill=style.INK)
pathlib.Path("viz/previews").mkdir(parents=True, exist_ok=True); im.save(f"viz/previews/scan_{tag}.png")
