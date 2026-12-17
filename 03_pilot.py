"""M2 pilot: 3x3 km around the M1 tile. Find features, group them into complexes, rank, contact sheet.
Whole complexes (mill seat, farmstead, hamlet) always rank above lone walls. Prints no coordinates."""
import json, pathlib, sys
import numpy as np, yaml
from scipy import ndimage as ndi
from skimage import measure
from PIL import Image, ImageDraw
import lidarlib as L, sources as S, style, detect, plate

RES, SIZE = 0.5, 3000
R = lambda m: int(m / RES)
cfg = yaml.safe_load(open("config.local.yaml")); m1 = cfg["m1_tile"]
epsg = m1["epsg"]; scan = json.load(open(f"data/scan/{m1['scan']}_tiles.json"))
sx0, sy0, sx1, sy1 = scan["box"]; T = {r["id"]: r for r in scan["rows"]}
tr, tc = int(m1["id"][1:].split("c")[0]), int(m1["id"].split("c")[1])
# slide a 3 km window over the scan block; keep the M1 tile inside, take the best-scoring spot
best = None
for r in range(max(0, tr - 4), tr + 1):
    for c in range(max(0, tc - 4), tc + 1):
        ids = [f"r{r+a}c{c+b}" for a in (0, 2, 4) for b in (0, 2, 4)]
        if all(i in T for i in ids):
            sc = sum(T[i]["score"] for i in ids)
            if best is None or sc > best[0]: best = (sc, r, c)
_, r0, c0 = best
b = (sx0 + c0 * 500, sy1 - r0 * 500 - SIZE, sx0 + c0 * 500 + SIZE, sy1 - r0 * 500)
D = pathlib.Path("data/pilot"); D.mkdir(parents=True, exist_ok=True)
out = pathlib.Path("viz/m2"); out.mkdir(parents=True, exist_ok=True)

def cached(name, fn):
    f = D / name
    if f.exists(): return np.load(f)
    a = fn(); np.save(f, a); return a

dem = style.fill_nodata(cached("dem_2023_05.npy", lambda: S.dem(epsg, b, RES, "2023")))
n = dem.shape[0]
import pickle
of = D / "osm.pkl"                                  # cache it: the OSM server is flaky
if of.exists(): osm = pickle.load(open(of, "rb"))
else:
    osm = S.osm_layers(epsg, b, 1.0); pickle.dump(osm, open(of, "wb"))
up2 = lambda a: np.kron(a, np.ones((2, 2), bool))
modern, tracks, water = up2(osm["modern"]), up2(osm["tracks"]), up2(osm["water"])
tree = cached("tree.npy", lambda: S.forest_worldcover(epsg, b, px=300)[1]) == 10
tree = np.kron(tree, np.ones((20, 20), bool))
naip = cached("naip.npy", lambda: S.forest_ndvi(epsg, b, px=3000)[1][:3].astype("uint8"))

mf = D / "features.pkl"
if mf.exists(): masks, pits = pickle.load(open(mf, "rb"))
else:
    masks, pits = detect.find(dem, RES); pickle.dump((masks, pits), open(mf, "wb"))
# long straight fat banks are railbeds and causeways, not dams
lab = measure.label(masks["banks"]); infra = np.zeros(dem.shape, bool)
for r in measure.regionprops(lab):
    if r.major_axis_length * RES > 250: infra[lab == r.label] = True
modern |= ndi.binary_dilation(infra, iterations=40)
modern |= ndi.binary_dilation(~tree, iterations=R(40) // 8, structure=np.ones((17, 17)))   # clearings, yards, fields
keep = ~modern & tree
walls = masks["wall_lines"] & keep & ~masks["flat"]
chan = detect.lines(masks["channels"]) & keep
banks = masks["banks"] & keep & ~infra
wet = ndi.binary_dilation(water | masks["flat"], iterations=30)

def near(mask, radius):       # how many metres of line (or px of blob) within radius, per pixel
    return ndi.uniform_filter(mask.astype("float32"), 2 * R(radius) + 1) * (2 * R(radius) + 1) ** 2
wall_m = near(walls, 75) * RES; chan_m = near(chan, 100) * RES
track_near = ndi.binary_dilation(tracks, iterations=R(60) // 4, structure=np.ones((9, 9)))
rough = near(masks["pits"], 60) * RES * RES            # m2 of hollows nearby: boulder fields and stream beds score high
pit_map = np.zeros(dem.shape, bool)
P = [p for p in pits if keep[int(p["rc"][0]), int(p["rc"][1])] and p["depth"] >= 0.7 and p["square"] >= 0.62 and 12 <= p["area"] <= 150
     and not wet[int(p["rc"][0]), int(p["rc"][1])]]
for p in P: pit_map[int(p["rc"][0]), int(p["rc"][1])] = True
pit_n = near(pit_map, 75)
P = [p for p in P if pit_n[int(p["rc"][0]), int(p["rc"][1])] <= 4.5 and rough[int(p["rc"][0]), int(p["rc"][1])] < 400]

cands = []
for p in P:                                    # farmstead: a boxy pit inside straight walls
    i, j = int(p["rc"][0]), int(p["rc"][1]); wm = float(wall_m[i, j])
    if wm < 80: continue
    s = 10 + min(wm / 50, 6) + 2 * min(pit_n[i, j] - 1, 2) + 2 * bool(track_near[i, j]) + 4 * (p["square"] - 0.62) / 0.38 + min(p["depth"], 2)
    cands.append(dict(kind="farmstead", rc=(i, j), score=float(s + 2 * p["bump"]), walls_m=int(wm), pits=int(round(pit_n[i, j])), old_road=bool(track_near[i, j]),
                      check="centre bump in pit: maybe a chimney base, check old maps" if p["bump"] else ""))
for dm in detect.dams(dem, RES, banks, water):   # mill seat: a real dam (see detect.dams), better with a race or cellar nearby
    i, j = dm["rc"]
    if not keep[i, j]: continue
    cm = float(chan_m[i, j])
    s = 14 + min(cm / 30, 4) + 2 * min(pit_n[i, j], 3) + min(wall_m[i, j] / 80, 3) + min(dm["step_m"], 2)
    cands.append(dict(kind="mill seat", rc=(i, j), score=float(s), walls_m=int(wall_m[i, j]), pits=int(round(pit_n[i, j])), channel_m=int(cm),
                      dam=f"dam {dm['length_m']} m long, {dm['height_m']} m high, pond side {int(dm['pond_flat'] * 100)}% flat"))
def nms(cs, d):
    out = []
    for c in sorted(cs, key=lambda c: -c["score"]):
        if all(np.hypot(c["rc"][0] - t["rc"][0], c["rc"][1] - t["rc"][1]) > R(d) for t in out): out.append(c)
    return out
open_frac = ndi.uniform_filter((~tree).astype('float32'), 2 * R(150) + 1)   # yards, campgrounds and fields nearby = lived-in today
cands = [c for c in cands if open_frac[c['rc']] < 0.03]
cands = nms(cands, 150)
farms = [c for c in cands if c["kind"] == "farmstead"]
for c in farms:                                # hamlet: 3+ separate farmsteads within 400 m
    k = sum(1 for o in farms if o is not c and np.hypot(c["rc"][0] - o["rc"][0], c["rc"][1] - o["rc"][1]) < R(400))
    if k >= 2: c["score"] += 5; c["kind"] = "hamlet?"
step = R(100)
for i in range(step // 2, n, step):            # lone walls: always below any complex
    for j in range(step // 2, n, step):
        wm = float(wall_m[i, j])
        if wm > 200 and keep[i, j] and open_frac[i, j] < 0.03:
            cands.append(dict(kind="walls only", rc=(i, j), score=min(wm / 100, 8), walls_m=int(wm), pits=0))
top = nms(cands, 150)
kinds = {k: sum(c["kind"] == k for c in top) for k in ("mill seat", "hamlet?", "farmstead", "walls only")}
top = top[:12]

Lyr = style.layers(dem, RES); rgb = style.render(dem, RES, Lyr)
traced = style.trace(rgb, ndi.binary_dilation(walls), ndi.binary_dilation(pit_map, iterations=R(4)))
h = R(150); tiles = []
for k, c in enumerate(top):
    i = int(np.clip(c["rc"][0], h, n - h)); j = int(np.clip(c["rc"][1], h, n - h))
    a = Image.fromarray(traced[i - h:i + h, j - h:j + h]).resize((600, 600), Image.LANCZOS)
    ph = Image.fromarray(naip[:, (i - h) // 2:(i + h) // 2, (j - h) // 2:(j + h) // 2].transpose(1, 2, 0)).resize((600, 600), Image.LANCZOS)
    t = Image.new("RGB", (1210, 650), plate.PAPER); t.paste(a, (0, 50)); t.paste(ph, (610, 50))
    extra = c["dam"] if "dam" in c else ("on old road/path" if c.get("old_road") else "")
    if c.get("check"): extra += "   * centre bump: chimney base?"
    ImageDraw.Draw(t).text((6, 12), f"{k+1}. {c['kind']}   score {c['score']:.1f}   walls {c['walls_m']} m   pits {c['pits']}   {extra}",
                           font=plate._font(22), fill=plate.INK)
    tiles.append(t); c["rank"] = k + 1
sheet = Image.new("RGB", (2 * 1230, -(-len(tiles) // 2) * 670 + 20), plate.PAPER)
for k, t in enumerate(tiles): sheet.paste(t, (10 + (k % 2) * 1230, 10 + (k // 2) * 670))
sheet.save(out / "m2_contact_sheet.png")
ov = Image.fromarray(traced[::3, ::3]); d = ImageDraw.Draw(ov)
for c in top:
    y, x = c["rc"][0] / 3, c["rc"][1] / 3
    d.rectangle([x - 50, y - 50, x + 50, y + 50], outline=style.INK, width=3); d.text((x - 44, y - 48), str(c["rank"]), font=plate._font(34), fill=style.INK)
plate.plate(np.array(ov), RES * 3, "Pilot, 9 square km", 500).save(out / "m2_overview.png")
pathlib.Path("candidates").mkdir(exist_ok=True)
json.dump(dict(epsg=epsg, box=b, res=RES, top=top), open("candidates/pilot.json", "w"), indent=1)
cfg["pilot_box"] = dict(epsg=epsg, box=[float(x) for x in b])
pathlib.Path("config.local.yaml").write_text("# private: real preview centers. gitignored.\n" + yaml.safe_dump(cfg, sort_keys=False))
print("pilot ok | forest", round(float(tree.mean()), 2), "| masked modern", round(float(modern.mean()), 2), "| wall km", round(walls.sum() * RES / 1000, 1),
      "| pits", len(P), "| osm", osm["n"], "| hits", kinds)
