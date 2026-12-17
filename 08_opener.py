"""Opener image: the 1 km square with the densest wall grid and nothing modern in it. No roads, tracks, ponds or buildings.
Turned a quarter turn like the plates. Run after 05_scan.py. Prints no coordinates."""
import json, pathlib, pickle
import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import box as sbox
import style, plate

D = pathlib.Path("data/m3"); W = 1000; PADM = 100
picks = json.load(open("candidates/picks.json")) if pathlib.Path("candidates/picks.json").exists() else {}
best = None; npass = 0
for d in sorted(D.iterdir()):
    if not (d / "dem.npy").exists() or not (d / "osm.pkl").exists(): continue
    j = json.load(open(d / "cands.json"))
    if j.get("skipped"): continue
    dem = style.fill_nodata(np.load(d / "dem.npy"))[::2, ::2]            # 1 m is plenty for picking
    n = dem.shape[0]; slope = style.slope_deg(ndi.gaussian_filter(dem, 2), 1.0)
    wm = np.zeros((n, n), "float32")                                       # metres of straight wall the real detector found, per hit
    for c in j["cands"]: wm[int(c["rc"][0] // 2), int(c["rc"][1] // 2)] += c["walls_m"]
    o = pickle.load(open(d / "osm.pkl", "rb"))                              # our own cache file
    flat = ndi.binary_opening(slope < 0.4, iterations=12)                  # ponds and mown fields
    bad = o["modern"][:n, :n] | o["water"][:n, :n] | flat                  # roads, buildings, power lines, streams, ponds
    trk = o["tracks"][:n, :n]                                              # old woods lanes: allowed, but fewer is better
    c0 = next((c for c in j["cands"]), None)
    if c0 is None: continue
    x0 = c0["xy"][0] - c0["rc"][1] * 0.5; y1 = c0["xy"][1] + c0["rc"][0] * 0.5; epsg = c0["epsg"]
    roads = pickle.load(open(d / "roads.pkl", "rb")) if (d / "roads.pkl").exists() else []
    for i in range(PADM, n - W - PADM + 1, 100):
        for k in range(PADM, n - W - PADM + 1, 100):
            if bad[i:i + W, k:k + W].mean() > 0.001: continue
            bx = sbox(x0 + k, y1 - i - W, x0 + k + W, y1 - i)
            if any(r.intersects(bx) for r in roads): continue
            if any(p["epsg"] == epsg and bx.buffer(500).contains(__import__("shapely.geometry", fromlist=["Point"]).Point(*p["xy"])) for p in picks.values() if isinstance(p, dict)): continue
            s = float(wm[i:i + W, k:k + W].sum()) * (1 - min(40 * float(trk[i:i + W, k:k + W].mean()), 0.8)); npass += 1
            if best is None or s > best[0]: best = (s, d.name, i, k)
assert best, "no clean 1 km window found"
s, tile, i, k = best
dem = style.fill_nodata(np.load(D / tile / "dem.npy"))
p = int(PADM / 0.5); a, b = 2 * i, 2 * k
rgb = style.render(dem[a - p:a + 2 * W + p, b - p:b + 2 * W + p], 0.5)[p:-p, p:-p]
rgb = np.rot90(rgb, k=-1).copy()                                            # quarter turn clockwise, same as the plates
pathlib.Path("final").mkdir(exist_ok=True)
plate.plate(rgb, 0.5, "One square kilometre of forest floor", 200, "Stone walls under the trees. Bare earth from airborne LiDAR, 2023", north=False).save("final/opener_wall_grid.png")
print("opener ok | clean squares to choose from", npass, "| score", int(s))
