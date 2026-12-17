"""Verification board per hit: 2023 LiDAR, 2016 LiDAR, 1934 aerial, modern aerial, 1890s topo, 1950s topo.
Boards are private (old maps carry place names). Prints no coordinates."""
import json, pathlib, sys
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
import lidarlib as L, sources as S, style, plate

# 04_verify.py pilot 1 2 3   or   04_verify.py m3 4 7 9
SRC = sys.argv[1]; P = json.load(open("candidates/pilot.json" if SRC == "pilot" else "candidates/candidates.json")); RES = P["res"]
if SRC == "pilot": epsg = P["epsg"]; bx0, by0, bx1, by1 = P["box"]
out = pathlib.Path("viz/verify"); out.mkdir(parents=True, exist_ok=True)
D = pathlib.Path("data/verify"); D.mkdir(parents=True, exist_ok=True)
W = 720

def box(c, size):
    x, y = c["xy"] if "xy" in c else (bx0 + c["rc"][1] * RES, by1 - c["rc"][0] * RES)
    return (x - size / 2, y - size / 2, x + size / 2, y + size / 2)

def lidar(c, flight):
    f = D / f"{SRC}{c['rank']}_{flight}.npy"
    dem = np.load(f) if f.exists() else S.dem(epsg, box(c, 600), 0.5, flight)
    np.save(f, dem); dem = style.fill_nodata(dem)
    return dem, style.render(dem, 0.5)[200:1000, 200:1000]     # style on 600 m, show the middle 400 m

def panel(img, title, mark=None):
    im = Image.fromarray(img).convert("RGB").resize((W, W), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    if mark:                                                   # box showing the 400 m LiDAR window
        a = W * (1 - mark) / 2; d.rectangle([a, a, W - a, W - a], outline=style.INK, width=3)
    t = Image.new("RGB", (W, W + 44), plate.PAPER); t.paste(im, (0, 44))
    ImageDraw.Draw(t).text((4, 10), title, font=plate._font(24), fill=plate.INK)
    return t

rep = {}
for rank in map(int, sys.argv[2:]):
    c = next(x for x in P["top"] if x["rank"] == rank)
    if "epsg" in c: epsg = c["epsg"]
    d23, r23 = lidar(c, "2023"); d16, r16 = lidar(c, "2016")
    # do the same bumps and pits show in both flights?
    f = lambda d: (d - ndi.gaussian_filter(d, 6))[200:1000, 200:1000]
    agree = float(np.corrcoef(f(d23).ravel(), f(d16).ravel())[0, 1])
    q = 10; pit23 = float((ndi.grey_closing(d23, size=(29, 29)) - d23)[600 - q:600 + q, 600 - q:600 + q].max())
    pit16 = float((ndi.grey_closing(d16, size=(29, 29)) - d16)[600 - q:600 + q, 600 - q:600 + q].max())
    b4 = box(c, 400)
    a34 = S.ct_image("Historic_1934", epsg, b4)
    if a34.std() < 5: a34 = S.ct_image("Mosaic_1934_MAGIC", epsg, b4)   # the main 1934 layer has holes; the library mosaic fills them
    ortho = S.ct_image("Ortho_2023", epsg, b4)
    sheets = S.topo_sheets(epsg, b4)
    old = S.pick_topo(sheets, 1885, 1899); mid = S.pick_topo(sheets, 1940, 1959)
    t_old = S.read_topo(old, epsg, box(c, 1600), 900); t_mid = S.read_topo(mid, epsg, box(c, 800), 900)
    for name, a in (("2023", r23), ("2016", r16), ("1934", a34), ("ortho2023", ortho), ("topo_old", t_old), ("topo_mid", t_mid)):
        Image.fromarray(a).save(out / f"{SRC}{rank}_{name}.png")
    ps = [panel(r23, "LiDAR 2023 (400 m)"), panel(r16, "LiDAR 2016, second flight"), panel(a34, "Aerial photo 1934"),
          panel(ortho, "Aerial photo 2023"), panel(t_old, f"Topo {old[0]['year']}, 1:{old[0]['scale']:,} (1.6 km)", 0.25),
          panel(t_mid, f"Topo {mid[0]['year']}, 1:{mid[0]['scale']:,} (800 m)", 0.5)]
    board = Image.new("RGB", (3 * (W + 16) + 16, 2 * (W + 60) + 90), plate.PAPER)
    ImageDraw.Draw(board).text((16, 18), f"{'Pilot' if SRC == 'pilot' else 'M3'} hit {rank}: {c['kind']}   walls {c['walls_m']} m   pits {c['pits']}   {c.get('dam') or c.get('check', '')}",
                               font=plate._font(34), fill=plate.INK)
    for k, p in enumerate(ps): board.paste(p, (16 + (k % 3) * (W + 16), 80 + (k // 3) * (W + 60)))
    board.save(out / f"board_{SRC}{rank}.png")
    rep[rank] = dict(flights_agree=round(agree, 2), pit_depth_2023=round(pit23, 2), pit_depth_2016=round(pit16, 2),
                     topo_old=old[0]["year"], topo_mid=mid[0]["year"])
    print("hit", rank, rep[rank])
json.dump(rep, open(D / f"report_{SRC}.json", "w"), indent=1)
