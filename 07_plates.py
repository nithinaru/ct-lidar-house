"""M4 final plates: aerial | LiDAR (2-panel) and aerial | LiDAR | old survey map (3-panel), all on the same box.
Usage: 07_plates.py <pick name from candidates/picks.json> <label> [size_m] [shift_east_m] [shift_north_m] [2|3|both] [quarter turns]
Shift moves the frame (not the crosshair) so map lettering stays out. No coordinates or place names in the output."""
import json, pathlib, sys
import numpy as np
from PIL import Image, ImageDraw
import sources as S, style, plate

pick, label = sys.argv[1], sys.argv[2]
size = float(sys.argv[3]) if len(sys.argv) > 3 else 500
sx, sy = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (0, 0)
which = sys.argv[6] if len(sys.argv) > 6 else 'both'
turns = int(sys.argv[7]) if len(sys.argv) > 7 else 0      # rotate every panel the same way so the frame can't be laid straight onto a map
c = json.load(open("candidates/picks.json"))[pick]      # sites are pinned by position; rank numbers move when the scan is re-ranked
epsg = c["epsg"]; x, y = c["xy"]; cx, cy = x + sx, y + sy
box = lambda s: (cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2)
D = pathlib.Path("data/final"); D.mkdir(parents=True, exist_ok=True); out = pathlib.Path("final"); out.mkdir(exist_ok=True)
N = 1100; tag = f"{pick}_{int(size)}_{int(sx)}_{int(sy)}"

def cached(name, fn):
    f = D / f"{tag}_{name}.npy"
    if f.exists(): return np.load(f)
    a = fn(); np.save(f, a); return a

pad = 100                                             # style on a wider window so the edges don't go dark
dem = style.fill_nodata(cached("dem", lambda: S.dem(epsg, box(size + 2 * pad), 0.5, "2023")))
k = int(pad / 0.5); lidar = style.render(dem, 0.5)[k:-k, k:-k]
aerial = cached("ortho", lambda: S.ct_image("Ortho_2023", epsg, box(size), 1400))
def topo():
    sh = S.topo_sheets(epsg, box(size)); old = S.pick_topo(sh, 1885, 1899)
    json.dump(dict(year=old[0]["year"]), open(D / f"{tag}_topo.json", "w")); return S.read_topo(old, epsg, box(size), 900)
old = cached("topo", topo); year = json.load(open(D / f"{tag}_topo.json"))["year"]

def panel(a):
    im = Image.fromarray(a).convert("RGB").resize((N, N), Image.LANCZOS); d = ImageDraw.Draw(im)
    px, py = N / 2 - sx / size * N, N / 2 + sy / size * N      # the site, wherever the frame went
    g, l = 34, 46
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):          # open crosshair: white under, ink over
        p = [px + dx * g, py + dy * g, px + dx * (g + l), py + dy * (g + l)]
        d.line(p, fill=(255, 255, 255), width=7); d.line(p, fill=style.INK, width=3)
    return im.rotate(-90 * turns) if turns else im

def sheet(panels, caps, name, sub):
    gap, cap = 26, 64
    W = len(panels) * N + (len(panels) - 1) * gap
    im = Image.new("RGB", (W, N + cap), plate.PAPER); d = ImageDraw.Draw(im)
    for i, (p, t) in enumerate(zip(panels, caps)):
        x0 = i * (N + gap); im.paste(p, (x0, 0)); d.rectangle([x0, 0, x0 + N - 1, N - 1], outline=plate.INK, width=2)
        d.text((x0 + N / 2, N + cap / 2 + 4), t, font=plate._font(30, italic=True), fill=plate.INK, anchor="mm")
    plate.plate(np.array(im), size / N, label, 100, sub, north=not turns).save(out / name)

A, Li, T = panel(aerial), panel(lidar), panel(old)
slug = label.lower().replace(" ", "_")
if which in ("2", "both"): sheet([A, Li], ["Aerial photograph, 2023", "Bare earth, airborne LiDAR, 2023"], f"{slug}_2panel.png", "The same ground, with and without the trees")
if which in ("3", "both"): sheet([A, Li, T], ["Aerial photograph, 2023", "Bare earth, airborne LiDAR, 2023", f"Topographic survey, {year}"], f"{slug}_3panel.png",
      f"The same ground in 2023, under the trees, and as surveyed in {year}")
T.save(D / f"{tag}_topo_check.png")
print("plates ok", label, "| survey year", year)
