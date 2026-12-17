"""Post images for X: one picture per file. Aerial, LiDAR, and LiDAR with a zoom callout. Same frame and quarter turn as the plates.
Each has a small crosshair on the site and a scale bar inside the picture, nothing else.
Usage: 09_cards.py <pick> [size_m] [shift_east_m] [shift_north_m]. Fetches what it needs and caches it in data/final.
No coordinates or place names."""
import json, pathlib, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import sources as S, style
from scipy import ndimage as ndi

pick = sys.argv[1]; size = float(sys.argv[2]) if len(sys.argv) > 2 else 400
sx, sy = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0, 0)
tag = f"{pick}_{int(size)}_{int(sx)}_{int(sy)}"; D = pathlib.Path("data/final")
N = 1600; WHITE, DARK, GOLD = (255, 255, 255), (28, 18, 10), (122, 44, 26)
SITE = (N / 2 - sy / size * N, N / 2 - sx / size * N)          # where the site lands after the quarter turn

def sf(px, weight="Semibold"):                                # the iPhone system font
    f = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", px)
    try: f.set_variation_by_name(weight)
    except Exception: pass
    return f

def base(img):
    return Image.fromarray(img).convert("RGB").resize((N, N), Image.LANCZOS).rotate(-90)

def cross(d, color, g=26, l=30, w=4):
    x, y = SITE
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        d.line([x + dx * g, y + dy * g, x + dx * (g + l), y + dy * (g + l)], fill=color, width=w)

def save(im, name):
    im.save(f"final/{name}.png"); im.save(f"final/{name}.jpg", quality=94, subsampling=0)

c0 = json.load(open("candidates/picks.json"))[pick]; epsg = c0["epsg"]; cx0, cy0 = c0["xy"][0] + sx, c0["xy"][1] + sy
box = lambda m: (cx0 - m / 2, cy0 - m / 2, cx0 + m / 2, cy0 + m / 2)
def cached(name, fn):
    f = D / f"{tag}_{name}.npy"
    if f.exists(): return np.load(f)
    v = fn(); np.save(f, v); return v
PAD = 100; k = int(PAD / 0.5)
dem = style.fill_nodata(cached("dem", lambda: S.dem(epsg, box(size + 2 * PAD), 0.5, "2023")))
lidar = style.render(dem, 0.5)[k:-k, k:-k]; aerial = cached("ortho", lambda: S.ct_image("Ortho_2023", epsg, box(size), 1400))

a = base(aerial); d = ImageDraw.Draw(a); cross(d, WHITE); save(a, "post_1_photo")
b = base(lidar); d = ImageDraw.Draw(b); cross(d, DARK); save(b, "post_2_lidar")

# third: the LiDAR again with a round zoom on the cellar hole
c = base(lidar); R = 330; zoom_m = 56; UP = 6
n0 = dem.shape[0]; si, sj = int(n0 / 2 + sy / 0.5), int(n0 / 2 - sx / 0.5)       # the site in the height grid
w = int((zoom_m / 2 + 40) / 0.5)                                                # shade a wider patch, keep the middle
fine = ndi.zoom(dem[si - w:si + w, sj - w:sj + w], UP, order=3)                 # smooth the surface to 8 cm steps
zr = style.render(fine, 0.5 / UP); m = int(40 / 0.5 * UP)
z = Image.fromarray(np.rot90(zr[m:-m, m:-m], k=-1).copy()).resize((2 * R, 2 * R), Image.LANCZOS)
x, y = SITE
cx, cy = 70 + R, N - 70 - R
mask = Image.new("L", (2 * R, 2 * R), 0); ImageDraw.Draw(mask).ellipse([0, 0, 2 * R - 1, 2 * R - 1], fill=255)
d = ImageDraw.Draw(c)
ang = np.arctan2(y - cy, x - cx); r0 = 34
d.line([cx + R * np.cos(ang), cy + R * np.sin(ang), x - r0 * np.cos(ang), y - r0 * np.sin(ang)], fill=GOLD, width=4)
c.paste(z, (cx - R, cy - R), mask); d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=GOLD, width=6)
d.ellipse([x - r0, y - r0, x + r0, y + r0], outline=GOLD, width=5)
d.text((x + 52, y + 4), "cellar hole", font=sf(50, "Bold"), fill=DARK, anchor="ls")
d.text((x + 52, y + 46), "farm site candidate", font=sf(34, "Medium"), fill=GOLD, anchor="ls")
save(c, "post_3_zoom")
print("post images ok")

# fourth: the old survey map, cleaned up and labelled. Own frame (400 m, pushed south) so no map lettering gets in.
from PIL import ImageFilter, ImageEnhance
msize, msx, msy = 400, 0, -103
mb = (c0["xy"][0] + msx - msize / 2, c0["xy"][1] + msy - msize / 2, c0["xy"][0] + msx + msize / 2, c0["xy"][1] + msy + msize / 2)
def topo():
    sh = S.topo_sheets(epsg, mb); old = S.pick_topo(sh, 1885, 1899)
    json.dump(dict(year=old[0]["year"]), open(D / f"{pick}_map_year.json", "w")); return S.read_topo(old, epsg, mb, 110)   # about the scan's own detail
f = D / f"{pick}_map_native.npy"
if f.exists(): t = np.load(f)
else: t = topo(); np.save(f, t)
yr = json.load(open(D / f"{pick}_map_year.json"))["year"]
m = Image.fromarray(t).convert("RGB").resize((N, N), Image.BICUBIC).filter(ImageFilter.GaussianBlur(5))   # smooth the scan's blocks away
m = ImageEnhance.Contrast(m).enhance(1.35)
m = m.filter(ImageFilter.UnsharpMask(radius=8, percent=90, threshold=2)).rotate(-90)
A = np.array(m).astype(int); g = (A.max(2) < 85) & (A.max(2) - A.min(2) < 28)   # black building marks, not the blue streams
lab, n = ndi.label(g); d = ImageDraw.Draw(m)
blobs = sorted(((int((lab == i).sum()), ndi.center_of_mass(lab == i)) for i in range(1, n + 1)), reverse=True)
houses = [c for a_, c in blobs if a_ > 900][:2]
for hy, hx in houses:
    d.ellipse([hx - 95, hy - 95, hx + 95, hy + 95], outline=GOLD, width=7)
    d.text((hx - 115, hy), f"house, {yr}", font=sf(52, "Bold"), fill=DARK, anchor="rm")
mx, my = N / 2 - msy / msize * N, N / 2 - msx / msize * N         # the cellar hole, after the quarter turn
for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
    d.line([mx + dx * 26, my + dy * 26, mx + dx * 60, my + dy * 60], fill=DARK, width=5)
d.text((mx - 80, my), "cellar hole today", font=sf(52, "Bold"), fill=DARK, anchor="rm")
d.text((60, N - 60), f"{yr} survey map", font=sf(64, "Bold"), fill=DARK, anchor="ls", stroke_width=8, stroke_fill=(255, 250, 225))
save(m, "post_4_map_1892")
import shutil; T = pathlib.Path("final/tweet"); T.mkdir(exist_ok=True)          # the three for the post, in order
for i, n in enumerate(("post_3_zoom", "post_1_photo", "post_4_map_1892"), 1): shutil.copy(f"final/{n}.jpg", T / f"{i}_{n[7:]}.jpg")
print("map ok | houses marked", len(houses))
