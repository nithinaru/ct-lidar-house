"""M1: one 1x1 km tile at 0.5 m in the survey-map style, plus a zoom on the busiest wall patch. Prints no coordinates."""
import json, pathlib, sys
import numpy as np, yaml
from scipy import ndimage as ndi
from PIL import Image
import lidarlib as L, sources as S, style, detect, plate

scan, tid = sys.argv[1], sys.argv[2]
j = json.load(open(f"data/scan/{scan}_tiles.json"))
epsg, (bx0, by0, bx1, by1) = j["epsg"], j["box"]
r, c = int(tid[1:].split("c")[0]) * 500, int(tid.split("c")[1]) * 500
b = (bx0 + c, by1 - r - 1000, bx0 + c + 1000, by1 - r)
f = pathlib.Path(f"data/dem/{scan}_{tid}_2023_05.npy"); f.parent.mkdir(parents=True, exist_ok=True)
dem = np.load(f) if f.exists() else S.dem(epsg, b, res=0.5, flight="2023")
np.save(f, dem)
dem = style.fill_nodata(dem)
out = pathlib.Path("viz/m1"); out.mkdir(parents=True, exist_ok=True)
rgb = style.render(dem, 0.5)
masks, pits = detect.find(dem, 0.5)
deep = masks["pits_deep"]
plate.plate(rgb, 0.5, "Plate I", 200).save(out / "plate_I.png")
i, k = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (700, 700)
z, n = 3, 600
crop = np.array(Image.fromarray(rgb[i:i + n, k:k + n]).resize((n * z, n * z), Image.LANCZOS))
up = lambda m: np.kron(m[i:i + n, k:k + n], np.ones((z, z), bool))
plate.plate(crop, 0.5 / z, "Plate I, detail", 50).save(out / "plate_I_detail.png")
plate.plate(style.trace(crop, up(masks["wall_lines"]), up(deep), z), 0.5 / z, "Plate I, detail, traced", 50).save(out / "plate_I_detail_traced.png")
# private note of where the tile is
p = pathlib.Path("config.local.yaml"); cfg = yaml.safe_load(p.read_text())
cfg["m1_tile"] = dict(epsg=epsg, box=[float(x) for x in b], scan=scan, id=tid)
p.write_text("# private: real preview centers. gitignored.\n" + yaml.safe_dump(cfg, sort_keys=False))
print("m1 ok", rgb.shape[:2], "detail", L.sharpness(dem, 0.5))
