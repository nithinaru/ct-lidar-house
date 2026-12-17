"""M0: one 2x2 km preview per site + a contact sheet. Prints no coordinates."""
import io, json, pathlib, sys
import numpy as np, rasterio, yaml
from PIL import Image, ImageDraw
import lidarlib as L, style

CT = "https://cteco.uconn.edu/ctraster/rest/services/elevation/{}/ImageServer/exportImage"
USGS = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
FT = 0.3048


def fetch(url, lat, lon, size_m, px, to_m=1.0):
    epsg, x0, y0, x1, y1 = L.box_around(lat, lon, size_m)
    r = L.get(url, timeout=240, params=dict(bbox=f"{x0},{y0},{x1},{y1}", bboxSR=epsg, imageSR=epsg, size=f"{px},{px}",
              format="tiff", pixelType="F32", interpolation="RSP_BilinearInterpolation", f="image"))
    with rasterio.open(io.BytesIO(r.content)) as ds:
        d = ds.read(1).astype("float32")
    d[d < -100] = np.nan
    return d * to_m, size_m / px


def site_dem(s, size_m=2000, px=2000):
    if s["state"] == "CT":  # CT ECO services are in feet
        return fetch(CT.format("Statewide2023"), s["lat"], s["lon"], size_m, px, FT) + ("CT 2023",)
    return fetch(USGS, s["lat"], s["lon"], size_m, px) + ("3DEP 1 m",)


if __name__ == "__main__":
    cfg = yaml.safe_load(open(L.ROOT / "config.local.yaml"))
    out = L.ROOT / "viz" / "previews"; out.mkdir(parents=True, exist_ok=True)
    tiles, rep = [], {}
    for name, s in cfg["sites"].items():
        try:
            dem, res, src = site_dem(s)
            sharp = L.sharpness(dem, res)
            L.save_render(dem, res, out / f"site_{name}.png")
            small = Image.open(out / f"site_{name}.png").resize((700, 700), Image.LANCZOS)
            ImageDraw.Draw(small).text((10, 8), f"{name}  |  {src}  |  detail {sharp}", fill="white")
            tiles.append(small); rep[name] = dict(source=src, sharp=sharp, nodata=round(float(np.isnan(dem).mean()), 3))
            print(name, src, "detail", sharp, "nodata", rep[name]["nodata"])
        except Exception as e:
            print(name, "FAIL", type(e).__name__); rep[name] = dict(error=type(e).__name__)
    cols = 3; rows = -(-len(tiles) // cols)
    sheet = Image.new("RGB", (cols * 700, rows * 700), "#06200e")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 700, (i // cols) * 700))
    sheet.save(out / "m0_sites.png")
    L.write_report("m0_sites", **rep)
