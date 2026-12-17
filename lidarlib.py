"""Shared helpers. Nothing here prints coordinates."""
import json, time, pathlib
import numpy as np
import requests
from PIL import Image
from pyproj import Transformer
import style

ROOT = pathlib.Path(__file__).parent
UA = {"User-Agent": "lidar-arch/0.1 (research script)"}


def get(url, tries=4, **kw):
    kw.setdefault("timeout", 90)
    kw.setdefault("headers", UA)
    for i in range(tries):
        try:
            r = requests.get(url, **kw)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(str(r.status_code))
            return r
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 ** i * 2)


def box_around(lat, lon, size_m):
    """Square box in a local UTM grid. Returns (epsg, xmin, ymin, xmax, ymax)."""
    zone = int((lon + 180) // 6) + 1
    epsg = 26900 + zone
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    h = size_m / 2
    return epsg, x - h, y - h, x + h, y + h


def to_lonlat(epsg, xmin, ymin, xmax, ymax):
    t = Transformer.from_crs(epsg, 4326, always_xy=True)
    a, b = t.transform(xmin, ymin)
    c, d = t.transform(xmax, ymax)
    return a, b, c, d


def save_render(dem, res, out_png):
    """Preview PNG in the survey look, no metadata."""
    dem = style.fill_nodata(np.asarray(dem))
    out_png = pathlib.Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(style.render(dem, res)).save(out_png)
    return out_png


def sharpness(dem, res):
    """Rough 'how crisp is this DEM' number: fine-scale relief energy (cm). Higher = more small detail."""
    dem = style.fill_nodata(np.asarray(dem))
    from scipy import ndimage as ndi
    fine = dem - ndi.gaussian_filter(dem, 2.0 / res)
    return round(float(np.std(fine)) * 100, 2)


def write_report(name, **fields):
    p = ROOT / "data" / "smoke" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(fields, indent=1, default=str))
    return p
