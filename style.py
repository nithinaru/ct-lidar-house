"""Old-survey-map LiDAR look + the basic terrain layers. Everything takes a 2D float DEM in meters."""
import numpy as np
from scipy import ndimage as ndi
from matplotlib.colors import LinearSegmentedColormap

# dark sage ramp: deep shadow -> forest -> sage -> pale only on the very brightest edges
# old survey map: dark sepia ink on cream paper
SURVEY = LinearSegmentedColormap.from_list("survey", [
    (0, "#1a0f07"), (0.28, "#553519"), (0.55, "#a07c50"), (0.76, "#e6d7b4"), (0.90, "#f6eedb"), (1, "#fdf9ee")])
INK = (122, 44, 26)   # red-brown for traced features
CONTRAST = 1.4
PAPER = 0.80          # where typical flat ground lands on the ramp
EVEN = 0.75           # how much of the broad hill shading to flatten out (kills dark edges)
CRISP = 0.6           # unsharp amount, in ink


def fill_nodata(dem, nodata=None):
    dem = dem.astype("float32")
    bad = ~np.isfinite(dem) | (dem < -1000)
    if nodata is not None:
        bad |= dem == nodata
    if bad.any() and not bad.all():
        idx = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
        dem = dem[tuple(idx)]
    return dem


def hillshade(dem, res, az=315.0, alt=35.0, z=2.5):
    gy, gx = np.gradient(dem * z, res)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    azr, altr = np.radians(360 - az + 90), np.radians(alt)
    hs = np.sin(altr) * np.sin(slope) + np.cos(altr) * np.cos(slope) * np.cos(azr - aspect)
    return np.clip(hs, 0, 1)


def multi_hillshade(dem, res, n=8, alt=35.0, z=2.5):
    return np.mean([hillshade(dem, res, az, alt, z) for az in np.arange(0, 360, 360 / n)], axis=0)


def slope_deg(dem, res):
    gy, gx = np.gradient(dem, res)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def lrm(dem, res, sigma_m=10.0, clip=1.0):
    # local relief: what's left after removing the big landforms
    out = dem - ndi.gaussian_filter(dem, sigma_m / res)
    return np.clip(out, -clip, clip)


def stretch(a, lo=2, hi=98):
    p0, p1 = np.percentile(a, [lo, hi])
    return np.clip((a - p0) / max(p1 - p0, 1e-6), 0, 1)


def svf(dem, res, r_m=10.0):
    """Sky-view factor: how much sky a spot sees. Dark in pits, ditches and at the foot of walls."""
    import rvt.vis
    r = rvt.vis.sky_view_factor(dem=dem.astype("float32"), resolution=res, compute_svf=True, compute_asvf=False,
                                compute_opns=False, svf_n_dir=16, svf_r_max=max(int(r_m / res), 3), svf_noise=0)
    return r["svf"]


def layers(dem, res):
    """Everything the look is built from, each roughly centred so flat ground = 0."""
    alt = 35.0
    flat = np.sin(np.radians(alt))
    sun = hillshade(dem, res, 315, alt, z=3.0) - flat            # one real sun for shadows
    multi = multi_hillshade(dem, res, n=16, alt=alt, z=3.0) - flat  # no blind directions
    fine = lrm(dem, res, sigma_m=3.0, clip=0.5) / 0.5            # walls, cellar holes, dams
    mid = lrm(dem, res, sigma_m=12.0, clip=1.5) / 1.5            # terraces, raceways, roads
    sky = svf(dem, res) - 1.0                                    # <= 0
    slp = np.clip(slope_deg(dem, res) / 45, 0, 1)
    return dict(sun=sun, multi=multi, fine=fine, mid=mid, sky=sky, slope=slp)


def tone(L, res, pin=PAPER):
    """Blend the layers into one 0..1 brightness, 2-98% stretch. pin = where typical flat ground lands."""
    v = 0.7 * L["sun"] + 0.6 * L["multi"] + 0.42 * L["fine"] + 0.18 * L["mid"] + 1.6 * L["sky"] - 0.12 * L["slope"]
    v = v - EVEN * ndi.gaussian_filter(v, 60.0 / res)            # even out whole-hillside light and dark
    v = v - 0.4 * ndi.gaussian_filter(v, 20.0 / res)             # and ease dark strips on short steep banks
    v = v + CRISP * (v - ndi.gaussian_filter(v, 1.0))            # crisper ink lines
    p2, p50, p98 = np.percentile(v, [2, 50, 98])
    v = np.clip((v - p2) / max(p98 - p2, 1e-6), 0, 1)
    m = np.clip((p50 - p2) / max(p98 - p2, 1e-6), 0.05, 0.95)
    v = v ** (np.log(pin) / np.log(m))
    return np.clip(pin + (v - pin) * CONTRAST, 0, 1)             # push ink and paper apart


def render(dem, res, L=None):
    """Old-survey-map look. Returns uint8 RGB."""
    return (SURVEY(tone(L or layers(dem, res), res))[..., :3] * 255).astype("uint8")


def trace(rgb, lines, pits, z=1):
    """Annotated version: thin red-brown ink along wall centre lines and around pits. z = how much the image was enlarged."""
    out = rgb.copy()
    ring = ndi.binary_dilation(pits, iterations=3 * z + 2) & ~ndi.binary_dilation(pits, iterations=2 * z)
    if z > 1: lines = ndi.binary_dilation(lines, iterations=z - 1)
    out[lines | ring] = INK
    return out
