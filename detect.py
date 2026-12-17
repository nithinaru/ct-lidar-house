"""Classical feature finders. They only rank places to look at; eyes make the call."""
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology
import style


def _odd(m, res):
    return int(round(m / res)) | 1


def _thin_long(mask, res, min_len, max_w):
    """Keep blobs that are long and skinny, even when they bend or join into grids."""
    lab = measure.label(mask, connectivity=2)
    if lab.max() == 0:
        return mask & False, lab
    area = np.bincount(lab.ravel())
    skel = np.bincount(lab[morphology.skeletonize(mask)], minlength=area.size)
    length = skel * res
    width = area * res * res / np.maximum(length, res)
    keep = (length >= min_len) & (width <= max_w)
    keep[0] = False
    return keep[lab], lab


def _two_sided(dem, res):
    """True where ground is higher than 60% of a 3 m ring around it. A wall passes; the lip of a road cut or bank doesn't."""
    f = max(int(round(1.0 / res)), 1); h, w = dem.shape
    d1 = dem[:h // f * f, :w // f * f].reshape(h // f, f, w // f, f).mean((1, 3))
    yy, xx = np.ogrid[-3:4, -3:4]; r = np.hypot(yy, xx)
    ok = d1 - ndi.percentile_filter(d1, 60, footprint=(r >= 2.5) & (r <= 3.5)) > 0.03
    ok = np.kron(ndi.binary_dilation(ok), np.ones((f, f), bool))
    out = np.zeros(dem.shape, bool); out[:ok.shape[0], :ok.shape[1]] = ok
    return out


def lines(mask, trim=4):
    """1 px centre lines with the little side spurs trimmed off."""
    sk = morphology.skeletonize(ndi.gaussian_filter(mask.astype("float32"), 1.2) > 0.45)
    k = np.ones((3, 3)); k[1, 1] = 0
    for _ in range(trim):
        sk &= ~(sk & (ndi.convolve(sk.astype("uint8"), k, mode="constant") <= 1))
    return sk


def straight(skel, res, min_len=18.0, gap=3.0):
    """Keep only the straight runs of a line mask, redrawn as clean segments. Stream braids and boulder edges drop out."""
    import cv2
    segs = cv2.HoughLinesP(skel.astype("uint8") * 255, 1, np.pi / 180, threshold=int(min_len / res * 0.35),
                           minLineLength=int(min_len / res), maxLineGap=int(gap / res))
    out = np.zeros(skel.shape, "uint8")
    for x0, y0, x1, y1 in (segs.reshape(-1, 4) if segs is not None else []):
        cv2.line(out, (int(x0), int(y0)), (int(x1), int(y1)), 1, 1)
    return out.astype(bool)


def crest(dem, res, walls):
    """Wall centre lines: a band hugging the top of the ridge, thinned, then only the straight runs."""
    r = ndi.gaussian_filter(dem, 0.5 / res) - ndi.gaussian_filter(dem, 3.0 / res)
    band = ndi.binary_dilation(walls, iterations=2) & (r > 0.02) & (r >= 0.5 * ndi.maximum_filter(r, size=_odd(3.5, res)))
    return straight(lines(band, trim=4), res, min_len=8.0, gap=5.0)


def find(dem, res):
    """Returns boolean masks: walls, pits, channels, banks, flat."""
    smooth = ndi.gaussian_filter(dem, 2.0 / res)
    slope = style.slope_deg(smooth, res)
    flat = ndi.binary_opening(slope < 0.6, iterations=int(4 / res))       # water, swamp, mown fields
    # walls: thin bumps 15 cm to 1.5 m tall
    up = dem - ndi.grey_opening(dem, size=(_odd(3.5, res),) * 2)
    ridge = dem - ndi.gaussian_filter(dem, 1.5 / res)                      # catches low, worn walls too
    w = ((up > 0.08) | (ridge > 0.05)) & (up < 1.5) & (slope < 20) & _two_sided(dem, res)
    w = morphology.remove_small_objects(ndi.binary_opening(w, structure=np.ones((2, 2))), int(6 / res ** 2))
    w = ndi.gaussian_filter(ndi.binary_closing(w, iterations=2).astype("float32"), 1.0) > 0.5   # smooth the jaggies
    walls, _ = _thin_long(w, res, 25, 3.5)
    # pits: small closed hollows. Several depth cuts so a small pit beside a big one still separates.
    down = ndi.grey_closing(dem, size=(_odd(14, res),) * 2) - dem
    pits = np.zeros(dem.shape, bool); pit_list = []
    for cut_m, opened in ((1.0, True), (1.0, False), (0.75, True), (0.75, False), (0.5, True), (0.5, False), (0.35, True)):
        raw = ndi.binary_opening(down > cut_m, iterations=1) if opened else morphology.remove_small_objects(down > cut_m, 6)
        lab = measure.label(raw & ~ndi.binary_dilation(pits, iterations=2))
        ok = []
        for r in measure.regionprops(lab, intensity_image=down):
            a = r.area * res * res
            if 2 <= a <= 220 and r.extent > 0.55 and r.solidity > 0.8 and r.major_axis_length < 3.5 * max(r.minor_axis_length, 1) and r.max_intensity < 3.5:
                ok.append(r.label)
                # bump in the middle of a deep pit = maybe a chimney base. Flag it for the old-map check.
                y0, x0, y1, x1 = r.bbox; cy, cx = map(int, r.centroid); q = max(int(1.0 / res), 1)
                core = dem[cy - q:cy + q + 1, cx - q:cx + q + 1]; floor = np.percentile(dem[y0:y1, x0:x1][r.image], 15)
                bump = bool(a >= 25 and core.size and float(core.max() - floor) > 0.3 and float(down[cy, cx]) < 0.8 * r.max_intensity)
                pit_list.append((r.centroid, a, float(r.max_intensity), float(r.extent), bump))
        if ok: pits |= np.isin(lab, ok)
        if cut_m >= 0.5: deep = ndi.binary_fill_holes(pits)       # the confident ones (50 cm+), for tracing
    # channels: long narrow cuts (raceways, ditches, sunken lanes)
    cut = ndi.grey_closing(dem, size=(_odd(6, res),) * 2) - dem
    channels, _ = _thin_long(morphology.remove_small_objects(cut > 0.25, int(10 / res ** 2)), res, 40, 5.0)
    # banks: fat raised lines 0.6 m+ (dams, causeways)
    big = dem - ndi.grey_opening(dem, size=(_odd(14, res),) * 2)
    b = morphology.remove_small_objects(ndi.binary_opening(big > 0.6, iterations=int(1 / res)), int(30 / res ** 2))
    banks, _ = _thin_long(b, res, 15, 14.0)
    banks &= ~walls
    pit_pts = [dict(rc=(float(c[0]), float(c[1])), area=round(a, 1), depth=round(d, 2), square=round(e, 2), bump=bp) for c, a, d, e, bp in pit_list]
    return dict(walls=walls, wall_lines=crest(dem, res, walls), pits=pits, pits_deep=deep, channels=channels, banks=banks, flat=flat), pit_pts


def dams(dem, res, banks, water=None):
    """Real dam test. A bank counts only if it:
    1. is fairly straight and 12-150 m long,
    2. crosses a stream line (valley bottom from the DEM, or a mapped stream),
    3. has flat, ponded-looking ground on one side,
    4. and that flat side sits higher than the other side (the dam holds a step).
    Returns a list of dicts with centre, length and the numbers behind each test."""
    f = max(int(round(2.0 / res)), 1); h, w = dem.shape
    d2 = dem[:h // f * f, :w // f * f].reshape(h // f, f, w // f, f).mean((1, 3)); r2 = res * f
    valley = (d2 - ndi.gaussian_filter(d2, 25.0 / r2)) < -0.4
    stream = morphology.skeletonize(valley)
    if water is not None:
        stream |= water[:h // f * f:f, :w // f * f:f]
    stream = ndi.binary_dilation(stream, iterations=int(8 / r2))
    slope = style.slope_deg(ndi.gaussian_filter(d2, 2.0 / r2), r2)
    flat = slope < 1.0
    lab = measure.label(banks[:h // f * f:f, :w // f * f:f])
    R = int(50 / r2); yy, xx = np.mgrid[-R:R + 1, -R:R + 1]; disc = np.hypot(yy, xx) <= R
    out = []
    for r in measure.regionprops(lab):
        L_m = r.major_axis_length * r2
        if not (12 <= L_m <= 150) or r.minor_axis_length * r2 > max(0.35 * L_m, 14): continue   # 1. straight bank
        cy, cx = map(int, r.centroid)
        if cy < R or cx < R or cy >= d2.shape[0] - R or cx >= d2.shape[1] - R: continue
        if not stream[lab == r.label].any(): continue                                          # 2. crosses a stream
        th = r.orientation                                   # angle of the long axis from the row axis
        side = (yy * np.sin(th) - xx * np.cos(th))           # signed distance across the bank
        win = np.s_[cy - R:cy + R + 1, cx - R:cx + R + 1]
        A = disc & (side > 4 / r2); B = disc & (side < -4 / r2)
        fa, fb = float(flat[win][A].mean()), float(flat[win][B].mean())
        ea, eb = float(np.median(d2[win][A])), float(np.median(d2[win][B]))
        up_flat, step = (fa, ea - eb) if fa >= fb else (fb, eb - ea)
        if up_flat < 0.25 or step < 0.3: continue                                              # 3 + 4. pond bed above, drop below
        crest = float(np.percentile(d2[lab == r.label], 90)) - min(ea, eb)
        out.append(dict(rc=(cy * f, cx * f), length_m=int(L_m), pond_flat=round(up_flat, 2), step_m=round(step, 2), height_m=round(crest, 2)))
    return out
