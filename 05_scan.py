"""M3: scan every tile, then rank all hits together. Same finder as the pilot, one 2 km tile at a time.
Usage: 05_scan.py scan   (fetch + detect, resumable)   |   05_scan.py rank   (merge, rank, contact sheet)
Prints no coordinates."""
import json, pathlib, pickle, sys, time
import numpy as np, yaml
from scipy import ndimage as ndi
from skimage import measure
from PIL import Image, ImageDraw
import lidarlib as L, sources as S, style, detect, plate

RES, TILE, PAD = 0.5, 2000, 100
R = lambda m: int(m / RES)
D = pathlib.Path("data/m3"); OUT = pathlib.Path("viz/m3")
CFG = yaml.safe_load(open("config.local.yaml"))


def tiles():
    out = []
    s = CFG["sites"][CFG["scan_site"]]; epsg, x0, y0, x1, y1 = L.box_around(s["lat"], s["lon"], 5 * TILE)
    for r in range(5):
        for c in range(5):
            out.append((f"a_r{r}c{c}", epsg, (x0 + c * TILE - PAD, y1 - (r + 1) * TILE - PAD, x0 + (c + 1) * TILE + PAD, y1 - r * TILE + PAD)))
    for k, pb in enumerate(CFG.get("extra_boxes", [])):
        a = pb["box"]; out.append((f"b_{k+1}", pb["epsg"], (a[0] - PAD, a[1] - PAD, a[2] + PAD, a[3] + PAD)))
    return out


def near(mask, radius):
    return ndi.uniform_filter(mask.astype("float32"), 2 * R(radius) + 1) * (2 * R(radius) + 1) ** 2


def scan_tile(t):
    tag, epsg, b = t
    d = D / tag; d.mkdir(parents=True, exist_ok=True)
    if (d / "cands.json").exists(): return tag, "cached"
    try:
        wc = S.forest_worldcover(epsg, b, px=220)[1]
        tree10 = wc == 10
        if tree10.mean() < 0.8:                                   # config min_forest
            json.dump(dict(skipped="forest", tree=float(tree10.mean()), cands=[]), open(d / "cands.json", "w")); return tag, "skip: not enough forest"
        f = d / "dem.npy"
        dem = np.load(f) if f.exists() else S.dem(epsg, b, RES, "2023")
        np.save(f, dem); dem = style.fill_nodata(dem); n = dem.shape[0]
        osm = pickle.load(open(d / "osm.pkl", "rb")) if (d / "osm.pkl").exists() else None
        up = lambda a, k: np.kron(a, np.ones((k, k), bool))[:n, :n]
        z = np.zeros((n, n), bool)
        modern, tracks, water = (up(osm[k], 2) for k in ("modern", "tracks", "water")) if osm else (z.copy(), z.copy(), z.copy())
        tree = up(tree10, 20)
        masks, pits = detect.find(dem, RES)
        lab = measure.label(masks["banks"]); infra = np.zeros(dem.shape, bool)
        for r in measure.regionprops(lab):                        # long fat banks are railbeds and causeways
            if r.major_axis_length * RES > 250: infra[lab == r.label] = True
        modern |= ndi.binary_dilation(infra, iterations=40)
        modern |= ndi.binary_dilation(~tree, iterations=R(40) // 8, structure=np.ones((17, 17)))
        keep = ~modern & tree
        walls = masks["wall_lines"] & keep & ~masks["flat"]
        chan = detect.lines(masks["channels"]) & keep
        banks = masks["banks"] & keep & ~infra
        wet = ndi.binary_dilation(water | masks["flat"], iterations=30)
        wall_m = near(walls, 75) * RES; chan_m = near(chan, 100) * RES
        track_near = ndi.binary_dilation(tracks, iterations=R(60) // 4, structure=np.ones((9, 9)))
        rough = near(masks["pits"], 60) * RES * RES
        ok = lambda p: keep[int(p["rc"][0]), int(p["rc"][1])]
        P = [p for p in pits if ok(p) and p["depth"] >= 0.7 and p["square"] >= 0.62 and 12 <= p["area"] <= 150 and not wet[int(p["rc"][0]), int(p["rc"][1])]]
        pit_map = np.zeros(dem.shape, bool)
        for p in P: pit_map[int(p["rc"][0]), int(p["rc"][1])] = True
        pit_n = near(pit_map, 75)
        P = [p for p in P if pit_n[int(p["rc"][0]), int(p["rc"][1])] <= 4.5 and rough[int(p["rc"][0]), int(p["rc"][1])] < 400]
        open_frac = ndi.uniform_filter((~tree).astype("float32"), 2 * R(150) + 1)
        cands = []
        for p in P:                                               # farmstead: a boxy pit inside straight walls
            i, j = int(p["rc"][0]), int(p["rc"][1]); wm = float(wall_m[i, j])
            if wm < 80: continue
            s = 10 + min(wm / 50, 6) + 2 * min(pit_n[i, j] - 1, 2) + 2 * bool(track_near[i, j]) + 4 * (p["square"] - 0.62) / 0.38 + min(p["depth"], 2) + 2 * p["bump"]
            cands.append(dict(kind="farmstead", rc=(i, j), score=float(s), walls_m=int(wm), pits=int(round(pit_n[i, j])), old_road=bool(track_near[i, j]), bump=bool(p["bump"])))
        for dm in detect.dams(dem, RES, banks, water):            # mill seat: passes the real dam test
            i, j = dm["rc"]
            if not keep[i, j]: continue
            cm = float(chan_m[i, j])
            s = 14 + min(cm / 30, 4) + 2 * min(pit_n[i, j], 3) + min(wall_m[i, j] / 80, 3) + min(dm["step_m"], 2)
            cands.append(dict(kind="mill seat", rc=(i, j), score=float(s), walls_m=int(wall_m[i, j]), pits=int(round(pit_n[i, j])), channel_m=int(cm),
                              dam=f"dam {dm['length_m']} m, {dm['height_m']} m high, pond side {int(dm['pond_flat'] * 100)}% flat"))
        step = R(100)
        for i in range(step // 2, n, step):                       # lone walls: always below any complex
            for j in range(step // 2, n, step):
                wm = float(wall_m[i, j])
                if wm > 250 and keep[i, j]: cands.append(dict(kind="walls only", rc=(i, j), score=min(wm / 100, 8), walls_m=int(wm), pits=0))
        e = R(PAD) // 2                                           # drop hits in the outer half of the overlap; the neighbour tile has them
        cands = [c for c in cands if open_frac[c["rc"]] < 0.03 and e <= c["rc"][0] < n - e and e <= c["rc"][1] < n - e]
        cands.sort(key=lambda c: -c["score"]); keepers = []
        for c in cands:
            if all(np.hypot(c["rc"][0] - k["rc"][0], c["rc"][1] - k["rc"][1]) > R(150) for k in keepers): keepers.append(c)
        rgb = None; h = R(150)
        for k, c in enumerate(keepers):
            c["tile"] = tag; c["epsg"] = epsg; c["xy"] = (b[0] + c["rc"][1] * RES, b[3] - c["rc"][0] * RES); c["osm"] = bool(osm)
            if c["kind"] != "walls only" and k < 25:              # save a traced 300 m crop for the contact sheet
                if rgb is None:
                    rgb = style.trace(style.render(dem, RES), ndi.binary_dilation(walls), ndi.binary_dilation(pit_map, iterations=R(4)))
                i = int(np.clip(c["rc"][0], h, n - h)); j = int(np.clip(c["rc"][1], h, n - h))
                c["crop"] = f"{tag}_{k}.png"; Image.fromarray(rgb[i - h:i + h, j - h:j + h]).save(d / c["crop"])
        json.dump(dict(tree=float(tree10.mean()), wall_km=float(walls.sum() * RES / 1000), pits=len(P), cands=keepers), open(d / "cands.json", "w"))
        return tag, f"ok {sum(c['kind'] != 'walls only' for c in keepers)} complexes"
    except Exception as ex:
        return tag, f"FAIL {type(ex).__name__}: {str(ex)[:80]}"


def fetch_osm(ts):
    """One at a time, politely. A tile with no OSM still runs; the forest mask catches yards and fields."""
    got = 0
    for tag, epsg, b in ts:
        d = D / tag; d.mkdir(parents=True, exist_ok=True)
        if (d / "osm.pkl").exists(): got += 1; continue
        try:
            pickle.dump(S.osm_layers(epsg, b, 1.0), open(d / "osm.pkl", "wb")); got += 1; time.sleep(2)
        except Exception:
            pass
    return got


def rank():
    OUT.mkdir(parents=True, exist_ok=True); pathlib.Path("candidates").mkdir(exist_ok=True)
    allc, stats = [], dict(tiles=0, skipped=0, wall_km=0.0, pits=0)
    for d in sorted(D.iterdir()):
        if not (d / "cands.json").exists(): continue
        j = json.load(open(d / "cands.json")); stats["tiles"] += 1
        if j.get("skipped"): stats["skipped"] += 1; continue
        stats["wall_km"] += j["wall_km"]; stats["pits"] += j["pits"]; allc += j["cands"]
    dist = lambda a, b: np.hypot(a["xy"][0] - b["xy"][0], a["xy"][1] - b["xy"][1]) if a["epsg"] == b["epsg"] else 1e9
    allc.sort(key=lambda c: -c["score"]); uniq = []
    for c in allc:
        if all(dist(c, u) > 150 for u in uniq): uniq.append(c)
    # modern public roads from the Census: anything within 35 m of one is roadside clutter, not a lost site
    from shapely.geometry import Point
    roads = {}
    for tag, epsg, tb in tiles():
        f = D / tag / "roads.pkl"
        if not (D / tag / "cands.json").exists(): continue
        if not f.exists(): pickle.dump(S.tiger_roads(epsg, tb), open(f, "wb"))
        roads[tag] = pickle.load(open(f, "rb"))                   # our own cache file
    before = len(uniq)
    for c in uniq:
        c["road_m"] = int(min((r.distance(Point(*c["xy"])) for r in roads.get(c["tile"], [])), default=9999))
    uniq = [c for c in uniq if c["road_m"] > 35]
    stats["dropped_roadside"] = before - len(uniq)
    farms = [c for c in uniq if c["kind"] == "farmstead"]
    for c in farms:                                               # more farms close together = better
        c["neighbours"] = sum(1 for o in farms if o is not c and dist(c, o) < 500)
    for c in farms:
        c["score"] += 4 * min(c["neighbours"], 3)
        if c["neighbours"] >= 2: c["kind"] = "hamlet?"
    known = []                                                    # pilot hits, if the pilot was run
    if pathlib.Path("candidates/pilot.json").exists():
        pil = json.load(open("candidates/pilot.json")); px0, _, _, py1 = pil["box"]
        known = [dict(epsg=pil["epsg"], xy=(px0 + c["rc"][1] * pil["res"], py1 - c["rc"][0] * pil["res"])) for c in pil["top"][:3]]
    for c in uniq:                                                # tiles scanned before their OSM arrived: check roads and buildings now
        f = D / c["tile"] / "osm.pkl"
        if not c.get("osm") and f.exists():
            o = pickle.load(open(f, "rb")); tb = next(t for t in tiles() if t[0] == c["tile"])[2]
            i, j = int(tb[3] - c["xy"][1]), int(c["xy"][0] - tb[0])
            c["osm"] = True; c["drop"] = bool(o["modern"][max(i - 40, 0):i + 40, max(j - 40, 0):j + 40].any())
    uniq = [c for c in uniq if not c.get("drop")]
    for c in uniq: c["backup"] = any(dist(c, k) < 300 for k in known)   # hit 1 and its neighbours from the pilot
    uniq.sort(key=lambda c: -c["score"])
    kinds = {k: sum(c["kind"] == k for c in uniq) for k in ("mill seat", "hamlet?", "farmstead", "walls only")}
    top = [c for c in uniq if c["kind"] != "walls only"][:20]
    cells = []
    for k, c in enumerate(top):
        c["rank"] = k + 1
        a = Image.open(D / c["tile"] / c["crop"]).resize((560, 560), Image.LANCZOS) if c.get("crop") else Image.new("RGB", (560, 560), "white")
        t = Image.new("RGB", (580, 640), plate.PAPER); t.paste(a, (10, 70)); dr = ImageDraw.Draw(t)
        tagline = "BACKUP (pilot hit 1 area)" if c["backup"] else "Area " + c["tile"].split("_")[0].upper()
        dr.text((10, 8), f"{k+1}. {c['kind']}  {c['score']:.1f}   {tagline}", font=plate._font(22), fill=plate.INK)
        extra = c.get("dam") or f"walls {c['walls_m']} m, pits {c['pits']}" + (f", {c['neighbours']} farms near" if c.get("neighbours") else "") + (", old road" if c.get("old_road") else "") + (", centre bump" if c.get("bump") else "") + f", road {c['road_m']} m"
        dr.text((10, 38), extra, font=plate._font(18), fill=plate.INK)
        cells.append(t)
    sheet = Image.new("RGB", (4 * 590 + 10, -(-len(cells) // 4) * 650 + 10), plate.PAPER)
    for k, t in enumerate(cells): sheet.paste(t, (10 + (k % 4) * 590, 10 + (k // 4) * 650))
    sheet.save(OUT / "m3_contact_sheet.png")
    json.dump(dict(res=RES, top=top, all=[c for c in uniq if c["kind"] != "walls only"]), open("candidates/candidates.json", "w"), indent=1)
    print("rank ok |", stats, "| hits", kinds, "| top20 backup-area", sum(c["backup"] for c in top))
    for c in top[:12]: print(c["rank"], c["kind"], round(c["score"], 1), "backup" if c["backup"] else "area " + c["tile"].split("_")[0], c.get("dam", ""))


if __name__ == "__main__":
    if sys.argv[1] == "scan":
        from multiprocessing import Pool
        ts = tiles(); print("tiles", len(ts), flush=True)   # OSM comes from `05_scan.py osm`, run alongside; rank re-checks late arrivals
        with Pool(4) as p:
            for tag, msg in p.imap_unordered(scan_tile, ts): print(tag, msg, flush=True)
    elif sys.argv[1] == "osm":
        ts = tiles()
        for _ in range(6):
            n = fetch_osm(ts); print("osm", n, "of", len(ts), flush=True)
            if n == len(ts): break
            time.sleep(120)
    else:
        rank()
