"""Le case del catasto al loro posto e con la loro altezza: sagome e divisioni del catasto (catasto-portale, release fabbricati-<REGIONE>), posizione e altezza dai rilievi.

  python case.py fabbricati.jsonl[.gz|.xz] ... --base tessere/<regione>.pmtiles [--piu edifici.json] [--lidar cartella] --fogli fogli_<REGIONE>.geojson.gz ... --uscita case.geojsons.gz

Il catasto è spostato anche di decine di metri, in modo diverso da un foglio all'altro. Si raddrizza in due passi, confrontandolo con dove i rilievi vedono gli edifici (LiDAR dove c'è, altrimenti le sagome europee e regionali):
prima ogni foglio tutto insieme, poi ogni casa con quelle intorno, di pochi metri. Una casa che non ha riscontro si muove come le vicine.
Gli edifici della base che il catasto non ha restano. Ogni edificio in uscita ha id, altezza, piani, gronda, colmo, tetto, fonte_altezza, fonte (catasto o base), epoca, uso.
"""
import argparse, collections, csv, ctypes, gzip, json, lzma, math, multiprocessing, os, resource, time
import cv2, numpy as np, shapely
from shapely import STRtree
from pyproj import Transformer

N = 2 ** 15; EPSG = 32632
lon = lambda x: x / N * 360 - 180
lat = lambda y: np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * y / N))))
verso = Transformer.from_crs(4326, EPSG, always_xy=True); torna = Transformer.from_crs(EPSG, 4326, always_xy=True)
piano = lambda g: shapely.transform(g, lambda c: np.column_stack(verso.transform(c[:, 0], c[:, 1])))

def leggi_catasto(file):
    G = []; visti = set()
    for f in file:
        a = lzma.open(f, "rt") if f.endswith(".xz") else gzip.open(f, "rt") if f.endswith(".gz") else open(f)
        for r in a:
            try: d = json.loads(r)
            except ValueError: continue
            if d["t"] in visti: continue
            visti.add(d["t"]); x, y = map(int, d["t"].split("-")); X, Y = lon(x), float(lat(y))
            for u in d["f"]:
                q = [np.array(v, dtype=float).reshape(-1, 2) / 1e6 + (X, Y) for v in u]; G.append(shapely.Polygon(q[0], q[1:]))
    g = shapely.make_valid(piano(np.array(G, dtype=object))); return g[shapely.area(g) > 5], {tuple(map(int, t.split("-"))) for t in visti}

def leggi_base(tessere, piu, zone):
    """gli edifici che abbiamo già, con le loro proprietà"""
    from pmtiles.reader import MmapSource, all_tiles
    import mapbox_vector_tile as M
    o = {}
    with open(tessere, "rb") as f:
        for (z, x, y), b in all_tiles(MmapSource(f)):
            if z != 15 or (zone and not any((x + a, y + c) in zone for a in (-1, 0, 1) for c in (-1, 0, 1))): continue
            q = M.decode(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b, default_options={"y_coord_down": True}).get("edifici")
            if not q: continue
            e = q["extent"]
            for v in q["features"]:
                g = shapely.geometry.shape(v["geometry"]); p = v["properties"]
                if not g.area: continue
                o.setdefault(p.get("id") or f"{x}-{y}-{len(o)}", (p, []))[1].append(shapely.transform(g, lambda c: np.column_stack((lon(x + c[:, 0] / e), lat(y + c[:, 1] / e)))))
    # un edificio a cavallo di due tessere torna intero
    P = [p for p, _ in o.values()]; G = [l[0] if len(l) == 1 else shapely.union_all(shapely.make_valid(np.array(l, dtype=object))) for _, l in o.values()]
    if piu:
        for k, l in json.load(gzip.open(piu) if piu.endswith(".gz") else open(piu)).items():
            x, y = map(int, k.split("-"))
            if zone and (x, y) not in zone: continue
            m = 40075016.7 * math.cos(math.radians(float(lat(y + .5)))) / N
            for h, p, r, *b in l: c = np.array(r, dtype=float).reshape(-1, 2) / 10; P.append({"altezza": h, "piani": p, "fonte_altezza": "regione"}); G.append(shapely.Polygon(np.column_stack((lon(x + .5 + c[:, 0] / m), lat(y + .5 - c[:, 1] / m)))))
    return P, shapely.make_valid(piano(np.array(G, dtype=object)))

def libera():
    """ridà al sistema la memoria delle sagome che non servono più: in Lombardia, 6,6 milioni tra case ed edifici, altrimenti non basta"""
    try: ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError): pass

class Scrittore:
    """gli edifici finiti vanno nel file a mano a mano, mai tutti insieme in memoria"""
    def __init__(s, file, torna): s.f = file; s.torna = torna; s.l = []; s.n = 0; s.k = collections.Counter()
    def append(s, v):
        s.l.append(v); s.n += 1; s.k[v[1]["fonte"], v[1]["fonte_altezza"]] += 1
        if len(s.l) >= 20000: s.scarica()
    def scarica(s):
        if not s.l: return
        G = shapely.transform(np.array([shapely.simplify(q, .15) for q, _ in s.l], dtype=object), lambda c: np.round(np.column_stack(s.torna.transform(c[:, 0], c[:, 1])), 7))
        for q, (_, e) in zip(shapely.to_geojson(G), s.l): s.f.write('{"type":"Feature","properties":' + json.dumps({k: v for k, v in e.items() if v is not None}, separators=(",", ":"), ensure_ascii=False) + ',"geometry":' + q + "}\n")
        s.l = []

class Rilievo:
    """i riquadri LiDAR: altezza degli edifici sul terreno, 1 m"""
    def __init__(s, cartella):
        import rasterio
        s.r = rasterio; s.f = []
        if cartella:
            for r in csv.DictReader(open(f"{cartella}/elenco.csv")):
                with rasterio.open(f"{cartella}/altezze_{r['riquadro']}.tif") as d: s.f.append((f"{cartella}/altezze_{r['riquadro']}.tif", d.bounds))
        s.t = STRtree([shapely.box(*b) for _, b in s.f]) if s.f else None
    def __call__(s, x0, y0, x1, y1):
        """metri, NaN dove il rilievo manca; coordinate intere"""
        o = np.full((y1 - y0, x1 - x0), np.nan, dtype="float32")
        if s.t is None: return o
        for i in sorted(s.t.query(shapely.box(x0, y0, x1, y1))):  # dal più vecchio al più nuovo
            f, b = s.f[i]; X, Y = math.floor(b.left + .5), math.floor(b.top + .5); a0, a1, b0, b1 = max(x0, X), min(x1, X + round(b.right - b.left)), max(y0, Y - round(b.top - b.bottom)), min(y1, Y)
            if a1 <= a0 or b1 <= b0: continue
            with s.r.open(f) as d: v = d.read(1, window=s.r.windows.Window(a0 - X, Y - b1, a1 - a0, b1 - b0))
            q = o[y1 - b1:y1 - b0, a0 - x0:a1 - x0]; ok = v != 65535; q[ok] = v[ok] / 10
        return o

def disegna(geo, x0, y1, w, h, k=1, valori=None):
    a = np.zeros((h, w), dtype=np.float32 if valori is None else np.int32)
    for i, g in enumerate(geo):
        for p in getattr(g, "geoms", [g]):
            if p.geom_type != "Polygon": continue
            # 4 bit di frazione: i bordi non si arrotondano al punto intero
            a_ = [np.round((np.array(r.coords)[:, :2] - (x0, y1)) * (k * 16, -k * 16) - 8).astype(np.int32) for r in (p.exterior, *p.interiors)]
            cv2.fillPoly(a, a_, 1 if valori is None else int(valori[i]), shift=4)
    return a

class Allinea:
    def __init__(s, base, rilievo): s.b = base; s.t = STRtree(base); s.r = rilievo
    def bersaglio(s, x0, y0, x1, y1):
        """dove sta il costruito: LiDAR e sagome insieme; ciò che vedono tutti e due conta di più"""
        P = disegna(s.b[s.t.query(shapely.box(x0, y0, x1, y1))], x0, y1, x1 - x0, y1 - y0); L = s.r(x0, y0, x1, y1); return np.where(np.isnan(L), P, .65 * (np.nan_to_num(L) > 2) + .35 * P).astype(np.float32)
    def cerca(s, geo, raggio, freno, centro=(0, 0)):
        """lo spostamento migliore entro raggio metri intorno a centro, e quanto combacia (0-1)"""
        b = shapely.total_bounds(geo); x0, y0, x1, y1 = [int(v) for v in (math.floor(b[0]) - 2, math.floor(b[1]) - 2, math.ceil(b[2]) + 2, math.ceil(b[3]) + 2)]; B = disegna(geo, x0, y1, x1 - x0, y1 - y0); n = B.sum()
        if n < 10: return 0, 0, 0
        cx, cy = round(centro[0]), round(centro[1]); A = s.bersaglio(x0 + cx - raggio, y0 + cy - raggio, x1 + cx + raggio, y1 + cy + raggio)
        # il vuoto conta quanto il pieno: una casa in mezzo a un isolato non deve scivolare dentro un palazzo più grande
        r = cv2.matchTemplate(A, B, cv2.TM_CCORR) / n; F = cv2.dilate(B, np.ones((7, 7), np.uint8)) - B; m = F.sum()
        if m > 10: r = r - .5 * cv2.matchTemplate(A, F, cv2.TM_CCORR) / m
        Y, X = np.mgrid[raggio:-raggio - 1:-1, -raggio:raggio + 1]; q = r - freno * np.hypot(X, Y); i, j = np.unravel_index(np.argmax(q), q.shape); d = [0., 0.]
        # la frazione di metro, dalla parabola sui punti accanto al massimo
        for a, (u, v) in enumerate(((i, j - 1), (i - 1, j))):
            w = (i, j + 1) if a == 0 else (i + 1, j)
            if min(u, v) >= 0 and w[0] < q.shape[0] and w[1] < q.shape[1]:
                e = q[u, v] - 2 * q[i, j] + q[w]
                if e < 0: d[a] = float(np.clip(.5 * (q[u, v] - q[w]) / e, -.5, .5))
        dx, dy = cx + X[i, j] + d[0], cy + Y[i, j] - d[1]; k0, k1 = A.shape[0], A.shape[1]; return float(dx), float(dy), float((A[i:i + B.shape[0], j:j + B.shape[1]] * B).sum() / n)

def _quadretto(k):
    A, T, p = _q; x, y = k; return A.cerca(p[T.query(shapely.box(x * 25 - 25, y * 25 - 25, x * 25 + 50, y * 25 + 50))], 6, .015)

def raddrizza(g, fogli, base, rilievo, dice=print):
    A = Allinea(base, rilievo); C = shapely.centroid(g); S = np.zeros((len(g), 2)); voto = np.zeros(len(g)); T = STRtree(fogli); F = np.full(len(g), -1)
    i, k = T.query(C, predicate="within"); F[i[::-1]] = k[::-1]; m = np.flatnonzero(F < 0)
    if len(m): i, k = T.query_nearest(C[m], max_distance=300, all_matches=False); F[m[i]] = k
    per = collections.defaultdict(list)
    c = shapely.get_coordinates(C)
    # le case senza foglio, o di un foglio con un punto lontanissimo, vanno a gruppi di 1 km
    for i, f in enumerate(F): per[f if f >= 0 else (-1, int(c[i, 0] // 1000), int(c[i, 1] // 1000))].append(i)
    for f in [f for f, l in per.items() if not isinstance(f, tuple) and max(np.ptp(c[l], axis=0)) > 8000]:
        for i in per.pop(f): per[(f, int(c[i, 0] // 1000), int(c[i, 1] // 1000))].append(i)
    esiti = {}; t0 = time.time()
    for f, l in per.items():
        n = len(l); q = g[l]
        # i fogli di campagna sono grandi e con poche case: servono abbastanza case perché uno spostamento grande non combaci per caso
        R = 80 if n >= 25 else 45 if n >= 10 else 25 if n >= 4 else 12; dx, dy, v = A.cerca(q, R, .12 / 80 if n >= 10 else .3 / 80); esiti[f] = (dx, dy, v, n)
    # un foglio con poche case o che combacia male si muove come i fogli vicini
    buoni = [f for f, e in esiti.items() if e[3] >= 10 and e[2] > .6 and not isinstance(f, tuple)]; cb = np.array([shapely.get_coordinates(shapely.centroid(fogli[f]))[0] for f in buoni]) if buoni else np.zeros((0, 2))
    for f, l in per.items():
        dx, dy, v, n = esiti[f]
        if (n < 10 or v < .5) and len(buoni) and v < .8:
            c = shapely.total_bounds(g[l]); d = np.hypot(cb[:, 0] - (c[0] + c[2]) / 2, cb[:, 1] - (c[1] + c[3]) / 2); w = np.argsort(d)[:4]; w = w[d[w] < 4000]
            if len(w):
                mx, my = np.median([esiti[buoni[j]][0] for j in w]), np.median([esiti[buoni[j]][1] for j in w]); a, b, u = A.cerca(g[l], 12, .02, (mx, my))
                if u >= v - .15: dx, dy = a, b
        S[l] = dx, dy
    dice(f"{len(per)} fogli in {time.time() - t0:.0f} s; spostamento tipico {np.median(np.hypot(*S.T)):.1f} m, massimo {np.hypot(*S.T).max():.0f}")
    # secondo passo: ogni casa con quelle entro 40 m, fino a 6 m
    p = np.array([shapely.affinity.translate(q, *d) for q, d in zip(g, S)], dtype=object); T = STRtree(p); D = np.zeros_like(S); pezzi = collections.defaultdict(list); c = shapely.get_coordinates(shapely.centroid(p))
    for i, (x, y) in enumerate(c): pezzi[(int(x // 25), int(y // 25))].append(i)
    # le case nello stesso quadretto di 25 m si muovono insieme
    global _q; _q = (A, T, p); K = sorted(pezzi)
    with multiprocessing.get_context("fork").Pool(os.cpu_count()) as pool:
        for k, (dx, dy, u) in zip(K, pool.imap(_quadretto, K, chunksize=200)): D[pezzi[k]] = dx, dy; voto[pezzi[k]] = u
    # niente strappi tra un quadretto e l'altro: media pesata dei vicini
    ck = np.array(K, dtype=float); from scipy.spatial import cKDTree; tk = cKDTree(ck); dk = np.array([D[pezzi[k][0]] for k in K]); vk = np.array([max(.02, voto[pezzi[k][0]]) ** 3 for k in K])
    for k, vic in zip(K, tk.query_ball_point(ck, 2.3)):
        w = vk[vic] / (1 + np.hypot(*(ck[vic] - k).T)); D[pezzi[k]] = (dk[vic] * w[:, None]).sum(0) / w.sum()
    S += D; dice(f"case al loro posto in {time.time() - t0:.0f} s"); _q = None; return np.array([shapely.affinity.translate(q, *d) for q, d in zip(p, D)], dtype=object)

def altezze(g, rilievo, base, P, blocco=500):
    """mediana, gronda e colmo dal LiDAR sulla sagoma di ogni casa; se manca, le misure o la stima dell'edificio della base che ci sta sotto"""
    n = len(g); M = np.full((n, 3), np.nan); quota = np.zeros(n); c = shapely.get_coordinates(shapely.centroid(g)); pezzi = collections.defaultdict(list)
    for i, (x, y) in enumerate(c): pezzi[(int(x // blocco), int(y // blocco))].append(i)
    for l in pezzi.values():
        b = shapely.total_bounds(g[l]); x0, y0, x1, y1 = [int(v) for v in (math.floor(b[0]) - 1, math.floor(b[1]) - 1, math.ceil(b[2]) + 1, math.ceil(b[3]) + 1)]; L = rilievo(x0, y0, x1, y1)
        if np.isnan(L).all(): continue
        r = shapely.buffer(g[l], -.6); r = np.where(shapely.is_empty(r), g[l], r); E = disegna(r, x0, y1, x1 - x0, y1 - y0, valori=np.arange(1, len(l) + 1)); s = (E > 0) & ~np.isnan(L); e, h = E[s], L[s]; o = np.argsort(e, kind="stable"); e, h = e[o], h[o]; t = np.flatnonzero(np.diff(e)) + 1
        if not len(e): continue
        for q, v in zip(np.split(e, t), np.split(h, t)):
            i = l[q[0] - 1]; alti = v[v > 1.8]; quota[i] = len(alti) / len(v)
            if len(v) >= 4 and quota[i] >= .5: M[i] = np.percentile(alti, (50, 25, 90))
    i, k = STRtree(base).query(g, predicate="intersects"); a = np.concatenate([shapely.area(shapely.intersection(g[i[j:j + 100000]], base[k[j:j + 100000]])) for j in range(0, max(len(i), 1), 100000)]); sotto = np.full(n, -1); o = np.argsort(a); sotto[i[o]] = k[o]; tot = np.bincount(i, a, n); return M, quota, sotto, tot / np.maximum(shapely.area(g), .1)

def togli(g, case, dentro=None):
    """g meno le case, su una griglia di 1 cm: i contorni del catasto a volte si incrociano di un millimetro e il conto esatto non riesce"""
    for passo in (.01, .1):
        try:
            u = shapely.union_all(shapely.make_valid(case), grid_size=passo); g = shapely.make_valid(g)
            if dentro is not None: g = shapely.intersection(g, shapely.make_valid(dentro), grid_size=passo)
            return shapely.difference(g, u, grid_size=passo)
        except shapely.errors.GEOSException: pass
    return None  # uno su un milione: l'edificio del catasto basta

def unisci(p, M, sotto, base, P, esce):
    """le case del catasto e, dove il catasto non ha niente, gli edifici o i pezzi di edificio della base"""
    p = np.array([q if q.geom_type == "Polygon" else max((v for v in getattr(q, "geoms", []) if v.geom_type == "Polygon"), key=lambda v: v.area, default=None) for q in p], dtype=object); vive = np.array([q is not None for q in p]); T = STRtree(p)
    c = shapely.get_coordinates(shapely.centroid(np.where(vive, p, shapely.Point(0, 0)))); mis = np.flatnonzero(~np.isnan(M[:, 0]))
    from scipy.spatial import cKDTree
    tk = cKDTree(c[mis]) if len(mis) else None; f = lambda v: None if v is None or np.isnan(v) else round(float(v), 1)
    def scrivi(g, h, gr, co, tetto, fonte_h, fonte, d, i):
        muri = gr if tetto == "falde" and gr else h; pi = d.get("piani") if d.get("fonte_altezza") == "osm_piani" else None
        esce.append((g, {"id": i, "altezza": f(h), "piani": int(pi or max(1, round(muri / 3))), "gronda": f(gr), "colmo": f(co), "tetto": tetto, "fonte_altezza": fonte_h, "fonte": fonte, "epoca": d.get("epoca"), "uso": d.get("uso"), "anno_costruzione": d.get("anno_costruzione")}))
    falde = lambda gr, co: "falde" if gr and co and .8 < co - gr < 6 else "piano"
    for i in np.flatnonzero(vive):
        d = P[sotto[i]] if sotto[i] >= 0 else {}; n = f"c{c[i, 0]:.0f}_{c[i, 1]:.0f}"
        if not np.isnan(M[i, 0]): scrivi(p[i], *M[i], falde(M[i, 1], M[i, 2]), "lidar_regione", "catasto", d, n); continue
        if d.get("mediana"): scrivi(p[i], d["mediana"], d.get("gronda"), d.get("colmo"), d.get("tetto") or None, d.get("fonte_misura") or "ministero", "catasto", d, n); continue
        if p[i].area < 25: h = min(2.7, d.get("altezza") or 2.7); da = "tipica"  # tettoie, garage, depositi
        elif d.get("altezza"): h = d["altezza"]; da = d.get("fonte_altezza") or "stima"
        else:
            # una casa nuova che nessuno ha misurato: come quelle misurate lì intorno
            h = 4.5; da = "tipica"
            if tk is not None:
                e, k = tk.query(c[i], k=5); k = k[np.isfinite(e) & (e < 150)]
                if len(k) >= 3: h = float(np.median(M[mis[k], 0])); da = "vicine"
        scrivi(p[i], h, None, None, None, da, "catasto", d, n)
    # la base: intera dove il catasto non c'è, il pezzo che manca dove c'è solo in parte (stanze, non strisce lungo i muri)
    i, k = T.query(base, predicate="intersects"); per = collections.defaultdict(list)
    for a, b in zip(i, k):
        if vive[b]: per[a].append(b)
    resti = []; di = []
    for j, g in enumerate(base):
        if j in per:
            r = togli(g, p[per[j]])
            if r is None or not (r.area > .3 * g.area or r.area > 40): continue
            # quello che resta dopo aver tolto le strisce, senza uscire dall'edificio
            r = togli(r.buffer(-1.7, join_style="mitre").buffer(1.7, join_style="mitre"), p[per[j]], g)
            if r is None: continue
            l = [q for q in getattr(r, "geoms", [r]) if q.geom_type == "Polygon" and q.area > 25]
        else: l = [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and q.area > 5]
        resti += l; di += [j] * len(l)
    return resti, di, scrivi, falde

def fai(a):
    t0 = time.time(); dice = lambda *x: print(*x, f"({time.time() - t0:.0f} s, memoria massima {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.1f} GB)", flush=True); g, z = leggi_catasto(a.fabbricati); dice(len(g), "case del catasto"); P, b = leggi_base(a.base, a.piu, z if a.solo_letti else None); del z; libera(); dice(len(b), "edifici della base"); R = Rilievo(a.lidar)
    d = [e for f in a.fogli for e in json.load(gzip.open(f))["features"]]; fo = shapely.make_valid(piano(np.array([shapely.geometry.shape(f["geometry"]) for f in d], dtype=object))); del d; p = raddrizza(g, fo, b, R, dice); del g, fo; libera(); M, _, s, _ = altezze(p, R, b, P); libera(); dice("altezze")
    with gzip.open(a.uscita, "wt", compresslevel=4) as f:
        esce = Scrittore(f, torna); resti, di, scrivi, falde = unisci(p, M, s, b, P, esce); del p, b, M, s; libera(); dice("case e base unite")
        resti = np.array(resti, dtype=object); Mr = altezze(resti, R, resti, P)[0] if len(resti) else []; c = shapely.get_coordinates(shapely.centroid(resti)) if len(resti) else []
        for r, j, m, (x, y) in zip(resti, di, Mr, c):
            e = P[j]; n = f"b{x:.0f}_{y:.0f}"
            if not np.isnan(m[0]): scrivi(r, *m, falde(m[1], m[2]), "lidar_regione", "base", e, n)
            elif e.get("mediana"): scrivi(r, e["mediana"], e.get("gronda"), e.get("colmo"), e.get("tetto") or None, e.get("fonte_misura") or "ministero", "base", e, n)
            else: scrivi(r, e.get("altezza") or 3, None, None, None, e.get("fonte_altezza") or "stima", "base", e, n)
        esce.scarica()
    dice(esce.n, "edifici:", dict(esce.k.most_common()))

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("fabbricati", nargs="+"); p.add_argument("--base", required=True); p.add_argument("--piu"); p.add_argument("--lidar"); p.add_argument("--fogli", nargs="+", required=True); p.add_argument("--uscita", required=True); p.add_argument("--solo-letti", action="store_true"); fai(p.parse_args())
