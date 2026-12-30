"""Altezze degli edifici dalle fonti regionali e dalla griglia a 2 m del Ministero, accanto al rilievo a 1 m del Ministero (lidar.py).
Dove ci sono più rilievi vince il migliore (ORDINE in altezze.py): quelli di MIGLIORI misurano tutti gli edifici, gli altri solo quelli che il Ministero non ha.

  python superfici.py leggi FONTE K N [minuti]     la parte K di N della fonte -> lavoro/superficie_FONTE_K.csv.gz e .fatti.txt; rilanciato, riparte da dove era

Le sagome sono quelle delle tessere già pubblicate (tessere/<regione>.pmtiles). Le colonne del risultato sono le stesse di lidar_parte_*.csv.gz: altezze.py le unisce tutte.

FONTI
  costa      Ministero dell'Ambiente, LiDAR 2008-2012 a 2 m, fascia costiera di 13 regioni (CC BY 4.0)
  toscana    Regione Toscana, superficie 2021 a 1 m da foto aeree, meno il terreno a 1 m (LiDAR 2019-2021) o a 10 m (CC BY 4.0)
  bolzano    Provincia di Bolzano, superficie e terreno a 0,5 m (CC0)
  trento     Provincia di Trento, modello dei soli edifici e terreno a 0,5 m, LiDAR 2014-2018 (CC BY 4.0)
  genova     Comune di Genova, LiDAR 2018 a 0,5 m in città e a 1 m nel resto del comune
  firenze    Comune di Firenze, LiDAR 2023 (CC BY 4.0)
  venezia    Città metropolitana di Venezia, superficie e terreno 2014
  veneto     Regione Veneto, database topografici (altezza di ogni unità volumetrica) e, dove mancano, carta tecnica 1:5000 con la quota di gronda (IODL 2.0)
"""
import csv, glob, gzip, json, math, os, re, shutil, subprocess, sys, threading, time, urllib.parse, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests, shapely
from pyproj import Transformer
import lidar as L

CAMPI = ["id", "altezza_lidar_m", "altezza_gronda_m", "altezza_mediana_m", "copertura", "presente", "tetto", "fonte"]
REGIONI = {"costa": ["friuli_venezia_giulia", "veneto", "emilia_romagna", "toscana", "marche", "abruzzo", "lazio", "puglia", "molise", "campania", "basilicata", "calabria", "sicilia"], "toscana": ["toscana"], "bolzano": ["trentino_alto_adige"],
           "trento": ["trentino_alto_adige"], "venezia": ["veneto"], "genova": ["liguria"], "firenze": ["toscana"], "veneto": ["veneto"]}
MIGLIORI = {"genova", "firenze", "trento", "bolzano", "venezia"}; Z = 15; INSIEME = 3
s = requests.Session(); s.headers["User-Agent"] = "Mozilla/5.0 (edifici-portale; github.com/freidrichs-web/edifici-portale)"; s.verify = True

def prendi(url, prove=7, **k):
    for t in range(prove):
        try:
            r = s.get(url, timeout=180, **k)
            if r.status_code == 404: return None
            r.raise_for_status(); return r.content
        except requests.RequestException as e:
            if t == prove - 1: raise RuntimeError(f"{url[:120]}: {e}")
            time.sleep(4 * (t + 1))

# ---- le sagome da misurare
def edifici(regione, tutti=False):
    """{(x, y) zoom 14: {id: poligono in gradi}} degli edifici senza la misura del Ministero, o di tutti"""
    from pmtiles.reader import Reader, MmapSource, all_tiles
    import mapbox_vector_tile as M
    o = {}; n = 2 ** Z
    with open(f"tessere/{regione}.pmtiles", "rb") as f:
        for (z, x, y), b in all_tiles(MmapSource(f)):
            if z != Z: continue
            q = M.decode(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b, default_options={"y_coord_down": True}).get("edifici")
            if not q: continue
            e = q["extent"]; u = o.setdefault((x // 2, y // 2), {})
            for v in q["features"]:
                p = v["properties"]
                if not p.get("id") or (p.get("mediana") and not tutti and p.get("fonte_misura", "ministero") == "ministero"): continue
                g = shapely.geometry.shape(v["geometry"])
                if g.is_empty or not g.area: continue
                def gradi(c): return np.column_stack(((x + c[:, 0] / e) / n * 360 - 180, np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * (y + c[:, 1] / e) / n))))))
                g = shapely.make_valid(shapely.transform(g, gradi)); v = u.get(p["id"])
                # un edificio a cavallo di due tessere compare in entrambe, tagliato: vale il pezzo più grande
                if v is None or g.area > v.area: u[p["id"]] = g
    return o

def misura(ids, geo, alto, terra, tr, passo, fonte, forma=True):
    """le misure degli edifici su una griglia: geo è già nel sistema della griglia, passo in metri (x, y)"""
    from rasterio.features import rasterize
    f = [(g, i + 1) for i, g in enumerate(geo) if not g.is_empty]
    if not f: return []
    lab = rasterize(f, out_shape=alto.shape, transform=tr, fill=0, dtype="int32"); sel = lab > 0
    if not sel.any(): return []
    gy, gx = np.gradient(alto, passo[1], passo[0]); pe = np.degrees(np.arctan(np.hypot(gx, gy))); es = (np.degrees(np.arctan2(-gx, gy)) + 360) % 360
    l = lab[sel]; o = np.argsort(l, kind="stable"); l = l[o]; t = np.flatnonzero(np.diff(l)) + 1; V = [np.split(a[sel][o], t) for a in (alto - terra, terra, pe, es)]; out = []
    for i, (k, h, q, p, e) in enumerate(zip(np.split(l, t), *V)):
        k = int(k[0]) - 1
        if len(h) < 4: continue
        with np.errstate(all="ignore"): r = L.statistiche(h, q, len(h), p, e) if forma else L.statistiche(h, q, len(h))
        if r: out.append({"id": ids[k], "altezza_lidar_m": r["altezza_lidar_m"], "altezza_gronda_m": r["altezza_gronda_m"], "altezza_mediana_m": r["altezza_mediana_m"], "copertura": r["copertura"], "presente": r["presente"], "tetto": r.get("tetto", ""), "fonte": fonte})
    return out

def nel_sistema(u, epsg, restringi=.6):
    t = Transformer.from_crs(4326, epsg, always_xy=True); ids = list(u); g = shapely.transform(np.array([u[i] for i in ids], dtype=object), lambda c: np.column_stack(t.transform(c[:, 0], c[:, 1])))
    r = shapely.buffer(g, -restringi); return ids, np.where(shapely.is_empty(r), g, r)

def griglia(b):
    import rasterio
    with rasterio.MemoryFile(b) as m, m.open() as d:
        v = d.read(1).astype("float32"); v[(v < -400) | (v > 5000)] = np.nan
        if d.nodata is not None: v[v == np.float32(d.nodata)] = np.nan
        return v, d.transform

def riquadro(geo, m=12):
    b = shapely.total_bounds(np.array(geo, dtype=object)); return [math.floor(b[0] - m), math.floor(b[1] - m), math.ceil(b[2] + m), math.ceil(b[3] + m)]

# ---- le fonti a griglia: dal gruppo di edifici alle misure
def toscana(u):
    ids, g = nel_sistema(u, 25832); x0, y0, x1, y1 = riquadro(g, 40); w, h = x1 - x0, y1 - y0
    f = lambda l: griglia(prendi(f"https://www502.regione.toscana.it/wmsraster/com.rt.wms.RTmap/wms?map=wmsmorfologia&service=WMS&version=1.3.0&request=GetMap&layers=rt_morfologia.{l}&styles=&crs=EPSG:25832&bbox={x0},{y0},{x1},{y1}&width={w}&height={h}&format=image/tiff"))
    a, tr = f("iddsm2021.1m.rt"); a[a <= 0] = np.nan
    if not np.isfinite(a).any(): return []
    fine = f("iddtm.1m.irs")[0]; fine[fine <= 0] = np.nan; t = np.where(np.isfinite(fine), fine, f("iddtm.10m.rt")[0])
    # superficie e terreno sono rilievi diversi: fuori dalle case, il livello più basso dice di quanto non combaciano
    from rasterio.features import rasterize
    v = (a - t)[rasterize([(q, 1) for q in shapely.buffer(g, 4) if not q.is_empty], out_shape=a.shape, transform=tr) == 0]; v = v[np.isfinite(v)]
    if len(v) > 500:
        d = float(np.percentile(v, 20))
        if abs(d) < 3: t = t + d
    return misura(ids, g, a, t, tr, (1, 1), "toscana")

def bolzano(u):
    ids, g = nel_sistema(u, 25832); x0, y0, x1, y1 = riquadro(g); q = []
    for l in ("DigitalElevationModel-0.5m", "DigitalTerrainModel-0.5m"):
        b = prendi(f"https://geoservices9.civis.bz.it/geoserver/ows?service=WCS&version=2.0.1&request=GetCoverage&coverageId=p_bz-Elevation__{l}&subset=E({x0},{x1})&subset=N({y0},{y1})&scalefactor=0.5&format=image/tiff&geotiff:compression=DEFLATE&geotiff:predictor=3")
        if b is None or b[:2] not in (b"II", b"MM"): return []  # fuori dal rilievo
        v, tr = griglia(b); v[v <= 0] = np.nan; q.append(v)
    if q[0].shape != q[1].shape: return []
    return misura(ids, g, q[0], q[1], tr, (tr.a, -tr.e), "bolzano")

def venezia(u):
    ids, g = nel_sistema(u, 3003); x0, y0, x1, y1 = riquadro(g); q = []
    for l in ("DSM2014", "DTM2014"):
        b = prendi(f"https://catalogogis.cittametropolitana.ve.it/geoserver/cmve/wcs?service=WCS&version=2.0.1&request=GetCoverage&coverageId=cmve__{l}&subset=X({x0},{x1})&subset=Y({y0},{y1})&scalefactor=0.25&format=image/tiff&geotiff:compression=DEFLATE&geotiff:predictor=3")
        if b is None or b[:2] not in (b"II", b"MM"): return []
        v, tr = griglia(b); v[v < -50] = np.nan; q.append(v)
    h, w = np.minimum(q[0].shape, q[1].shape); return misura(ids, g, q[0][:h, :w], q[1][:h, :w], tr, (tr.a, -tr.e), "venezia")

def trento(u):
    from rasterio.transform import from_origin
    ids, g = nel_sistema(u, 25832); C = {}; out = []
    for i, p in zip(ids, g):
        a = p.bounds
        for x in range(int(a[0] // 500), int(a[2] // 500) + 1):
            for y in range(int(a[1] // 500), int(a[3] // 500) + 1): C.setdefault((x, y), []).append((i, p))
    for (x, y), l in C.items():
        q = []
        for d, n in (("dbm", "DBM"), ("dtm", "DTM")):
            b = prendi(f"https://siatservices.provincia.tn.it/stemdata/2014_lidar_{d}_xyz/5h{x * 5:04d}{y * 5:05d}_{n}.xyz.zip")
            if b is None: break
            import io; z = zipfile.ZipFile(io.BytesIO(b)); a = np.array(z.read(z.namelist()[0]).split(), dtype="float32" if False else "float64").reshape(-1, 3); v = np.full((1000, 1000), np.nan, dtype="float32")
            c = ((a[:, 0] - x * 500) * 2).astype(int); r = ((y * 500 + 500 - a[:, 1]) * 2).astype(int); k = (c >= 0) & (c < 1000) & (r >= 0) & (r < 1000) & (a[:, 2] > 0); v[r[k], c[k]] = a[k, 2]; q.append(v)
        if len(q) == 2: out += misura([i for i, _ in l], [p for _, p in l], q[0], q[1], from_origin(x * 500, y * 500 + 500, .5, .5), (.5, .5), "trento")
    # un edificio a cavallo di due riquadri: vale quello che ne vede di più, cioè il primo con la misura più alta
    m = {}
    for r in out:
        if r["id"] not in m or r["altezza_mediana_m"] > m[r["id"]]["altezza_mediana_m"]: m[r["id"]] = r
    return list(m.values())

GENOVA = {"1020":[501565,4924514,1677,1409],"1030":[499908,4924513,1677,1409],"1130":[503221,4924514,1678,1410],"1210":[475049,4923167,1682,1414],"1220":[475043,4921778,1683,1415],"1230":[473385,4921784,1684,1415],"1240":[473391,4923173,1683,1414],"1310":[478363,4923156,1682,1414],"1320":[478358,4921767,1682,1414],"1330":[476701,4921773,1682,1414],"1340":[476706,4923161,1682,1414],"1410":[481678,4923146,1681,1413],"1420":[481674,4921757,1681,1414],"1430":[480016,4921762,1682,1414],"1440":[480020,4923151,1682,1413],"1510":[484993,4923139,1680,1412],"1520":[484989,4921750,1681,1412],"1530":[483332,4921754,1681,1412],"1540":[483335,4923142,1681,1412],"1610":[488307,4923133,1680,1411],"1620":[488304,4921744,1680,1412],"1630":[486647,4921747,1680,1412],"1640":[486650,4923136,1680,1411],"1710":[491622,4923129,1678,1410],"1720":[491620,4921740,1679,1411],"1730":[489962,4921742,1680,1411],"1740":[489964,4923131,1679,1410],"1810":[494936,4923126,1678,1410],"1820":[494935,4921737,1678,1410],"1830":[493278,4921739,1678,1410],"1840":[493279,4923127,1678,1410],"1910":[498251,4923125,1677,1409],"1920":[498251,4921736,1678,1409],"1930":[496593,4921737,1678,1409],"1940":[496593,4923125,1678,1409],"2010":[501565,4923125,1678,1409],"2020":[501566,4921737,1678,1409],"2030":[499908,4921736,1678,1409],"2040":[499908,4923125,1678,1409],"2130":[503223,4921737,1678,1410],"2140":[503222,4923126,1678,1410],"2210":[475038,4920390,1683,1414],"2220":[475033,4919001,1683,1415],"2230":[473374,4919007,1684,1415],"2240":[473380,4920396,1683,1414],"2310":[478354,4920379,1682,1414],"2320":[478349,4918990,1683,1414],"2330":[476691,4918996,1683,1414],"2340":[476696,4920384,1682,1414],"2410":[481670,4920369,1682,1413],"2420":[481666,4918980,1682,1414],"2430":[480008,4918985,1682,1414],"2440":[480012,4920374,1682,1413],"2510":[484986,4920362,1681,1412],"2520":[484982,4918973,1682,1412],"2530":[483324,4918977,1682,1412],"2540":[483328,4920365,1681,1412],"2610":[488302,4920356,1680,1411],"2620":[488299,4918967,1681,1412],"2630":[486641,4918970,1681,1412],"2640":[486644,4920359,1680,1411],"2710":[491618,4920352,1680,1410],"2720":[491616,4918963,1680,1411],"2730":[489958,4918965,1680,1411],"2740":[489960,4920354,1680,1410],"2810":[494934,4920349,1679,1410],"2820":[494933,4918960,1679,1410],"2830":[493275,4918962,1679,1410],"2840":[493276,4920350,1679,1410],"2910":[498251,4920348,1678,1409],"2920":[498250,4918959,1679,1409],"2930":[496592,4918960,1679,1409],"2940":[496592,4920348,1679,1409],"3010":[501566,4920348,1678,1409],"3020":[501567,4918960,1678,1409],"3030":[499909,4918959,1678,1409],"3040":[499909,4920348,1678,1409],"3120":[504882,4918962,1680,1410],"3130":[503224,4918960,1679,1410],"3140":[503224,4920349,1678,1410],"3210":[475027,4917612,1684,1415],"3310":[478345,4917602,1683,1414],"3340":[476686,4917607,1683,1414],"3410":[481662,4917592,1682,1413],"3440":[480003,4917597,1683,1413],"3510":[484979,4917585,1682,1412],"3520":[484976,4916196,1682,1412],"3540":[483320,4917588,1682,1412],"3610":[488297,4917579,1681,1411],"3620":[488295,4916190,1681,1412],"3630":[486636,4916193,1681,1412],"3640":[486638,4917582,1681,1411],"3710":[491615,4917575,1680,1410],"3720":[491613,4916186,1680,1411],"3730":[489954,4916188,1681,1411],"3740":[489956,4917577,1680,1410],"3810":[494932,4917572,1680,1410],"3820":[494931,4916183,1680,1410],"3830":[493272,4916185,1680,1410],"3840":[493273,4917573,1680,1410],"3910":[498250,4917571,1679,1409],"3920":[498249,4916182,1680,1409],"3930":[496590,4916183,1680,1409],"3940":[496591,4917571,1679,1409],"4010":[501567,4917571,1679,1409],"4020":[501567,4916183,1680,1409],"4030":[499909,4916182,1679,1409],"4040":[499909,4917571,1678,1409],"4110":[504883,4917573,1680,1410],"4120":[504884,4916185,1681,1410],"4130":[503226,4916183,1680,1410],"4140":[503225,4917572,1679,1410],"4230":[506543,4916186,1220,1411],"4240":[506542,4917575,1221,1410],"4310":[494930,4914795,1680,1410],"4340":[493270,4914796,1681,1410],"4410":[498249,4914794,1680,1409],"4420":[498249,4913826,1680,988],"4440":[496589,4914794,1680,1409],"4510":[501568,4914794,1679,1409],"4520":[501568,4913826,1680,989],"4530":[499909,4913826,1679,988],"4540":[499909,4914794,1679,1409],"4610":[504886,4914796,1680,1410],"4620":[504887,4913826,1681,992],"4630":[503227,4913826,1681,990],"4640":[503227,4914795,1680,1410],"4720":[485002,4927305,1679,1412],"4810":[473262,4923179,154,1414],"4910":[491612,4914797,1680,1411],"4940":[489953,4914799,1681,1411]}  # foglio: angolo sud-ovest, colonne, righe (1 m)
DOVE = {"genova": (8.65, 44.36, 9.11, 44.53), "firenze": (11.14, 43.72, 11.34, 43.84)}
def asc(b):
    t = b.split(None, 12); q = {t[i].decode().lower(): float(t[i + 1]) for i in range(0, 12, 2)}; v = np.array(t[12].split(), dtype="float32").reshape(int(q["nrows"]), int(q["ncols"])); v[v < -100] = np.nan
    return v, q["xllcorner"], q["yllcorner"], q["cellsize"]

def genova(u):
    from rasterio.transform import from_origin
    ids, g = nel_sistema(u, 25832); C = np.array([shapely.get_coordinates(shapely.centroid(p))[0] for p in g]); out = {}
    for n, (x, y, w, h) in GENOVA.items():
        k = np.flatnonzero((C[:, 0] >= x) & (C[:, 0] < x + w) & (C[:, 1] >= y) & (C[:, 1] < y + h))
        if not len(k): continue
        # in città ogni foglio è diviso in quattro a 0,5 m; fuori c'è solo quello intero a 1 m
        for alto, terra, nomi in (("01_DSM_50CM_REV", "02_DTM_50CM_REV", [int(n) + i for i in (1, 2, 3, 4)]), ("03_DSM_1M", "04_DTM_1M", [n])):
            for m in nomi:
                if all(ids[i] in out for i in k): break
                a = prendi(f"https://mappe.comune.genova.it/gis/rilievo/{alto}/DSM{m}.asc"); b = a and prendi(f"https://mappe.comune.genova.it/gis/rilievo/{terra}/DTM{m}.asc")
                if not a or not b: continue
                (a, ax, ay, c), (b, bx, by, d) = asc(a), asc(b); tr = from_origin(ax, ay + c * a.shape[0], c, c)
                if a.shape != b.shape or abs(ax - bx) > .3 or abs(ay - by) > .3: continue
                q = [i for i in k if ids[i] not in out and ax <= C[i, 0] < ax + c * a.shape[1] and ay <= C[i, 1] < ay + c * a.shape[0]]
                for r in misura([ids[i] for i in q], [g[i] for i in q], a, b, tr, (c, c), "genova"): out[r["id"]] = r
    return list(out.values())

ARCHIVIO = None; CHIAVE = threading.Lock()
def firenze(u):
    """i due archivi del Comune (superficie e terreno) si scaricano una volta sola"""
    import rasterio; from rasterio.windows import from_bounds; from rasterio.merge import merge
    global ARCHIVIO
    with CHIAVE:
      if ARCHIVIO is None:
        q = []
        for n, i, f in (("dsm", 7684, 22564), ("dtm", 7683, 22484)):
            d = f"/tmp/firenze_{n}"; os.makedirs(d, exist_ok=True); b = prendi(f"https://data.comune.fi.it/datastore/download.php?id={i}&type=99&format=url&file_format=url&file_id={f}"); print("  ", n, len(b), b[:8], flush=True); z = f"{d}/a.zip"; open(z, "wb").write(b)
            if b[:2] == b"PK": zipfile.ZipFile(z).extractall(d)
            else: subprocess.run(["7z", "x", "-y", "-o" + d, z], check=False, stdout=subprocess.DEVNULL) if b[:2] == b"7z" else os.replace(z, d + "/a.tif")
            l = [x for x in glob.glob(d + "/**/*", recursive=True) if x.lower().endswith((".tif", ".tiff", ".asc", ".img", ".ecw"))]; print("  ", len(l), l[:3], flush=True); q.append(l)
        ARCHIVIO = q
    q = []
    for l in ARCHIVIO:
        D = [rasterio.open(x) for x in l]; e = (D[0].crs.to_epsg() if D[0].crs else None) or 3003; ids, g = nel_sistema(u, e); b = riquadro(g); D = [d for d in D if d.bounds.left < b[2] and d.bounds.right > b[0] and d.bounds.bottom < b[3] and d.bounds.top > b[1]]
        if not D: return []
        v, tr = merge(D, bounds=b, res=.5, nodata=-9999); v = v[0].astype("float32"); v[v < -50] = np.nan; q.append(v)
    h, w = np.minimum(q[0].shape, q[1].shape); return misura(ids, g, q[0][:h, :w], q[1][:h, :w], tr, (.5, .5), "firenze")

# ---- Ministero, 2 m: i riquadri si chiedono a gruppi e il portale li prepara
def costa_elenco():
    o = []; k = 0
    while True:
        d = json.loads(prendi(L.GRIGLIA.replace("/2/query", "/1/query"), params={"where": "1=1", "outFields": "fid,tavola,regione,contratto,data,pst,x1,y1,x3,y3", "returnGeometry": "false", "orderByFields": "fid", "resultOffset": k, "resultRecordCount": 2000, "f": "json"})); f = d.get("features", [])
        o += [x["attributes"] for x in f if (x["attributes"]["pst"] or "").strip()]; k += len(f)
        if not f or (len(f) < 2000 and not d.get("exceededTransferLimit")): return o

def costa_gruppo(gruppo, E, cartella):
    """gruppo: riquadri; E: {tavola: {id: poligono}}"""
    file = {}
    for p, strato in (("dsm2", "dsm_first_2x2"), ("dtm2", "dtm_2x2")):
        L.PRODOTTI[p] = strato; sid = L.richiedi(p, gruppo); u = L.attendi(sid, 2700) if sid else []
        if not u: raise RuntimeError(f"il portale non ha dato {strato}")
        for x in u:
            z = L.scarica(x, f"{cartella}/{p}")
            if not z: continue
            with zipfile.ZipFile(z) as zz:
                for n in zz.namelist():
                    m = re.search(r"([A-D]\d{8}_\d{4})", n)
                    if m and n.lower().endswith((".tif", ".tiff")): file.setdefault(m[1], {})[p] = zz.extract(n, f"{cartella}/{p}")
            os.remove(z)
    out = []
    for t in gruppo:
        f = file.get(t["tavola"], {})
        if len(f) < 2: continue
        try:
            a, tr, _, _ = L.leggi_raster(f["dsm2"], t); b = L.leggi_raster(f["dtm2"], t)[0]
        except Exception as e: print("  illeggibile", t["tavola"], str(e)[:100]); continue
        if a.shape != b.shape: continue
        u = E[t["tavola"]]; ids = list(u); g = np.array([u[i] for i in ids], dtype=object); r = shapely.buffer(g, -.8e-5); g = np.where(shapely.is_empty(r), g, r); c = math.cos(math.radians(float(t["y3"])))
        # a 2 m la forma del tetto non si legge
        out += misura(ids, g, a, b, tr, (abs(tr.a) * 111320 * c, abs(tr.e) * 110574), "costa", False)
    return out

# ---- Veneto: vettoriale
V = "https://idt2.regione.veneto.it/idt/download/layerDownload/"
def veneto_elenco():
    prendi("https://idt2.regione.veneto.it/idt/downloader/download"); lotti = {}; fogli = {}
    for p in ("023", "024", "025", "026", "027", "028", "029"):
        r = json.loads(prendi(V + "getCartaTecnicaByProvincia", params={"codIstatProvincia": p, "formatoFile": "SHAPE"}))["result"]; r = r.get("data", r) if isinstance(r, dict) else r
        for x in r:
            if x["tipo"] == "GEODBT" and x["label"] == "ETRF2000": lotti[x["b_nome"]] = x["agg"]
            # lo stesso foglio può esserci più volte: il più recente; il fuso Est si legge con il suo sistema
            if x["tipo"] == "CTRN5000" and (x["a_codice"] not in fogli or str(x["agg"]) > str(fogli[x["a_codice"]]["agg"])): fogli[x["a_codice"]] = x
    return [("lotto", n, None) for n in sorted(lotti)] + [("foglio", c, x) for c, x in sorted(fogli.items())]

def leggi_shp(z, nome, dove):
    import pyogrio.raw
    with zipfile.ZipFile(z) as q:
        n = [x for x in q.namelist() if re.fullmatch(nome + r"\.(shp|dbf|shx|prj)", x.rsplit("/", 1)[-1], re.I)]
        if len(n) < 3: return None
        for x in n: open(f"{dove}/{x.rsplit('/', 1)[-1].lower()}", "wb").write(q.read(x))
    m, _, g, c = pyogrio.raw.read(f"{dove}/{nome.lower()}.shp"); g = shapely.from_wkb(g, on_invalid="fix"); k = ~shapely.is_missing(g); return {n: v[k] for n, v in zip(m["fields"], c)}, g[k], m["crs"]

def veneto(voce, albero, ids, geo):
    """geo in EPSG:25832, albero su geo"""
    tipo, nome, x = voce; dove = f"/tmp/veneto_{os.getpid()}_{threading.get_ident()}"; shutil.rmtree(dove, ignore_errors=True); os.makedirs(dove); z = f"{dove}/a.zip"
    b = prendi(V + "downloadGeoDBT", params={"lotto": nome, "rif": "ETRF2000", "type": "aree"}) if tipo == "lotto" else prendi(V + "downloadCtrn5000_10000_Ctrr10000", params={"dataCtrDtmId": x["dataCtrDtmId"]})
    if not b or b[:2] != b"PK": return []
    open(z, "wb").write(b)
    if tipo == "lotto":
        q = leggi_shp(z, "UN_VOL", dove)
        if not q: print("  senza unità volumetriche:", nome); return []
        d, g, crs = q; h = np.array([float(str(v).replace(",", ".")) if v not in (None, "") else np.nan for v in d["UN_VOL_AV"]]); crs = crs or "EPSG:6876"
    else:
        q = leggi_shp(z, "fabbric", dove); t = [leggi_shp(z, n, dove) for n in ("punti_q", "viabilit", "curve")]
        if not q: return []
        d, g, _ = q; crs = "EPSG:3003" if "Ovest" in str(x.get("fuso")) else "EPSG:3004"; P = []
        if t[0]: P.append(np.column_stack((shapely.get_coordinates(t[0][1]), t[0][0]["QUOTA"].astype(float)[shapely.get_coordinates(t[0][1], return_index=True)[1]])))
        for k in t[1:]:
            if k: P.append(shapely.get_coordinates(k[1], include_z=True))
        P = np.vstack(P) if P else np.zeros((0, 3)); P = P[np.isfinite(P[:, 2]) & (P[:, 2] > -20) & (P[:, 2] != 0)]
        if len(P) < 20: return []
        # la sagoma sta alla quota di gronda; il terreno è la media dei punti quotati vicini, più peso ai più vicini
        from scipy.spatial import cKDTree
        c, i = shapely.get_coordinates(g, include_z=True, return_index=True); n = np.bincount(i, minlength=len(g)); gro = np.bincount(i, np.nan_to_num(c[:, 2]), len(g)) / np.maximum(n, 1); dis, vic = cKDTree(P[:, :2]).query(np.nan_to_num(shapely.get_coordinates(shapely.centroid(g))), k=6)
        w = 1 / np.maximum(dis, 2) ** 2; h = gro - (P[vic, 2] * w).sum(1) / w.sum(1); h[(gro == 0) | (dis[:, 0] > 60)] = np.nan
    ok = np.isfinite(h) & (h > 2) & (h < 200) & ~shapely.is_empty(g)
    if not ok.any(): return []
    g = shapely.make_valid(shapely.force_2d(g[ok])); h = h[ok]; tr = Transformer.from_crs(crs, 25832, always_xy=True); g = shapely.transform(g, lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1])))
    # ogni edificio prende l'altezza delle parti che lo coprono, pesate per superficie
    i, k = albero.query(g, predicate="intersects"); a = shapely.area(shapely.intersection(g[i], geo[k])); S = {}
    for u, e, m in zip(i, k, a):
        if m > .5: S.setdefault(e, []).append((h[u], m))
    out = []
    for e, l in S.items():
        l.sort(); H = np.array([v[0] for v in l]); A = np.array([v[1] for v in l]); cop = min(1, A.sum() / geo[e].area)
        if cop < .3: continue
        q = lambda p: round(float(H[min(len(H) - 1, np.searchsorted(np.cumsum(A), A.sum() * p))]), 1)
        out.append({"id": ids[e], "altezza_lidar_m": q(.9), "altezza_gronda_m": q(.25), "altezza_mediana_m": q(.5), "copertura": round(cop, 2), "presente": "si", "tetto": "", "fonte": "veneto_" + tipo})
    return out

# ----
def leggi(fonte, k, n, minuti):
    os.makedirs("lavoro", exist_ok=True); base = f"lavoro/superficie_{fonte}_{k:02d}"; t0 = time.time(); fatti = set(open(base + ".fatti.txt").read().split("\n")) if os.path.exists(base + ".fatti.txt") else set(); E = {}
    for r in REGIONI[fonte]: E.update({(r, *t): u for t, u in edifici(r, fonte in MIGLIORI).items() if u and (fonte not in DOVE or shapely.box(*DOVE[fonte]).intersects(shapely.box(*shapely.total_bounds(np.array(list(u.values()), dtype=object)))))}) if fonte != "costa" else None
    if fonte == "costa":
        tav = costa_elenco(); casa = {}
        for t in tav: casa.setdefault((math.floor(min(float(t["x1"]), float(t["x3"])) * 50 + 1e-6), math.floor(min(float(t["y1"]), float(t["y3"])) * 50 + 1e-6)), t)
        U = {}
        for r in REGIONI[fonte]:
            for u in edifici(r).values():
                for i, g in u.items():
                    c = g.centroid; t = casa.get((math.floor(c.x * 50), math.floor(c.y * 50)))
                    if t: U.setdefault(t["tavola"], {})[i] = g
        utili = sorted((t for t in casa.values() if t["tavola"] in U), key=lambda t: t["tavola"]); lavori = [utili[i:i + 20] for i in range(0, len(utili), 20)]; nome = lambda l: l[0]["tavola"]; fai = lambda l: costa_gruppo(l, U, f"/tmp/costa_{l[0]['tavola']}"); insieme = 2
        print(len(utili), "riquadri con edifici da misurare,", sum(map(len, U.values())), "edifici", flush=True)
    elif fonte == "veneto":
        ids, geo = [], []
        for u in E.values(): ids += list(u); geo += list(u.values())
        t = Transformer.from_crs(4326, 25832, always_xy=True); geo = shapely.make_valid(shapely.transform(np.array(geo, dtype=object), lambda c: np.column_stack(t.transform(c[:, 0], c[:, 1])))); albero = shapely.STRtree(geo); lavori = veneto_elenco(); nome = lambda l: f"{l[0]} {l[1]}"; fai = lambda l: veneto(l, albero, ids, geo); insieme = 2
        print(len(geo), "edifici da misurare,", len(lavori), "file", flush=True)
    else:
        lavori = sorted(E.items()); nome = lambda l: "-".join(map(str, l[0])); fai = lambda l: globals()[fonte](l[1]); insieme = INSIEME; print(len(lavori), "zone,", sum(len(u) for u in E.values()), "edifici da misurare", flush=True)
    lavori = [l for i, l in enumerate(lavori) if i % n == k and nome(l) not in fatti]; nuovo = not os.path.exists(base + ".csv"); tot = bene = male = 0
    def uno(l):
        if time.time() - t0 > minuti * 60: return l, None
        try: return l, fai(l)
        except Exception as e: return l, e
    with open(base + ".csv", "a", newline="") as f, open(base + ".fatti.txt", "a") as ff, ThreadPoolExecutor(insieme) as p:
        w = csv.DictWriter(f, CAMPI)
        if nuovo: w.writeheader()
        for j, (l, r) in enumerate(p.map(uno, lavori), 1):
            if r is None: continue
            if isinstance(r, Exception): male += 1; print("  ", nome(l), type(r).__name__, str(r)[:160], flush=True); continue
            w.writerows(r); ff.write(nome(l) + "\n"); f.flush(); ff.flush(); bene += 1; tot += len(r)
            if j % 50 == 0 or fonte == "costa": print(j, "di", len(lavori), "-", tot, "edifici", round(time.time() - t0), "s", flush=True)
    m = len(lavori) - bene; print(f"{fonte} {k}: {tot} edifici, {bene} zone fatte, {male} con errore, {m} ancora da fare")
    if os.environ.get("GITHUB_OUTPUT"): open(os.environ["GITHUB_OUTPUT"], "a").write(f"mancano={m}\n")

if __name__ == "__main__": leggi(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]) if len(sys.argv) > 5 else 300)
