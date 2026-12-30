"""Altezza degli edifici sul terreno in Sardegna, dai rilievi LiDAR a 1 m della Regione (Sardegna Geoportale, licenza CC BY 4.0). Coprono i centri urbani (2013) e la fascia costiera (2008), dove il rilievo del Ministero (lidar.py) manca quasi del tutto.

La Regione pubblica una superficie con i soli edifici, già ripulita dagli alberi: meno il terreno, dà l'altezza di ogni metro quadrato di tetto.
Qui si tiene quella mappa di altezze e non un numero per edificio, così l'altezza si calcola su qualunque sagoma (anche su quelle del catasto, più precise di quelle europee).

  python lidar_sardegna.py leggi [minuti]     scarica i riquadri che mancano e scrive lavoro/sardegna/altezze_<riquadro>.tif e terreno_<riquadro>.tif
  python lidar_sardegna.py impacchetta        lavoro/sardegna_lidar.zip con tutti i riquadri e l'elenco (elenco.csv)

altezze_*.tif   decimetri sul terreno, 1 m, 0 dove non c'è un edificio più alto di 1,5 m, 65535 dove il rilievo manca (EPSG:32632)
terreno_*.tif   quota del terreno in decimetri sul mare, 5 m, -32768 dove manca
Dove due rilievi si sovrappongono vale quello più nuovo: in elenco.csv i riquadri sono in ordine, prima il 2008 poi il 2013.
"""
import csv, io, json, os, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, rasterio, rasterio.warp, requests
from rasterio.transform import from_origin

WFS = "https://webgis.regione.sardegna.it/geoserver/dbu/ows?service=WFS&version=2.0.0&request=GetFeature&srsName=EPSG:4326&outputFormat=application/json&typeNames="
RILIEVI = [("2008", "dbu:QU2k_fasciacostiera2008_DTM_DSM1m", "nomemappa", "dsm_buildi"), ("2013", "dbu:QU2k_DTM_DSM1m_centri_urbani_2013", "mappa", "dsm_build")]
ALGHERO = "https://webgis.regione.sardegna.it/scaricocartografiaETL/modelliDigitali/Alghero_2008_DTM_DSM/"
CARTELLA = "lavoro/sardegna"; INSIEME = 4; MINIMO = 1.5
s = requests.Session(); s.headers["User-Agent"] = "edifici-portale (github.com/freidrichs-web/edifici-portale)"

def riquadri():
    # Alghero ha un rilievo a parte: superficie a 1 m con anche gli alberi, terreno a 5 m. Sta per primo, così dove c'è altro vale l'altro
    out = [{"riquadro": "2008_alghero", "anno": "2008", "dtm": ALGHERO + "DTM5m_alghero.zip", "dsm": ALGHERO + "DSM1m_alghero.zip", "ovest": 8.24850234, "sud": 40.53497549, "est": 8.36840645, "nord": 40.65154723}]
    for anno, strato, nome, edifici in RILIEVI:
        for t in range(6):
            try: d = s.get(WFS + strato, timeout=180); d.raise_for_status(); d = d.json(); break
            except Exception as e:
                if t == 5: raise
                print("elenco", anno, e); time.sleep(15 * (t + 1))
        for f in d["features"]:
            p = f["properties"]; b = [v for a in f["geometry"]["coordinates"] for r in (a if f["geometry"]["type"] == "MultiPolygon" else [a]) for v in r]
            out.append({"riquadro": f"{anno}_{p[nome]}", "anno": anno, "dtm": p["dtm"], "dsm": p[edifici], "ovest": min(v[0] for v in b), "sud": min(v[1] for v in b), "est": max(v[0] for v in b), "nord": max(v[1] for v in b)})
    return out

def griglia(url):
    for t in range(6):
        try:
            r = s.get(url, timeout=180)
            if r.status_code == 404: return None
            r.raise_for_status(); z = zipfile.ZipFile(io.BytesIO(r.content)); n = next(n for n in z.namelist() if n.lower().endswith((".grd", ".asc"))); testo = z.read(n); break
        except Exception as e:
            if t == 5: raise
            time.sleep(10 * (t + 1))
    q = {}; i = 0
    while len(q) < 6:
        j = testo.index(b"\n", i); a, b = testo[i:j].split(); q[a.decode().lower()] = float(b); i = j + 1
    v = np.array(testo[i:].split(), dtype="float32").reshape(int(q["nrows"]), int(q["ncols"])); v[(v == q["nodata_value"]) | (v < -500)] = np.nan
    c = q["cellsize"]; o = "center" in " ".join(q)
    # il punto dato è il centro della prima casella (o il suo angolo): serve l'angolo nord-ovest
    x = q["xllcenter"] - c / 2 if o else q["xllcorner"]; y = (q["yllcenter"] - c / 2 if o else q["yllcorner"]) + c * v.shape[0]
    return v, x, y, c

def scrivi(f, v, x, y, c, vuoto):
    with rasterio.open(f + ".tmp", "w", driver="GTiff", height=v.shape[0], width=v.shape[1], count=1, dtype=v.dtype, crs="EPSG:32632", nodata=vuoto, transform=from_origin(x, y, c, c), compress="deflate", predictor=2, zlevel=9, tiled=True) as d: d.write(v, 1)
    os.replace(f + ".tmp", f)

def alghero(r):
    import tempfile
    from rasterio.warp import reproject, Resampling
    with tempfile.TemporaryDirectory() as t:
        for n in ("dsm", "dtm"):
            f = f"{t}/{n}.zip"; open(f, "wb").write(s.get(r[n], timeout=600).content); zipfile.ZipFile(f).extractall(f"{t}/{n}")
        g = lambda n: rasterio.open(next(f"{t}/{n}/{x}" for x in os.listdir(f"{t}/{n}") if x.lower().endswith(".img")))
        with g("dsm") as a, g("dtm") as b:
            w, sud, e, no = [int(v) for v in rasterio.warp.transform_bounds(a.crs or "EPSG:3003", "EPSG:32632", *a.bounds)]; w -= w % 5; no -= no % 5; H, W = (no - sud) // 5 * 5, (e - w) // 5 * 5; q = []
            for d in (a, b):
                v = np.full((H, W), np.nan, "float32"); reproject(rasterio.band(d, 1), v, src_crs=d.crs or "EPSG:3003", src_nodata=d.nodata, dst_transform=from_origin(w, no, 1, 1), dst_crs="EPSG:32632", dst_nodata=np.nan, resampling=Resampling.bilinear); v[(v < -50) | (v > 2000)] = np.nan; q.append(v)
    return (q[1], w, no, 1), (q[0], w, no, 1)

def uno(r):
    a, b = alghero(r) if r["riquadro"] == "2008_alghero" else (griglia(r["dtm"]), griglia(r["dsm"]))
    if a is None or b is None: return "manca"
    t, x, y, c = a; e, x2, y2, c2 = b
    if t.shape != e.shape or abs(x - x2) > .01 or abs(y - y2) > .01 or c != 1 or c2 != 1:
        # i due file a volte non hanno gli stessi bordi: si tiene la parte in comune
        if c != 1 or c2 != 1: return f"casella da {c} e {c2} m"
        w = max(x, x2); n = min(y, y2); est = min(x + t.shape[1], x2 + e.shape[1]); sud = max(y - t.shape[0], y2 - e.shape[0])
        if est - w < 10 or n - sud < 10: return "i due file non si toccano"
        g = lambda v, x, y: v[round(y - n):round(y - n) + int(n - sud), round(w - x):round(w - x) + int(est - w)]
        t, e, x, y = g(t, x, y), g(e, x2, y2), w, n
    h = e - t; v = np.where(np.isfinite(h), np.where(h >= MINIMO, np.clip(np.nan_to_num(h) * 10, 0, 6000), 0), 65535).round().astype("uint16")
    R, C = t.shape[0] // 5 * 5, t.shape[1] // 5 * 5; q = t[:R, :C].reshape(R // 5, 5, C // 5, 5); ok = np.isfinite(q); m = ok.sum((1, 3)); somma = np.where(ok, q, 0).sum((1, 3))
    scrivi(f"{CARTELLA}/terreno_{r['riquadro']}.tif", np.where(m > 0, somma / np.maximum(m, 1) * 10, -32768).round().astype("int16"), x, y, 5, -32768)
    scrivi(f"{CARTELLA}/altezze_{r['riquadro']}.tif", v, x, y, 1, 65535); return "fatto"

def leggi(minuti):
    os.makedirs(CARTELLA, exist_ok=True); R = riquadri(); json.dump(R, open(f"{CARTELLA}/riquadri.json", "w")); t0 = time.time(); l = [r for r in R if not os.path.exists(f"{CARTELLA}/altezze_{r['riquadro']}.tif")]; esiti = {}
    print(len(R), "riquadri,", len(l), "da leggere", flush=True)
    def f(r):
        if time.time() - t0 > minuti * 60: return r, "tempo finito"
        try: return r, uno(r)
        except Exception as e: return r, f"{type(e).__name__} {str(e)[:80]}"
    with ThreadPoolExecutor(INSIEME) as p:
        for i, (r, e) in enumerate(p.map(f, l), 1):
            esiti[e] = esiti.get(e, 0) + 1
            if e not in ("fatto", "tempo finito"): print(" ", r["riquadro"], e)
            if i % 100 == 0: print(i, "su", len(l), round(time.time() - t0), "s", flush=True)
    print(esiti)

def impacchetta():
    R = [r for r in json.load(open(f"{CARTELLA}/riquadri.json")) if os.path.exists(f"{CARTELLA}/altezze_{r['riquadro']}.tif")]
    with zipfile.ZipFile("lavoro/sardegna_lidar.zip", "w", zipfile.ZIP_STORED) as z:
        t = io.StringIO(); w = csv.DictWriter(t, ["riquadro", "anno", "ovest", "sud", "est", "nord"], extrasaction="ignore"); w.writeheader(); w.writerows(R); z.writestr("elenco.csv", t.getvalue())
        for r in R:
            for n in ("altezze", "terreno"): z.write(f"{CARTELLA}/{n}_{r['riquadro']}.tif", f"{n}_{r['riquadro']}.tif")
    print(len(R), "riquadri,", os.path.getsize("lavoro/sardegna_lidar.zip") // 10**6, "MB")

if __name__ == "__main__":
    if sys.argv[1] == "leggi": leggi(float(sys.argv[2]) if len(sys.argv) > 2 else 1e9)
    else: impacchetta()
