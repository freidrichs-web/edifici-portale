"""Altezze degli edifici dal LiDAR del Piano Straordinario di Telerilevamento Ambientale (PST) del Ministero
dell'Ambiente e della Sicurezza Energetica (MASE), rilievi 2008-2014 a 1 m (alcuni a 0,5 m), licenza CC BY 4.0.

I file si ottengono dal portale https://sim.mase.gov.it/pst/ (download banca dati PST): si chiede un insieme
di riquadri ("tavole" di 0,01 x 0,01 gradi del grigliato 1x1), il server prepara i file e ne restituisce i link.

Per ogni edificio del DBSM nell'area dei rilievi: altezza sul terreno (nDSM = DSM primo impulso - DTM) calcolata
sui pixel interni all'impronta (ristretta di 0,6 m per escludere i bordi):
  altezza_lidar_m       90° percentile dell'nDSM (colmo/parte più alta del tetto, esclusi camini e antenne isolati)
  altezza_gronda_m      25° percentile (parte più bassa della copertura, vicina alla gronda nei tetti a falde)
  altezza_mediana_m     mediana
  quota_terreno_m       quota media del terreno sotto l'edificio (DTM, m s.l.m.)
  copertura             quota dell'impronta coperta da pixel validi
  presente              si se oltre metà dei pixel è più alta di 2 m sul terreno; no se l'edificio non c'era
                        ancora al momento del rilievo (o è stato demolito/ricostruito): in quel caso l'altezza
                        LiDAR non si usa
  data_rilievo, risoluzione_m

Uso:
  python lidar.py prova                  scarica DSM e DTM di un riquadro di Roma e ne mostra il contenuto
  python lidar.py elenco                 elenco dei riquadri con rilievo -> lavoro/tavole_pst.csv
  python lidar.py piano --parti N        divide i blocchi di 0,1 gradi in N parti -> lavoro/parti.json
  python lidar.py parte K                elabora la parte K -> lavoro/lidar_parte_K.csv.gz
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import numpy as np
import requests
import urllib3

PORTALE = "https://sim.mase.gov.it"
DOWNLOAD = f"{PORTALE}/core/api/esri/api/v1/downloads"
GRIGLIA = ("https://gis.platform.sim.mase.gov.it/portalgis/rest/services/Hosted/Grigliato_lidar/"
           "FeatureServer/2/query")
PRODOTTI = {"dsm": "dsm_first_1x1", "dtm": "dtm_1x1"}

s = requests.Session()
s.headers["User-Agent"] = "edifici-portale (GitHub Actions)"
# ripete le richieste interrotte dal server (connessione chiusa, 5xx)
s.mount("https://", requests.adapters.HTTPAdapter(max_retries=urllib3.util.Retry(
    total=8, backoff_factor=5, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=None)))


def elenco(uscita="lavoro/tavole_pst.csv") -> list[dict]:
    """Tutti i riquadri del grigliato 1x1 con un rilievo (campo pst valorizzato)."""
    righe, offset = [], 0
    campi = "fid,tavola,regione,contratto,data,pst,risoluzion,x1,y1,x3,y3"
    while True:
        r = s.get(GRIGLIA, params={"where": "pst <> ' '", "outFields": campi, "returnGeometry": "false",
                                   "orderByFields": "fid", "resultOffset": offset, "resultRecordCount": 2000,
                                   "f": "json"}, timeout=120)
        j = r.json()
        f = [x["attributes"] for x in j.get("features", [])]
        righe += f
        if not j.get("exceededTransferLimit") and len(f) < 2000:
            break
        offset += len(f)
    os.makedirs(os.path.dirname(uscita), exist_ok=True)
    with open(uscita, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campi.split(","))
        w.writeheader()
        w.writerows(righe)
    print(f"{len(righe)} riquadri con rilievo LiDAR -> {uscita}")
    return righe


def richiedi(prodotto: str, tavole: list[dict]) -> str | None:
    """Chiede al portale i file di un prodotto per un gruppo di riquadri; restituisce l'id della sessione."""
    corpo = {"canale": "PST2", "prodotto": "LIDAR_2014", "layer": PRODOTTI[prodotto],
             "tileList": [{"fid": str(t["fid"]), "tavola": t["tavola"], "regione": t["regione"],
                           "contratto": str(t["contratto"])} for t in tavole],
             "metadataList": []}
    for tentativo in range(5):
        try:
            r = s.post(DOWNLOAD, json=corpo, timeout=120)
            j = r.json()
            if j.get("reason") == "OK" and j.get("idSessione"):
                return j["idSessione"]
            print(f"  richiesta {prodotto}: {r.status_code} {str(j)[:300]}")
        except (requests.RequestException, ValueError) as e:
            print(f"  richiesta {prodotto}: {e}")
        time.sleep(20 * (tentativo + 1))
    return None


def attendi(sessione: str, massimo=1800) -> list[str]:
    """Attende che i file della sessione siano pronti; restituisce i link (riportati sul dominio pubblico)."""
    inizio = time.time()
    while time.time() - inizio < massimo:
        try:
            j = s.get(f"{DOWNLOAD}/{sessione}", timeout=60).json()
        except (requests.RequestException, ValueError):
            j = {}
        if j.get("status") == "ready":
            return [f"{DOWNLOAD}{urlparse(u).path.split('/api/v1/downloads', 1)[1]}" for u in j.get("urls", [])]
        if j.get("status") == "error":
            print(f"  sessione {sessione}: errore {j.get('reason')}")
            return []
        time.sleep(10)
    print(f"  sessione {sessione}: non pronta dopo {massimo} s")
    return []


def scarica(url: str, cartella: str, tentativi: int = 6) -> str | None:
    """Scarica un file del portale. Se la connessione si interrompe a metà (succede con i file grandi),
    riprende dal punto in cui si era fermata con una richiesta Range invece di ricominciare da capo."""
    os.makedirs(cartella, exist_ok=True)
    percorso, atteso, scritti = None, None, 0
    for tentativo in range(tentativi):
        intest = {"Range": f"bytes={scritti}-"} if scritti else {}
        try:
            with s.get(url, stream=True, timeout=(30, 600), headers=intest) as r:
                if r.status_code not in (200, 206):
                    print(f"  {url}: HTTP {r.status_code}")
                    if r.status_code in (404, 410):
                        return None
                    raise requests.ConnectionError(f"HTTP {r.status_code}")
                if percorso is None:
                    cd = r.headers.get("content-disposition", "")
                    nome = cd.split("filename=")[-1].strip('"; ') if "filename=" in cd else url.rsplit("/", 1)[-1]
                    percorso = os.path.join(cartella, nome)
                if r.status_code == 200:  # il server non accetta Range (o primo tentativo): si riparte da zero
                    scritti = 0
                    atteso = int(r.headers["content-length"]) if r.headers.get("content-length") else None
                elif atteso is None and "/" in r.headers.get("content-range", ""):
                    totale = r.headers["content-range"].rsplit("/", 1)[1]
                    atteso = int(totale) if totale.isdigit() else None
                with open(percorso, "ab" if scritti else "wb") as f:
                    for parte in r.iter_content(1 << 20):
                        f.write(parte)
                        scritti += len(parte)
            if atteso is None or scritti >= atteso:
                break
            raise requests.exceptions.ChunkedEncodingError(f"{scritti} di {atteso} byte")
        except (requests.exceptions.ChunkedEncodingError, requests.ConnectionError, requests.Timeout) as e:
            if tentativo == tentativi - 1:
                raise
            print(f"  download interrotto ({scritti} byte): {str(e)[:120]}; riprendo", flush=True)
            time.sleep(15 * (tentativo + 1))
    s.post(url.rsplit("/file/", 1)[0] + "/ack", timeout=30)
    return percorso


def prova() -> int:
    roma = {"fid": 207862, "tavola": "D41881247_0101", "regione": "Lazio", "contratto": "140"}
    for prodotto in PRODOTTI:
        t0 = time.time()
        sid = richiedi(prodotto, [roma])
        print(f"{prodotto}: sessione {sid}")
        for u in attendi(sid) if sid else []:
            p = scarica(u, f"prova/{prodotto}")
            print(f"  {p}: {os.path.getsize(p) / 1e6:.1f} MB in {time.time() - t0:.0f} s")
    return 0


DBSM = ("/vsicurl/https://jeodpp.jrc.ec.europa.eu/ftp/public/JRC-OpenData/DBSM/DBSM_Europe_R2025/per-country/"
        "dbsm-italy-R2025.gpkg")
LOTTO = 25          # riquadri per richiesta al portale
PARALLELE = int(os.environ.get("PARALLELE", "1"))  # richieste contemporanee per macchina
RESTRINGI = 0.6     # m: si escludono i pixel sul bordo dell'impronta
MIN_ALTEZZA = 2.0   # m sul terreno: sotto, il pixel non è edificio


def blocchi(tavole: list[dict]) -> dict[str, list[dict]]:
    """Riquadri raggruppati in blocchi di 0,1 x 0,1 gradi."""
    out = defaultdict(list)
    unici = {}
    for t in tavole:  # una tavola può comparire in più rilievi: si tiene il più recente
        d = re.sub(r"\D", "", (t.get("data") or "").split("-")[-1])[:6]
        chiave_d = (d[:2] if d else "00") + d[2:]
        if t["tavola"] not in unici or chiave_d > unici[t["tavola"]][0]:
            unici[t["tavola"]] = (chiave_d, t)
    for _, t in unici.values():
        x, y = float(t["x1"]), float(t["y3"])
        out[f"{math.floor(x * 10 + 1e-6)}_{math.floor(y * 10 + 1e-6)}"].append(t)
    return out


def piano(n_parti: int) -> int:
    tavole = list(csv.DictReader(open("lavoro/tavole_pst.csv", encoding="utf-8")))
    b = blocchi(tavole)
    # parti con un numero simile di riquadri
    parti = [[] for _ in range(n_parti)]
    pesi = [0] * n_parti
    for chiave, tt in sorted(b.items(), key=lambda kv: -len(kv[1])):
        i = pesi.index(min(pesi))
        parti[i].append(chiave)
        pesi[i] += len(tt)
    with open("lavoro/parti.json", "w") as f:
        json.dump(parti, f)
    print(f"{len(tavole)} riquadri in {len(b)} blocchi, {n_parti} parti da circa {max(pesi)} riquadri")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"parti={json.dumps(list(range(n_parti)))}\n")
    return 0


IMPRONTE = os.environ.get("IMPRONTE", "")  # file locale con le impronte della parte (FlatGeobuf, EPSG:3035)


def impronte(x0, y0, x1, y1):
    """Edifici del DBSM nel rettangolo (gradi): id, geometria in EPSG:3035 (dal file locale IMPRONTE)."""
    import pyogrio.raw
    import shapely
    from pyproj import Transformer
    a = Transformer.from_crs(4326, 3035, always_xy=True)
    xs, ys = a.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    meta, _, geom, campi = pyogrio.raw.read(IMPRONTE, columns=["unique_id"],
                                            bbox=(min(xs), min(ys), max(xs), max(ys)))
    if geom is None or len(geom) == 0:
        return [], []
    ids, primo = np.unique(np.asarray(campi[0], dtype=object).astype(str), return_index=True)  # senza doppioni
    return list(ids), shapely.from_wkb(np.asarray(geom, dtype=object)[primo])


def estrai_impronte(gpkg: str) -> int:
    """Dal file DBSM locale, un FlatGeobuf di impronte per ogni parte (solo i blocchi con rilievo LiDAR)."""
    import pyogrio
    import pyogrio.raw
    from pyproj import Transformer
    parti = json.load(open("lavoro/parti.json"))
    a = Transformer.from_crs(4326, 3035, always_xy=True)
    info = pyogrio.read_info(gpkg)
    os.makedirs("lavoro/impronte", exist_ok=True)
    t0 = time.time()
    for k, chiavi in enumerate(parti):
        uscita = f"lavoro/impronte/impronte_{k:03d}.fgb"
        if os.path.exists(uscita):
            os.remove(uscita)
        n = 0
        for chiave in chiavi:
            bx, by = (int(v) / 10 for v in chiave.split("_"))
            xs, ys = a.transform([bx, bx + 0.1, bx, bx + 0.1], [by, by, by + 0.1, by + 0.1])
            meta, _, geom, campi = pyogrio.raw.read(gpkg, columns=["unique_id"],
                                                    bbox=(min(xs) - 200, min(ys) - 200, max(xs) + 200, max(ys) + 200))
            if geom is None or len(geom) == 0:
                continue
            pyogrio.raw.write(uscita, geom, campi, ["unique_id"], driver="FlatGeobuf", crs="EPSG:3035",
                              geometry_type="MultiPolygon" if "Multi" in str(meta.get("geometry_type")) else
                              meta.get("geometry_type") or "Polygon", append=os.path.exists(uscita),
                              promote_to_multi=False)
            n += len(geom)
        print(f"  parte {k}: {n} impronte ({time.time() - t0:.0f} s)", flush=True)
    return 0


# terreno: il DTM LiDAR del blocco (0,1 x 0,1 gradi) ridotto a 5e-5 gradi (~5 m), per i tasselli del terreno 3D
PASSO_TERRENO = 5e-5
LATO_TERRENO = int(round(0.1 / PASSO_TERRENO))  # 2000 pixel


def terreno_nel_mosaico(mosaico, bx, by, dtm, limiti):
    """Media 5x5 del DTM di un riquadro (1000x1000 pixel da 1e-5 gradi) nel mosaico del blocco."""
    if dtm.shape[0] % 5 or dtm.shape[1] % 5:
        return
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # celle tutte vuote
        ridotto = np.nanmean(dtm.reshape(dtm.shape[0] // 5, 5, dtm.shape[1] // 5, 5), axis=(1, 3))
    col = int(round((limiti[0] - bx) / PASSO_TERRENO))
    riga = int(round((by + 0.1 - limiti[3]) / PASSO_TERRENO))
    h, w = ridotto.shape
    if 0 <= riga and riga + h <= LATO_TERRENO and 0 <= col and col + w <= LATO_TERRENO:
        mosaico[riga:riga + h, col:col + w] = ridotto


def salva_terreno(mosaico, bx, by, chiave):
    if not np.isfinite(mosaico).any():
        return
    import rasterio
    from rasterio.transform import from_origin
    os.makedirs("lavoro/terreno", exist_ok=True)
    with rasterio.open(f"lavoro/terreno/terreno_{chiave}.tif", "w", driver="GTiff", height=LATO_TERRENO,
                       width=LATO_TERRENO, count=1, dtype="float32", crs="EPSG:4326", nodata=np.nan,
                       transform=from_origin(bx, by + 0.1, PASSO_TERRENO, PASSO_TERRENO),
                       compress="deflate", predictor=3, tiled=True) as d:
        d.write(np.round(mosaico, 2), 1)


def tetto(pendenze, esposizioni):
    """Forma del tetto dalle pendenze del DSM dentro l'impronta: piano o a falde, pendenza tipica, esposizione
    prevalente delle falde (gradi da nord in senso orario) e quota di tetto rivolta a sud (utile per il solare)."""
    p = pendenze[np.isfinite(pendenze)]
    if len(p) < 4:
        return {"tetto": "", "pendenza_tetto_gradi": "", "esposizione_tetto_gradi": "", "quota_tetto_sud": ""}
    mediana = float(np.median(p))
    falde = p >= 10
    e = esposizioni[np.isfinite(pendenze)][falde]
    if len(e) >= 4:
        r = np.radians(e)
        sn, cs = np.sin(r).mean(), np.cos(r).mean()
        # esposizione solo se le falde guardano per lo più da una parte (tetti a una falda o asimmetrici);
        # per i tetti a due falde uguali la direzione media non ha senso
        media = (math.degrees(math.atan2(sn, cs)) + 360) % 360 if math.hypot(sn, cs) >= 0.5 else ""
        sud = float(((e >= 135) & (e <= 225)).mean())
    else:
        media, sud = "", ""
    return {"tetto": "piano" if mediana < 8 and falde.mean() < 0.3 else "a falde",
            "pendenza_tetto_gradi": round(float(np.median(p[falde])) if falde.any() else mediana, 0),
            "esposizione_tetto_gradi": round(media) % 360 if media != "" else "",
            "quota_tetto_sud": round(sud, 2) if sud != "" else ""}


def statistiche(valori_ndsm, valori_dtm, attesi, pendenze=None, esposizioni=None):
    v = valori_ndsm[np.isfinite(valori_ndsm)]
    if len(v) == 0:
        return None
    alto = float((v > MIN_ALTEZZA).mean())
    forma = tetto(pendenze, esposizioni) if pendenze is not None else {}
    return {**forma, "altezza_lidar_m": round(float(np.percentile(v, 90)), 1),
            "altezza_gronda_m": round(float(np.percentile(v, 25)), 1),
            "altezza_mediana_m": round(float(np.median(v)), 1),
            "quota_terreno_m": round(float(np.nanmean(valori_dtm)), 1),
            "copertura": round(min(1.0, len(v) / max(attesi, 1)), 2),
            "presente": "si" if alto >= 0.5 else "no"}


# riquadri saltati perché il file del portale non si apre, per blocco (scritti in lidar_parte_K.illeggibili.txt)
ILLEGGIBILI: dict[str, list[str]] = {}


def descrivi_file(percorso: str) -> str:
    """Dimensione e primi byte di un file, per capire cosa ha consegnato il portale al posto del GeoTIFF."""
    try:
        with open(percorso, "rb") as f:
            testa = f.read(16)
        return f"{os.path.getsize(percorso)} byte, inizio {testa!r}"
    except OSError as e:
        return f"non apribile ({e})"


def leggi_raster(percorso: str, tavola: dict):
    """(valori float32 con NaN, trasformazione, forma, limiti) di un DSM/DTM del portale.

    Prima con rasterio (GeoTIFF normale). Se GDAL non lo apre, si riconosce il formato dai primi byte e si
    converte: TIFF con compressioni o strutture che GDAL non gestisce (letto con tifffile + imagecodecs),
    griglia ASCII ESRI, zip annidato. La georeferenziazione, se il file non la porta, viene dai vertici del
    riquadro nel grigliato del portale (x1, y1 in alto a sinistra, x3, y3 in basso a destra, EPSG:4326)."""
    import rasterio
    from rasterio.transform import from_bounds
    try:
        with rasterio.open(percorso) as a:
            valori = a.read(1, masked=True).astype("float32").filled(np.nan)
            if a.crs is not None and not a.transform.is_identity:
                return valori, a.transform, a.shape, a.bounds
        # aperto da GDAL ma senza georeferenziazione: si usano i vertici del riquadro
        valori[valori < -1000] = np.nan
        x1, y1, x3, y3 = (float(tavola[c]) for c in ("x1", "y1", "x3", "y3"))
        print(f"  {os.path.basename(percorso)}: senza georeferenziazione, uso i vertici del riquadro", flush=True)
        return (valori, from_bounds(x1, y3, x3, y1, valori.shape[1], valori.shape[0]), valori.shape,
                rasterio.coords.BoundingBox(x1, y3, x3, y1))
    except rasterio.errors.RasterioError as errore_gdal:
        with open(percorso, "rb") as fh:
            testa = fh.read(64)
        valori, nodata = None, None
        if testa[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
            import tifffile
            with tifffile.TiffFile(percorso) as tf:
                pagina = tf.pages[0]
                valori = pagina.asarray()
                nd = pagina.tags.get("GDAL_NODATA")
                nodata = float(str(nd.value).strip("\x00 ")) if nd else None
        elif testa.lstrip().lower().startswith(b"ncols"):
            righe = open(percorso, encoding="ascii", errors="replace").read().split("\n")
            intest = {}
            for r in righe[:6]:
                parti = r.split()
                if len(parti) == 2 and parti[0].isalpha():
                    intest[parti[0].lower()] = float(parti[1])
            valori = np.loadtxt(righe[len(intest):], dtype="float32", ndmin=2)
            nodata = intest.get("nodata_value")
        elif testa[:2] == b"PK":
            with zipfile.ZipFile(percorso) as zz:
                interni = [n for n in zz.namelist() if n.lower().endswith((".tif", ".tiff", ".asc"))]
                if interni:
                    estratto = zz.extract(interni[0], percorso + "_zip")
                    return leggi_raster(estratto, tavola)
        if valori is None:
            raise RuntimeError(f"formato non riconosciuto ({descrivi_file(percorso)}): {errore_gdal}")
        valori = np.asarray(valori, dtype="float32")
        if valori.ndim == 3:
            valori = valori[..., 0] if valori.shape[-1] < valori.shape[0] else valori[0]
        if nodata is not None:
            valori[valori == nodata] = np.nan
        valori[valori < -1000] = np.nan  # valori di "nessun dato" tipici (-9999, -32767, -3.4e38)
        x1, y1, x3, y3 = (float(tavola[c]) for c in ("x1", "y1", "x3", "y3"))
        trasf = from_bounds(x1, y3, x3, y1, valori.shape[1], valori.shape[0])
        print(f"  {os.path.basename(percorso)}: convertito da {testa[:4]!r} ({valori.shape[1]}x{valori.shape[0]})",
              flush=True)
        return valori, trasf, valori.shape, rasterio.coords.BoundingBox(x1, y3, x3, y1)


def elabora_blocco(chiave: str, tavole: list[dict], cartella: str):
    import rasterio
    import shapely
    from pyproj import Transformer
    from rasterio.features import rasterize
    bx, by = (int(v) / 10 for v in chiave.split("_"))
    ids, geoms = impronte(bx, by, bx + 0.1, by + 0.1)
    if not ids:
        return []
    verso4326 = Transformer.from_crs(3035, 4326, always_xy=True)
    centri = shapely.centroid(geoms)
    cx, cy = verso4326.transform(shapely.get_x(centri), shapely.get_y(centri))
    dentro = (np.asarray(cx) >= bx) & (np.asarray(cx) < bx + 0.1) & (np.asarray(cy) >= by) & (np.asarray(cy) < by + 0.1)
    ids = [i for i, d in zip(ids, dentro) if d]
    geoms = geoms[dentro]
    if not ids:
        return []
    ridotte = shapely.buffer(geoms, -RESTRINGI)
    ridotte = np.where(shapely.is_empty(ridotte), geoms, ridotte)  # edifici piccoli: impronta intera
    g4326 = shapely.transform(ridotte, lambda xy: np.column_stack(verso4326.transform(xy[:, 0], xy[:, 1])))
    aree = shapely.area(ridotte)
    albero = shapely.STRtree(g4326)
    # solo i riquadri che contengono edifici
    utili = [t for t in tavole if len(albero.query(shapely.box(float(t["x1"]), float(t["y3"]),
                                                               float(t["x3"]), float(t["y1"]))))]
    if not utili:
        return []
    file = {}  # tavola -> {dsm: percorso, dtm: percorso}

    def lotto(lavoro):
        prodotto, gruppo = lavoro
        trovati = []
        sid = richiedi(prodotto, gruppo)
        urls = attendi(sid) if sid else []
        if not urls:  # il blocco non va segnato come fatto: si riprova alla prossima esecuzione
            raise RuntimeError(f"portale: nessun file per {prodotto} ({len(gruppo)} riquadri)")
        for u in urls:
            z = scarica(u, os.path.join(cartella, prodotto))
            if not z:
                continue
            with zipfile.ZipFile(z) as zz:
                for n in zz.namelist():
                    if n.lower().endswith((".tif", ".tiff")):
                        zz.extract(n, os.path.join(cartella, prodotto))
                        tav = re.search(r"([A-D]\d{8}_\d{4})", n)
                        if tav:
                            trovati.append((tav.group(1), prodotto, os.path.join(cartella, prodotto, n)))
            os.remove(z)
        return trovati

    lavori = [(prodotto, utili[i:i + LOTTO]) for i in range(0, len(utili), LOTTO) for prodotto in PRODOTTI]
    # più richieste in parallelo: il portale prepara e serve ogni lotto lentamente (~0,7 MB/s)
    with ThreadPoolExecutor(PARALLELE) as ex:
        for trovati in ex.map(lotto, lavori):
            for tav, prodotto, percorso in trovati:
                file.setdefault(tav, {})[prodotto] = percorso
    illeggibili = ILLEGGIBILI.setdefault(chiave, [])
    pixel = defaultdict(list)
    pixel_dtm = defaultdict(list)
    pixel_pend, pixel_espo = defaultdict(list), defaultdict(list)
    mosaico = np.full((LATO_TERRENO, LATO_TERRENO), np.nan, dtype="float32")
    risoluzione, data_k = {}, {}
    for t in utili:
        f = file.get(t["tavola"], {})
        if "dsm" not in f or "dtm" not in f:
            continue
        try:
            dsm, trasf, forma, limiti = leggi_raster(f["dsm"], t)
            dtm = leggi_raster(f["dtm"], t)[0]
        except Exception as e:  # noqa: BLE001
            # file consegnato dal portale ma non leggibile (succede con alcuni DSM del Friuli Venezia Giulia):
            # si salta il riquadro, gli edifici che ci stanno restano con l'altezza della fonte europea
            illeggibili.append(f"{t['regione']} {t['tavola']}: {descrivi_file(f['dsm'])} / {descrivi_file(f['dtm'])}")
            print(f"  riquadro {t['tavola']} ({t['regione']}) non leggibile, saltato: {e}", flush=True)
            for p in f.values():
                if os.path.exists(p):
                    os.remove(p)
            continue
        if dsm.shape != dtm.shape:
            continue
        px_m2 = abs(trasf.a) * 111320 * math.cos(math.radians(float(t["y3"]))) * abs(trasf.e) * 110574
        terreno_nel_mosaico(mosaico, bx, by, dtm, limiti)
        idx = albero.query(shapely.box(*limiti))
        if len(idx) == 0:
            continue
        etichette = rasterize(((g4326[k], int(k) + 1) for k in idx), out_shape=forma, transform=trasf,
                              fill=0, dtype="int32", all_touched=False)
        sel = etichette > 0
        if not sel.any():
            continue
        lab = etichette[sel] - 1
        # pendenza ed esposizione della superficie (tetti) dal DSM, con il passo reale dei pixel in metri
        dx = abs(trasf.a) * 111320 * math.cos(math.radians(float(t["y3"])))
        dy = abs(trasf.e) * 110574
        gy, gx = np.gradient(dsm, dy, dx)  # gy positivo verso sud (righe crescenti)
        pend = np.degrees(np.arctan(np.hypot(gx, gy)))
        espo = (np.degrees(np.arctan2(-gx, gy)) + 360) % 360  # direzione verso cui scende la falda
        nd = (dsm - dtm)[sel]
        tr = dtm[sel]
        pe, es = pend[sel], espo[sel]
        ordine = np.argsort(lab, kind="stable")
        lab, nd, tr, pe, es = lab[ordine], nd[ordine], tr[ordine], pe[ordine], es[ordine]
        confini = np.flatnonzero(np.diff(lab)) + 1
        for pezzo_l, pezzo_n, pezzo_t, pezzo_p, pezzo_e in zip(np.split(lab, confini), np.split(nd, confini),
                                                                  np.split(tr, confini), np.split(pe, confini),
                                                                  np.split(es, confini)):
            k = int(pezzo_l[0])
            pixel[k].append(pezzo_n)
            pixel_dtm[k].append(pezzo_t)
            pixel_pend[k].append(pezzo_p)
            pixel_espo[k].append(pezzo_e)
            risoluzione[k] = round(math.sqrt(px_m2), 2)
            data_k[k] = t["data"]
        for p in f.values():
            if os.path.exists(p):
                os.remove(p)
    salva_terreno(mosaico, bx, by, chiave)
    righe = []
    for k, parti in pixel.items():
        attesi = aree[k] / (risoluzione[k] ** 2)
        st = statistiche(np.concatenate(parti), np.concatenate(pixel_dtm[k]), attesi,
                         np.concatenate(pixel_pend[k]), np.concatenate(pixel_espo[k]))
        if st is None:
            continue
        righe.append({"id": ids[k], **st, "risoluzione_m": risoluzione[k],
                      "data_rilievo": data_k.get(k, "")})
    return righe


def parte(k: int) -> int:
    """Elabora i blocchi della parte k. Scrive un blocco alla volta (righe e blocco fatto), così un'interruzione
    non perde il lavoro; riprende da dove era arrivata un'esecuzione precedente (file scaricati dalla release)."""
    parti = json.load(open("lavoro/parti.json"))
    tavole = list(csv.DictReader(open("lavoro/tavole_pst.csv", encoding="utf-8")))
    b = blocchi(tavole)
    uscita = f"lavoro/lidar_parte_{k:03d}.csv"
    fatti_p = f"lavoro/lidar_parte_{k:03d}.blocchi.txt"
    campi = ["id", "altezza_lidar_m", "altezza_gronda_m", "altezza_mediana_m", "quota_terreno_m", "copertura",
             "presente", "tetto", "pendenza_tetto_gradi", "esposizione_tetto_gradi", "quota_tetto_sud",
             "risoluzione_m", "data_rilievo", "blocco"]
    fatti = set(open(fatti_p).read().split()) if os.path.exists(fatti_p) else set()
    # blocchi elaborati con successo che non danno edifici (es. tutti i riquadri illeggibili o edifici fuori dal
    # rilievo): non vanno rifatti a ogni esecuzione
    vuoti_p = f"lavoro/lidar_parte_{k:03d}.vuoti.txt"
    vuoti = set(open(vuoti_p).read().split()) if os.path.exists(vuoti_p) else set()
    illeggibili_p = f"lavoro/lidar_parte_{k:03d}.illeggibili.txt"
    if os.path.exists(uscita):
        with open(uscita, encoding="utf-8") as f:
            con_righe = {r.get("blocco") for r in csv.DictReader(f)}
        # blocchi segnati come fatti senza edifici ma con impronte: il portale non aveva risposto (versione
        # precedente dello script), si rifanno una volta
        sospetti = [c for c in fatti if c not in con_righe and c not in vuoti]
        da_rifare = set()
        for c in sospetti:
            bx, by = (int(v) / 10 for v in c.split("_"))
            if IMPRONTE and impronte(bx, by, bx + 0.1, by + 0.1)[0]:
                da_rifare.add(c)
        if da_rifare:
            print(f"{len(da_rifare)} blocchi da rifare (senza risultati ma con edifici)")
            fatti -= da_rifare
            with open(fatti_p, "w") as ff:
                ff.write("".join(c + "\n" for c in sorted(fatti)))
    if os.path.exists(uscita):  # tiene solo le righe dei blocchi completati
        with open(uscita, encoding="utf-8") as f:
            vecchie = [r for r in csv.DictReader(f) if r.get("blocco") in fatti]
    else:
        vecchie = []
    with open(uscita, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campi)
        w.writeheader()
        w.writerows(vecchie)
    da_fare = [c for c in parti[k] if c not in fatti]
    print(f"Parte {k}: {len(parti[k])} blocchi, già fatti {len(fatti)}, da fare {len(da_fare)}")
    t0 = time.time()
    n = 0
    for i, chiave in enumerate(da_fare):
        if time.time() - t0 > float(os.environ.get("MAX_SECONDI", "15000")):
            print(f"Tempo finito: {i} blocchi su {len(da_fare)} (i restanti alla prossima esecuzione)")
            break
        try:
            righe = elabora_blocco(chiave, b[chiave], "/tmp/lidar")
        except Exception as e:  # noqa: BLE001 - un blocco con errori non ferma la parte; si riprova la volta dopo
            print(f"  blocco {chiave}: ERRORE {type(e).__name__}: {e}", flush=True)
            continue
        with open(uscita, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=campi)
            for r in righe:
                w.writerow({**r, "blocco": chiave})
        with open(fatti_p, "a") as ff:
            ff.write(chiave + "\n")
        if not righe:
            with open(vuoti_p, "a") as ff:
                ff.write(chiave + "\n")
        if ILLEGGIBILI.get(chiave):
            with open(illeggibili_p, "a", encoding="utf-8") as ff:
                ff.write("".join(f"{chiave} {x}\n" for x in ILLEGGIBILI[chiave]))
        n += len(righe)
        print(f"  blocco {chiave}: {len(b[chiave])} riquadri, {len(righe)} edifici ({time.time() - t0:.0f} s)",
              flush=True)
    print(f"Parte {k}: {n} edifici nuovi in {time.time() - t0:.0f} s")
    return 0


def portale_attivo() -> int:
    """Una richiesta di prova (un riquadro di Roma): se il portale non risponde, l'esecuzione si rimanda."""
    roma = {"fid": 207862, "tavola": "D41881247_0101", "regione": "Lazio", "contratto": "140"}
    corpo = {"canale": "PST2", "prodotto": "LIDAR_2014", "layer": PRODOTTI["dtm"],
             "tileList": [{k: str(v) for k, v in roma.items()}], "metadataList": []}
    try:
        r = requests.post(DOWNLOAD, json=corpo, timeout=120, headers={"User-Agent": s.headers["User-Agent"]})
        ok = r.status_code < 300 and r.json().get("reason") == "OK"
        print(f"Portale PST: HTTP {r.status_code} {r.text[:200]}")
    except (requests.RequestException, ValueError) as e:
        ok = False
        print(f"Portale PST: {e}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"portale={'ok' if ok else 'ko'}\n")
    return 0


if __name__ == "__main__":
    comando = sys.argv[1] if len(sys.argv) > 1 else "prova"
    if comando == "portale":
        sys.exit(portale_attivo())
    if comando == "piano":
        sys.exit(piano(int(sys.argv[sys.argv.index("--parti") + 1]) if "--parti" in sys.argv else 60))
    if comando == "impronte":
        sys.exit(estrai_impronte(sys.argv[2]))
    if comando == "parte":
        sys.exit(parte(int(sys.argv[2])))
    sys.exit({"prova": prova, "elenco": lambda: (elenco(), 0)[1]}[comando]())
