"""Edifici italiani dal Digital Building Stock Model R2025 del JRC (DBSM), con altezza per edificio.

Fonte: EU Digital Building Stock Model R2025, Joint Research Centre (CC BY 4.0), file nazionale
dbsm-italy-R2025.gpkg (circa 26 milioni di edifici, proiezione EPSG:3035). Il DBSM riunisce impronte
catastali/EUBUCCO, OpenStreetMap e Microsoft Buildings e riporta per ogni edificio l'altezza stimata da Urban
Atlas o dal GHSL (raster, minimo circa 2,5 m), l'epoca di costruzione e l'uso stimati dai dati satellitari GHSL,
e i valori originali delle fonti (altezza e piani di OpenStreetMap, altezza EUBUCCO, altezza Microsoft).

Altezza usata per ogni edificio (la prima disponibile):
  1. altezza misurata dal LiDAR del Ministero (lidar.py): mediana del tetto
  2. altezza della cartografia regionale (EUBUCCO, rilievo aerofotogrammetrico)
  3. altezza misurata in OpenStreetMap (tag height)
  4. numero di piani in OpenStreetMap (tag building:levels) x 3 m
  5. altezza Microsoft Buildings (solo con confidenza oltre il 90%, come la riporta il DBSM)
  6. altezza stimata dal DBSM (Urban Atlas o GHSL)
La colonna fonte_altezza dice quale è stata usata.

Uso:
  python edifici.py prepara --gpkg dbsm-italy-R2025.gpkg --confini comuni.geojson --uscita lavoro
    legge il file a blocchi e scrive
      lavoro/regioni/<regione>.geojsons.gz   un edificio per riga (EPSG:4326), per i tasselli PMTiles
      dati/edifici_comuni.csv                statistiche per comune
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pyogrio.raw
import shapely
from pyproj import Transformer
from shapely import STRtree

BLOCCO = 400_000
REGIONI = {1: "piemonte", 2: "valle_d_aosta", 3: "lombardia", 4: "trentino_alto_adige", 5: "veneto",
           6: "friuli_venezia_giulia", 7: "liguria", 8: "emilia_romagna", 9: "toscana", 10: "umbria",
           11: "marche", 12: "lazio", 13: "abruzzo", 14: "molise", 15: "campania", 16: "puglia",
           17: "basilicata", 18: "calabria", 19: "sicilia", 20: "sardegna"}
# epoca di costruzione stimata dal GHSL (codici del DBSM)
EPOCHE = {0: "sconosciuta", 1: "prima_1980", 2: "1980_1990", 3: "1990_2000", 4: "2000_2010", 5: "2010_2020"}
USI = {0: "sconosciuto", 1: "residenziale", 2: "non_residenziale"}
ALTEZZA_PIANO = 3.0
CLASSI_ALTEZZA = np.arange(0, 201, 1.0)  # istogramma per mediana e 90° percentile per comune


def numero(serie: pd.Series, chiave: str) -> pd.Series:
    """Valore numerico di 'chiave: valore' nei campi di testo del DBSM (es. 'building: yes, levels: 4, ...')."""
    v = serie.str.extract(rf"(?:^|, ){chiave}: *([0-9]+(?:[.,][0-9]+)?)", expand=False)
    return pd.to_numeric(v.str.replace(",", ".", regex=False), errors="coerce")


def anno(serie: pd.Series, chiave: str) -> pd.Series:
    v = serie.str.extract(rf"(?:^|, ){chiave}: *[^,]*?\b(1[0-9]{{3}}|20[0-2][0-9])\b", expand=False)
    return pd.to_numeric(v, errors="coerce")


def leggi_lidar(cartella: str) -> dict | None:
    """Altezze misurate dal LiDAR del Ministero (lidar.py), ordinate per codice dell'edificio. Si tengono solo quelle
    affidabili: edificio presente al momento del rilievo, impronta coperta, e una casa piccola con parti molto più alte
    del resto si scarta (di solito è un albero che la copre)."""
    file = sorted(glob.glob(os.path.join(cartella, "lidar_parte_*.csv.gz")))
    if not file:
        return None
    parti = []
    for f in file:
        d = pd.read_csv(f, usecols=["id", "altezza_lidar_m", "altezza_gronda_m", "altezza_mediana_m", "copertura",
                                    "presente", "tetto"], dtype={"id": str, "presente": str, "tetto": str})
        ok = (d["presente"] == "si") & (d["copertura"] >= 0.6) & d["altezza_mediana_m"].between(2, 300)
        ok &= ~((d["altezza_lidar_m"] - d["altezza_gronda_m"] > 6) & (d["altezza_gronda_m"] < 6))
        d = d[ok]
        parti.append(pd.DataFrame({"k": pd.util.hash_array(d["id"].to_numpy(dtype=object)),
                                   "mediana": d["altezza_mediana_m"].astype("float32"),
                                   "gronda": d["altezza_gronda_m"].astype("float32"),
                                   "colmo": d["altezza_lidar_m"].astype("float32"),
                                   "falde": d["tetto"].eq("a falde")}))
    t = pd.concat(parti).drop_duplicates("k").sort_values("k")
    print(f"Altezze LiDAR: {len(t)} edifici da {len(file)} file", flush=True)
    return {c: t[c].to_numpy() for c in t.columns}


def cerca_lidar(lidar: dict | None, ids) -> pd.DataFrame:
    """Per ogni edificio mediana, gronda e colmo del tetto (NaN se non misurato) e se il tetto è a falde."""
    n = len(ids)
    if lidar is None:
        return pd.DataFrame({"mediana": np.full(n, np.nan), "gronda": np.nan, "colmo": np.nan, "falde": False})
    k = pd.util.hash_array(np.asarray(ids, dtype=object).astype(str).astype(object))
    i = np.minimum(np.searchsorted(lidar["k"], k), len(lidar["k"]) - 1)
    ok = lidar["k"][i] == k
    return pd.DataFrame({**{c: np.where(ok, lidar[c][i].astype("float64"), np.nan) for c in ("mediana", "gronda", "colmo")},
                         "falde": ok & lidar["falde"][i]})


def altezze(campi: dict, lidar: dict | None = None) -> pd.DataFrame:
    osm = pd.Series(campi["osm_data"], dtype="string").fillna("")
    eub = pd.Series(campi["eub_data"], dtype="string").fillna("")
    msb = pd.Series(campi["msb_data"], dtype="string").fillna("")
    h_osm = numero(osm, "height").where(lambda x: x.between(2, 400))
    piani_osm = numero(osm, "levels").where(lambda x: x.between(1, 100)).round()
    h_eub = numero(eub, "height").where(lambda x: x.between(2, 400))
    h_msb = numero(msb, "height").where(lambda x: x.between(2, 400))
    h_dbsm = pd.Series(campi["height"], dtype="float64")
    mis = cerca_lidar(lidar, campi["unique_id"])
    scelte = [("lidar", mis["mediana"]), ("catasto", h_eub), ("osm_altezza", h_osm), ("osm_piani", piani_osm * ALTEZZA_PIANO),
              ("microsoft", h_msb), ("dbsm_stima", h_dbsm)]
    altezza = pd.Series(np.nan, index=osm.index)
    fonte = pd.Series("", index=osm.index, dtype="object")
    for nome, valori in scelte:
        usa = altezza.isna() & valori.notna()
        altezza[usa] = valori[usa]
        fonte[usa] = nome
    # con il tetto a falde i piani si contano fino alla gronda
    piani = piani_osm.fillna((altezza.where(~mis["falde"], mis["gronda"]) / ALTEZZA_PIANO).round().clip(lower=1))
    anno_costr = anno(eub, "age").fillna(anno(osm, "date"))
    return pd.DataFrame({"altezza": altezza.round(1), "fonte_altezza": fonte, "piani": piani,
                         "gronda": mis["gronda"].round(1), "colmo": mis["colmo"].round(1), "falde": mis["falde"],
                         "anno_costruzione": anno_costr})


def tabella_e_chiave(gpkg: str) -> tuple[str, str, int, int]:
    con = sqlite3.connect(f"file:{gpkg}?mode=ro", uri=True)
    t = con.execute("select table_name from gpkg_contents where data_type='features'").fetchone()[0]
    pk = next(r[1] for r in con.execute(f'pragma table_info("{t}")') if r[5])
    a, b = con.execute(f'select min("{pk}"), max("{pk}") from "{t}"').fetchone()
    con.close()
    return t, pk, a, b


def prepara(args) -> int:
    t0 = time.time()
    tabella, pk, primo, ultimo = tabella_e_chiave(args.gpkg)
    print(f"Tabella {tabella}, chiave {pk} da {primo} a {ultimo}", flush=True)
    with open(args.confini, encoding="utf-8") as f:
        confini = json.load(f)["features"]
    codici = np.array([c["properties"]["PRO_COM_T"] for c in confini])
    nomi = {c["properties"]["PRO_COM_T"]: c["properties"]["COMUNE"] for c in confini}
    regione_di = {c["properties"]["PRO_COM_T"]: REGIONI[int(c["properties"]["COD_REG"])] for c in confini}
    poligoni = shapely.make_valid(np.array([shapely.geometry.shape(c["geometry"]) for c in confini]))
    albero = STRtree(poligoni)
    lidar = leggi_lidar(args.lidar) if args.lidar else None
    verso_wgs84 = Transformer.from_crs(3035, 4326, always_xy=True)

    os.makedirs(os.path.join(args.uscita, "regioni"), exist_ok=True)
    file_reg = {r: gzip.open(os.path.join(args.uscita, "regioni", f"{r}.geojsons.gz"), "wt", compresslevel=3,
                             encoding="utf-8") for r in REGIONI.values()}
    file_reg["fuori_comuni"] = gzip.open(os.path.join(args.uscita, "regioni", "fuori_comuni.geojsons.gz"), "wt",
                                         compresslevel=3, encoding="utf-8")
    somme = []                                   # aggregati per comune, un DataFrame per blocco
    isto = defaultdict(lambda: np.zeros(len(CLASSI_ALTEZZA), dtype=np.int64))
    totale, fonti = 0, defaultdict(int)

    for inizio in range(primo, ultimo + 1, BLOCCO):
        meta, _, geom, campi_l = pyogrio.raw.read(args.gpkg, layer=tabella,
                                                  where=f'"{pk}" >= {inizio} AND "{pk}" < {inizio + BLOCCO}')
        if geom is None or len(geom) == 0:
            continue
        campi = dict(zip(meta["fields"], campi_l))
        g = shapely.from_wkb(geom)
        centri = shapely.centroid(g)
        cx, cy = verso_wgs84.transform(shapely.get_x(centri), shapely.get_y(centri))
        punti = shapely.points(cx, cy)
        # comune che contiene il baricentro; per i pochi casi fuori dai confini semplificati, il più vicino
        coppie = albero.query(punti, predicate="within")
        comune = np.full(len(g), "", dtype=object)
        comune[coppie[0]] = codici[coppie[1]]
        mancanti = np.flatnonzero(comune == "")
        if len(mancanti):
            vicini = albero.query_nearest(punti[mancanti], max_distance=0.01, all_matches=False)
            comune[mancanti[vicini[0]]] = codici[vicini[1]]
        g4326 = shapely.transform(g, lambda xy: np.column_stack(verso_wgs84.transform(xy[:, 0], xy[:, 1])))
        g4326 = shapely.set_precision(g4326, 1e-7, mode="pointwise")  # solo arrotondamento, senza ricostruire la topologia
        a = altezze(campi, lidar)
        d = pd.DataFrame({
            "id": campi["unique_id"], "comune": comune,
            "superficie": pd.Series(campi["area"], dtype="float64").round(1),
            "superficie_piani": pd.Series(campi["floor_area_m2"], dtype="float64"),
            "epoca": pd.Series(campi["epoch"]).fillna(0).astype(int),
            "uso": pd.Series(campi["use"]).fillna(0).astype(int),
            "fv_mwh": pd.Series(campi["rooftop_pv_potential_MWh_per_y"], dtype="float64"),
        })
        d = pd.concat([d, a], axis=1)
        # superficie lorda dei piani con l'altezza scelta (il DBSM la stima con la sua: impronta x altezza / 3)
        d["superficie_piani"] = (d["superficie"] * d["piani"]).round(1)

        # tasselli: un edificio per riga
        testo_geom = shapely.to_geojson(g4326)
        regione = pd.Series(comune).map(regione_di).fillna("fuori_comuni").to_numpy()
        prop = pd.DataFrame({"id": d["id"], "comune": d["comune"], "altezza": d["altezza"],
                             "piani": d["piani"].round().astype("Int64"), "fonte_altezza": d["fonte_altezza"],
                             "epoca": d["epoca"].map(EPOCHE).fillna("sconosciuta"),
                             "uso": d["uso"].map(USI).fillna("sconosciuto"),
                             "anno_costruzione": d["anno_costruzione"].astype("Int64")})
        # solo dove c'è il rilievo: gronda e colmo del tetto, e se è a falde
        prop["gronda"], prop["colmo"] = d["gronda"], d["colmo"]
        prop["tetto"] = np.where(d["gronda"].isna(), None, np.where(d["falde"], "falde", "piano"))
        righe_prop = [r.replace(',"gronda":null,"colmo":null,"tetto":null', "")
                      for r in prop.to_json(orient="records", lines=True, force_ascii=False).splitlines()]
        per_regione = defaultdict(list)
        for i, (pr, ge) in enumerate(zip(righe_prop, testo_geom)):
            per_regione[regione[i]].append('{"type":"Feature","properties":' + pr + ',"geometry":' + ge + "}\n")
        for r, linee in per_regione.items():
            file_reg[r].write("".join(linee))

        # statistiche per comune
        d = d[d["comune"] != ""]
        d["misurata"] = d["fonte_altezza"].isin(["lidar", "catasto", "osm_altezza", "osm_piani", "microsoft"])
        d["altezza_x_sup"] = d["altezza"] * d["superficie"]
        d["sup_con_altezza"] = d["superficie"].where(d["altezza"].notna(), 0)
        agg = d.groupby("comune").agg(edifici=("id", "size"), superficie_impronta_m2=("superficie", "sum"),
                                      superficie_piani_m2=("superficie_piani", "sum"),
                                      somma_altezze=("altezza", "sum"), con_altezza=("altezza", "count"), somma_altezza_x_sup=("altezza_x_sup", "sum"),
                                      sup_con_altezza=("sup_con_altezza", "sum"),
                                      somma_piani=("piani", "sum"), con_piani=("piani", "count"), altezza_misurata=("misurata", "sum"),
                                      fv_potenziale_mwh_anno=("fv_mwh", "sum"))
        for codice, nome in EPOCHE.items():
            agg[f"epoca_{nome}"] = (d["epoca"] == codice).groupby(d["comune"]).sum()
        for codice, nome in USI.items():
            agg[f"uso_{nome}"] = (d["uso"] == codice).groupby(d["comune"]).sum()
        somme.append(agg)
        con_h = d[d["altezza"].notna()]  # pochi edifici senza alcuna altezza
        classe = np.clip(np.floor(con_h["altezza"].to_numpy()), 0, len(CLASSI_ALTEZZA) - 1).astype(int)
        for c, k in zip(con_h["comune"].to_numpy(), classe):
            isto[c][k] += 1
        for f_, n in d["fonte_altezza"].value_counts().items():
            fonti[f_] += int(n)
        totale += len(g)
        print(f"  fino a {inizio + BLOCCO:>10}: {totale:>10} edifici ({time.time() - t0:.0f} s)", flush=True)

    for f in file_reg.values():
        f.close()
    tot = pd.concat(somme).groupby(level=0).sum()
    righe = []
    for codice, r in tot.sort_index().iterrows():
        h = isto[codice]
        cum = np.cumsum(h)
        mediana = float(np.searchsorted(cum, cum[-1] * 0.5) + 0.5) if cum[-1] else ""
        p90 = float(np.searchsorted(cum, cum[-1] * 0.9) + 0.5) if cum[-1] else ""
        n = r["edifici"]
        riga = {"codice_istat": codice, "comune": nomi.get(codice, ""), "edifici": int(n),
                "superficie_impronta_m2": round(r["superficie_impronta_m2"]),
                "superficie_piani_m2": round(r["superficie_piani_m2"]),
                "altezza_media_m": round(r["somma_altezze"] / r["con_altezza"], 1) if r["con_altezza"] else "",
                "altezza_media_ponderata_m": round(r["somma_altezza_x_sup"] / r["sup_con_altezza"], 1)
                if r["sup_con_altezza"] else "",
                "altezza_mediana_m": mediana, "altezza_p90_m": p90,
                "piani_medi": round(r["somma_piani"] / r["con_piani"], 1) if r["con_piani"] else "",
                "quota_altezza_misurata": round(r["altezza_misurata"] / n * 100, 1),
                "fv_potenziale_mwh_anno": round(r["fv_potenziale_mwh_anno"])}
        for nome in USI.values():
            riga[f"quota_uso_{nome}"] = round(r[f"uso_{nome}"] / n * 100, 1)
        for nome in EPOCHE.values():
            riga[f"quota_epoca_{nome}"] = round(r[f"epoca_{nome}"] / n * 100, 1)
        righe.append(riga)
    os.makedirs("dati", exist_ok=True)
    pd.DataFrame(righe).to_csv(os.path.join("dati", "edifici_comuni.csv"), index=False)
    with open(os.path.join("dati", "stato.json"), "w") as f:
        json.dump({"fonte": "DBSM R2025 (JRC)", "edifici": totale, "comuni": len(righe),
                   "fonti_altezza": dict(fonti), "aggiornato": time.strftime("%Y-%m-%d")}, f, indent=1)
    print(f"Totale {totale} edifici in {len(righe)} comuni; fonti dell'altezza: {dict(fonti)}; "
          f"{time.time() - t0:.0f} s")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="comando", required=True)
    q = sub.add_parser("prepara")
    q.add_argument("--gpkg", required=True)
    q.add_argument("--confini", required=True)
    q.add_argument("--uscita", default="lavoro")
    q.add_argument("--lidar", default="", help="cartella con i lidar_parte_*.csv.gz della release edifici-lidar")
    args = p.parse_args()
    return prepara(args)


if __name__ == "__main__":
    sys.exit(main())
