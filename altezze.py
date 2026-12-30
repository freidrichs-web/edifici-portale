"""Aggiunge alle tessere degli edifici le altezze misurate dal LiDAR del Ministero (lidar.py).

  python altezze.py lidar_scaricati/ misure.csv     dai lidar_parte_*.csv.gz della release edifici-lidar alla tabella da unire alle tessere
  tile-join -f -pk -c misure.csv -o nuove.pmtiles vecchie.pmtiles

Ogni edificio misurato riceve: mediana, gronda e colmo (metri sul terreno) e tetto ("piano" o "falde"). altezza, piani e fonte_altezza restano quelli di edifici.py:
chi disegna usa mediana se c'è, altrimenti altezza.
Si tengono solo le misure affidabili: edificio presente al momento del rilievo e impronta coperta. Una casa bassa con parti molto più alte del resto si scarta: di solito è un albero che la copre.
"""
import glob, sys
import pandas as pd

def misure(cartella):
    for f in sorted(glob.glob(f"{cartella}/lidar_parte_*.csv.gz")):
        d = pd.read_csv(f, usecols=["id", "altezza_lidar_m", "altezza_gronda_m", "altezza_mediana_m", "copertura", "presente", "tetto"], dtype={"id": str, "presente": str, "tetto": str})
        d = d.rename(columns={"altezza_mediana_m": "mediana", "altezza_gronda_m": "gronda", "altezza_lidar_m": "colmo"})
        ok = (d.presente == "si") & (d.copertura >= .6) & d.mediana.between(2, 300) & ~((d.colmo - d.gronda > 6) & (d.gronda < 6))
        d = d[ok]; d["tetto"] = d.tetto.map({"a falde": "falde", "piano": "piano"}).fillna(""); yield d[["id", "mediana", "gronda", "colmo", "tetto"]]

if __name__ == "__main__":
    d = pd.concat(misure(sys.argv[1])).drop_duplicates("id"); assert len(d), "nessuna misura"
    d.to_csv(sys.argv[2], index=False); print(len(d), "edifici misurati")
