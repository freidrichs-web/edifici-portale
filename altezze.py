"""Aggiunge alle tessere degli edifici le altezze misurate: LiDAR del Ministero (lidar.py) e fonti regionali e comunali (superfici.py).

  python altezze.py lidar_scaricati/ misure.csv     dai lidar_parte_*.csv.gz e superficie_*.csv.gz della release edifici-lidar alla tabella da unire alle tessere
  tile-join -f -pk -c misure.csv -o nuove.pmtiles vecchie.pmtiles

Ogni edificio misurato riceve: mediana, gronda e colmo (metri sul terreno) e tetto ("piano" o "falde"), e fonte_misura. altezza, piani e fonte_altezza restano quelli di edifici.py:
chi disegna usa mediana se c'è, altrimenti altezza.
Si tengono solo le misure affidabili: edificio presente al momento del rilievo e impronta coperta. Una casa bassa con parti molto più alte del resto si scarta: di solito è un albero che la copre.
"""
import glob, sys
import pandas as pd

# dal rilievo migliore al peggiore: se un edificio ne ha più d'uno vale il primo. Prima i LiDAR più recenti e fitti, poi il Ministero a 1 m, poi foto aeree, 2 m e cartografia
ORDINE = ["firenze", "genova", "trento", "bolzano", "venezia", "ministero", "toscana", "veneto_lotto", "costa", "veneto_foglio"]
C = ["id", "altezza_lidar_m", "altezza_gronda_m", "altezza_mediana_m", "copertura", "presente", "tetto"]

def misure(cartella):
    for f in sorted(glob.glob(f"{cartella}/lidar_parte_*.csv.gz") + glob.glob(f"{cartella}/superficie_*.csv.gz")):
        d = pd.read_csv(f, usecols=lambda c: c in C + ["fonte"], dtype={"id": str, "presente": str, "tetto": str, "fonte": str})
        if "fonte" not in d: d["fonte"] = "ministero"
        d = d.rename(columns={"altezza_mediana_m": "mediana", "altezza_gronda_m": "gronda", "altezza_lidar_m": "colmo", "fonte": "fonte_misura"})
        ok = (d.presente == "si") & ((d.copertura >= .6) | d.fonte_misura.str.startswith("veneto")) & d.mediana.between(2, 300) & ~((d.colmo - d.gronda > 6) & (d.gronda < 6))
        ok &= ~((d.fonte_misura == "veneto_foglio") & (d.mediana > 25))  # nella carta tecnica le altezze così sono quasi sempre quote sbagliate
        d = d[ok]; d["tetto"] = d.tetto.map({"a falde": "falde", "piano": "piano"}).fillna(""); yield d[["id", "mediana", "gronda", "colmo", "tetto", "fonte_misura", "copertura"]]

if __name__ == "__main__":
    d = pd.concat(misure(sys.argv[1])); assert len(d), "nessuna misura"
    d["o"] = d.fonte_misura.map({n: i for i, n in enumerate(ORDINE)}); d = d.sort_values(["o", "copertura"], ascending=[True, False], kind="stable").drop_duplicates("id"); print(d.fonte_misura.value_counts().to_string())
    d[["id", "mediana", "gronda", "colmo", "tetto", "fonte_misura"]].to_csv(sys.argv[2], index=False); print(len(d), "edifici misurati")
