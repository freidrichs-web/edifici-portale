# edifici-portale

Edifici italiani con forma, altezza ed esposizione al sole, per la visualizzazione 3D e il calcolo della luce naturale di ogni facciata e di ogni piano.

## Esposizione e soleggiamento (`esposizione.py`)

Per ogni facciata di un edificio (lato del poligono) e per ogni piano calcola, nel giorno tipo di ogni mese e ogni 10 minuti:

- la **posizione del sole** (algoritmo NOAA, con rifrazione atmosferica);
- se il sole è **sopra l'orizzonte del terreno** in quella direzione. Il profilo dell'orizzonte si calcola dal modello del terreno fino a 30 km, tenendo conto della curvatura terrestre, così montagne e colline lontane fanno ombra;
- se il sole **batte sulla facciata**, cioè se sta davanti e non dietro;
- se è **coperto da edifici vicini**, compresi altri corpi dello stesso edificio (prismi con quota della base e altezza).

Il risultato sono le ore di sole diretto a cielo sereno per facciata, piano, mese e ora. Moltiplicate per la frazione di cielo sereno di quel mese e di quell'ora (dati climatici ERA5 di `clima-portale`), danno le ore di sole medie reali.

Prove su casi costruiti a mano: `python test/test_esposizione.py`. Per esempio, a Roma una facciata sud isolata riceve 9,5 ore di sole a gennaio; con un palazzo di 12 m a 10 m di distanza il piano terra ne riceve 1, il 4° piano 9. In un paese di valle alpina con una cresta di 1.400 m a 3 km verso sud, il sole non arriva da dicembre a gennaio.

## Edifici e altezze (`edifici.py`)

Tutti gli edifici italiani (circa 26 milioni) dall'EU Digital Building Stock Model R2025 del JRC, che riunisce impronte catastali, OpenStreetMap e Microsoft Buildings. Per ogni edificio l'altezza è la prima disponibile tra:

1. altezza della cartografia regionale (database topografici raccolti da EUBUCCO, rilievo aerofotogrammetrico);
2. altezza misurata in OpenStreetMap (`height`);
3. numero di piani in OpenStreetMap × 3 m;
4. altezza Microsoft Buildings (solo con confidenza oltre il 90%);
5. altezza stimata dal DBSM da Urban Atlas o dal GHSL (dati satellitari, minimo circa 2,5 m).

La colonna `fonte_altezza` dice quale è stata usata (`catasto`, `osm_altezza`, `osm_piani`, `microsoft`, `dbsm_stima`). Epoca di costruzione (prima del 1980, 1980-1990, …, 2010-2020) e uso (residenziale / non residenziale) sono le stime satellitari del DBSM; `anno_costruzione` è riportato quando la fonte catastale o OpenStreetMap lo indicano.

| File | Contenuto |
|---|---|
| `dati/edifici_comuni.csv` | Per comune: numero di edifici, superficie delle impronte e dei piani (m²), altezza media, media ponderata per superficie, mediana e 90° percentile, piani medi, quota di edifici con altezza misurata, quote per uso ed epoca, potenziale fotovoltaico dei tetti (MWh/anno, stima del DBSM) |
| `dati/stato.json` | Numero di edifici e conteggio per fonte dell'altezza |
| Release `edifici-pmtiles` | Un file PMTiles per regione (strato `edifici`, zoom 13-15) con forma, `altezza`, `piani`, `fonte_altezza`, `epoca`, `uso`, `anno_costruzione` e codice Istat del comune, da usare con MapLibre (`fill-extrusion-height` = `altezza`) |

Il comune è quello che contiene il baricentro dell'edificio (confini Istat).

Workflow `edifici.yml`, avvio manuale (la fonte si aggiorna circa una volta l'anno). Il file nazionale è di 25 GB e il server del JRC concede circa 0,5 MB/s per connessione: il workflow lo scarica a pezzi da 1 GB in parallelo, lo ricompone, lo elabora e costruisce i tasselli per regione.

Fonte: EU Digital Building Stock Model R2025, Joint Research Centre (CC BY 4.0); OpenStreetMap (ODbL).

## Altezze misurate (`lidar.py`, `altezze.py`)

I rilievi LiDAR a 1 m del Ministero dell'Ambiente (PST, 2008-2014, CC BY 4.0) misurano circa 9,7 milioni di edifici. `lidar.py` li legge (release `edifici-lidar`), `altezze.py` e il workflow `altezze.yml` li uniscono alle tessere della release `edifici-pmtiles`: ogni edificio misurato ha in più `mediana`, `gronda` e `colmo` (metri sul terreno) e `tetto` (`piano` o `falde`). `altezza` resta quella delle fonti qui sopra: si usa `mediana` se c'è, altrimenti `altezza`.

### Altre fonti (`superfici.py`, workflow `superfici.yml`)

Dove più rilievi coprono lo stesso edificio vince il migliore, nell'ordine di `altezze.py`; `fonte_misura` dice quale è stato usato.

| Fonte | Rilievo | Licenza |
|---|---|---|
| Comune di Firenze | LiDAR 2023: pronto in `superfici.py`, ma il sito del Comune rifiuta le connessioni e per ora non si legge | CC BY 4.0 |
| Comune di Genova | LiDAR 2018, 0,5 m in città e 1 m nel resto | da indicare come fonte |
| Provincia di Trento | LiDAR 2014-2018, modello dei soli edifici a 0,5 m | CC BY 4.0 |
| Provincia di Bolzano | superficie e terreno a 0,5 m (letti a 1 m) | CC0 |
| Città metropolitana di Venezia | superficie e terreno 2014 | da indicare come fonte |
| Ministero dell'Ambiente, 1 m | LiDAR 2008-2014 (`lidar.py`) | CC BY 4.0 |
| Regione Toscana | superficie 2021 a 1 m da foto aeree | CC BY 4.0 |
| Regione Veneto | altezza delle unità volumetriche dei database topografici; altrove quota di gronda della carta tecnica 1:5000 | IODL 2.0 |
| Ministero dell'Ambiente, 2 m | LiDAR 2008-2012 della costa, 13 regioni | CC BY 4.0 |

## Case del catasto (`case.py`)

Prende le sagome dei fabbricati lette in `catasto-portale` (release `fabbricati-<REGIONE>`), le riporta al loro posto (il catasto è spostato anche di decine di metri, foglio per foglio) confrontandole con il LiDAR e con gli edifici europei e regionali, e dà a ogni casa la sua altezza. Gli edifici che il catasto non ha restano.

## LiDAR della Regione Sardegna (`lidar_sardegna.py`)

Il rilievo del Ministero copre circa un quinto degli edifici sardi. I rilievi a 1 m della Regione (centri urbani 2013, fascia costiera 2008) coprono quasi tutte le città, con una superficie già ripulita dagli alberi. La release `lidar-sardegna` (`sardegna_lidar.zip`) contiene, riquadro per riquadro, l'altezza degli edifici sul terreno a 1 m e la quota del terreno a 5 m: l'altezza si può così calcolare su qualunque sagoma. Workflow `lidar-sardegna.yml`, avvio manuale.

Fonte: Regione Autonoma della Sardegna, Sardegna Geoportale (CC BY 4.0).

## In preparazione

- Facciate generate in base a numero di piani, epoca di costruzione e uso.
