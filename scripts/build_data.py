"""Fabrique les petits jeux de données livrés avec l'appli.

Sources (téléchargées une fois, pas commitées : 90 Mo de tuiles SRTM, non merci) :
  * SRTM 1-arc-second tiles, AWS Terrain Tiles (skadi):
    https://s3.amazonaws.com/elevation-tiles-prod/skadi/<N18>/<N18W073>.hgt.gz
  * Country borders, datasets/geo-countries (Natural Earth derived):
    https://raw.githubusercontent.com/datasets/geo-countries/master/data/countries.geojson
  * Towns and populations, GeoNames dump for Haiti:
    https://download.geonames.org/export/dump/HT.zip

Utilisation : python scripts/build_data.py <dossier_brut>
"""
import csv, gzip, json, os, sys
import numpy as np
from matplotlib.path import Path

LAT0, LAT1, LON0, LON1, STEP = 18.0, 20.1, -74.5, -71.6, 0.01
N_ARC = 3601  # échantillons par tuile SRTM1 de 1° (3600 + 1 pour la bordure partagée)


def load_tile(raw, lat, lon):
    name = f"N{lat:02d}W{-lon:03d}"
    fn = os.path.join(raw, "srtm", name + ".hgt.gz")
    if not os.path.exists(fn):
        return None
    a = np.frombuffer(gzip.open(fn).read(), dtype=">i2").reshape(N_ARC, N_ARC).astype(np.float32)
    a[a < -1000] = np.nan  # les trous de la mission SRTM (-32768)
    return a


def main(raw):
    lats = np.round(np.arange(LAT0 + STEP / 2, LAT1, STEP), 4)
    lons = np.round(np.arange(LON0 + STEP / 2, LON1, STEP), 4)
    ny, nx = len(lats), len(lons)
    zmean = np.zeros((ny, nx), np.float32)
    zmax = np.zeros((ny, nx), np.float32)
    half = STEP / 2
    tiles = {}
    for i, la in enumerate(lats):
        for j, lo in enumerate(lons):
            tl, tn = int(np.floor(la)), int(np.floor(lo))
            key = (tl, tn)
            if key not in tiles:
                tiles[key] = load_tile(raw, tl, tn)
            t = tiles[key]
            if t is None:
                continue
            # les lignes vont du nord au sud : la ligne 0 correspond à la latitude tl+1
            r0 = int(round((tl + 1 - (la + half)) * (N_ARC - 1)))
            r1 = int(round((tl + 1 - (la - half)) * (N_ARC - 1)))
            c0 = int(round((lo - half - tn) * (N_ARC - 1)))
            c1 = int(round((lo + half - tn) * (N_ARC - 1)))
            blk = t[max(r0, 0):r1 + 1, max(c0, 0):c1 + 1]
            if blk.size and np.isfinite(blk).any():
                zmean[i, j] = np.nanmean(blk)
                zmax[i, j] = np.nanmax(blk)
    zmean = np.clip(zmean, 0, None)
    zmax = np.clip(zmax, 0, None)

    gj = json.load(open(os.path.join(raw, "countries.geojson")))
    feat = next(f for f in gj["features"] if f["properties"].get("ISO3166-1-Alpha-3") == "HTI" or f["properties"].get("name") == "Haiti")
    g = feat["geometry"]
    polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    LON, LAT = np.meshgrid(lons, lats)
    pts = np.c_[LON.ravel(), LAT.ravel()]
    haiti = np.zeros(pts.shape[0], bool)
    for poly in polys:
        haiti |= Path(np.asarray(poly[0])).contains_points(pts)
    haiti = haiti.reshape(ny, nx)
    land = (zmax > 0) | haiti

    towns = []
    for r in csv.reader(open(os.path.join(raw, "HT.txt"), encoding="utf-8"), delimiter="\t"):
        if r[6] == "P" and int(r[14] or 0) > 0:
            towns.append({"name": r[1], "lat": float(r[4]), "lon": float(r[5]), "pop": int(r[14])})
    towns.sort(key=lambda t: -t["pop"])

    os.makedirs("data", exist_ok=True)
    np.savez_compressed("data/haiti_grid.npz", lats=lats, lons=lons,
                        zmean=zmean.astype(np.int16), zmax=zmax.astype(np.int16),
                        haiti=haiti, land=land)
    json.dump(towns, open("data/towns.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"grid {ny}x{nx}, Haiti cells {haiti.sum()}, max elev {zmax[haiti].max():.0f} m, towns {len(towns)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "raw")
