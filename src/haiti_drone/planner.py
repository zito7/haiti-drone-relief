"""Le trajet le moins gourmand en batterie au-dessus du relief d'Haïti, vent compris.

Le pays devient une grille de cellules d'~1 km. Chaque cellule est reliée à 16 voisines : les 8
d'à côté plus les 8 « sauts de cavalier », comme aux échecs. Avec seulement 8 voisines, les
trajets en escalier rallongent de ~8 % ; avec 16, on reste à ~3 % de la ligne droite.

Chaque lien coûte l'énergie qu'il faut pour le voler :

    E = P(vitesse air, masse, rho) * L / v_sol   +   m g max(0, montée) / eta

Le drone vole ``clearance`` mètres au-dessus du point SRTM le plus haut de chaque cellule, la
vitesse sol sort du triangle des vents, et les descentes ne rendent rien (pas de freinage
régénératif dans ce monde-là). Dijkstra donne l'aller le moins cher (chargé) depuis le hub vers
toutes les cellules, et un second Dijkstra sur le graphe inversé donne le retour (à vide).
Une localité est desservie si ``E_aller + E_retour + E_sol <= batterie utilisable``.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .physics import Drone, G, air_density, ground_speed, wind_vector

def _find_data() -> Path:
    here = Path(__file__).resolve()
    for cand in (here.parents[2] / "data", here.parents[1] / "data", Path.cwd() / "data"):
        if (cand / "haiti_grid.npz").exists():
            return cand
    return here.parents[2] / "data"


DATA = _find_data()
R_EARTH = 6371000.0
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1),
              (-1, -2), (-1, 2), (1, -2), (1, 2), (-2, -1), (-2, 1), (2, -1), (2, 1)]


@dataclass
class Terrain:
    lats: np.ndarray
    lons: np.ndarray
    zmean: np.ndarray
    zmax: np.ndarray
    haiti: np.ndarray
    land: np.ndarray
    towns: list

    @property
    def shape(self):
        return self.zmax.shape

    def cell_of(self, lat: float, lon: float) -> tuple[int, int]:
        i = int(np.clip(np.searchsorted(self.lats, lat) - 0, 0, len(self.lats) - 1))
        j = int(np.clip(np.searchsorted(self.lons, lon) - 0, 0, len(self.lons) - 1))
        i = min(range(max(i - 1, 0), min(i + 2, len(self.lats))), key=lambda k: abs(self.lats[k] - lat))
        j = min(range(max(j - 1, 0), min(j + 2, len(self.lons))), key=lambda k: abs(self.lons[k] - lon))
        return i, j


@lru_cache(maxsize=1)
def load_terrain() -> Terrain:
    d = np.load(DATA / "haiti_grid.npz")
    towns = json.loads((DATA / "towns.json").read_text(encoding="utf-8"))
    return Terrain(d["lats"], d["lons"], d["zmean"].astype(float), d["zmax"].astype(float),
                   d["haiti"], d["land"], towns)


def great_circle_m(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R_EARTH * math.asin(math.sqrt(a))


@dataclass
class Scenario:
    drone: Drone
    payload: float = 1.5          # kg
    wind_speed: float = 0.0       # m/s
    wind_from: float = 90.0       # degrés, convention météo
    clearance: float = 120.0      # m au-dessus du point le plus haut de la cellule
    reserve: float = 0.20         # part de batterie gardée en réserve, on ne joue pas avec ça
    ceiling: float = 4000.0       # m, plafond pratique


@dataclass
class Edges:
    src: np.ndarray
    dst: np.ndarray
    length: np.ndarray
    ux: np.ndarray
    uy: np.ndarray
    climb: np.ndarray
    h_mid: np.ndarray


@lru_cache(maxsize=4)
def _edges(clearance: float) -> Edges:
    t = load_terrain()
    ny, nx = t.shape
    cruise = t.zmax + clearance
    dlat = math.radians(float(t.lats[1] - t.lats[0])) * R_EARTH
    src, dst, L, ux, uy, climb, hmid = [], [], [], [], [], [], []
    idx = np.arange(ny * nx).reshape(ny, nx)
    for di, dj in NEIGHBOURS:
        i0, i1 = max(0, -di), ny - max(0, di)
        j0, j1 = max(0, -dj), nx - max(0, dj)
        a = idx[i0:i1, j0:j1].ravel()
        b = idx[i0 + di:i1 + di, j0 + dj:j1 + dj].ravel()
        lat_mid = np.radians((t.lats[i0:i1] + t.lats[i0 + di:i1 + di]) / 2)
        dxm = (dj * math.radians(float(t.lons[1] - t.lons[0])) * R_EARTH * np.cos(lat_mid))[:, None] * np.ones(j1 - j0)
        dym = np.full_like(dxm, di * dlat)
        dxm, dym = dxm.ravel(), dym.ravel()
        length = np.hypot(dxm, dym)
        za, zb = cruise.ravel()[a], cruise.ravel()[b]
        src.append(a); dst.append(b); L.append(length)
        ux.append(dxm / length); uy.append(dym / length)
        climb.append(np.maximum(zb - za, 0.0)); hmid.append((za + zb) / 2)
    cat = np.concatenate
    return Edges(cat(src), cat(dst), cat(L), cat(ux), cat(uy), cat(climb), cat(hmid))


def _edge_cost(e: Edges, sc: Scenario, mass: float):
    """Énergie (Wh) et durée (s) de chaque arête orientée, pour une masse donnée."""
    we, wn = wind_vector(sc.wind_speed, sc.wind_from)
    va = sc.drone.cruise_speed
    # triangle des vents vectorisé (mêmes maths que physics.ground_speed, en version numpy)
    along = we * e.ux + wn * e.uy
    cross = -we * e.uy + wn * e.ux
    ok = np.abs(cross) < va
    vg = np.where(ok, along + np.sqrt(np.maximum(va ** 2 - cross ** 2, 0.0)), 0.0)
    ok &= vg > 0.5
    ok &= e.h_mid < sc.ceiling
    # la puissance dépend de la densité de l'air : on la tabule tous les 100 m plutôt que de
    # rappeler drone.power() un million de fois
    hs = np.arange(0, 4100, 100.0)
    ptab = np.array([sc.drone.power(va, mass, air_density(h)) for h in hs])
    p = np.interp(e.h_mid, hs, ptab)
    t_s = np.where(ok, e.length / np.maximum(vg, 1e-6), np.inf)
    e_wh = (p * t_s + mass * G * e.climb / sc.drone.efficiency) / 3600.0
    return np.where(ok, e_wh, np.inf), t_s


@dataclass
class Reach:
    e_out: np.ndarray    # Wh, hub -> cellule, chargé
    e_back: np.ndarray   # Wh, cellule -> hub, à vide
    t_out: np.ndarray    # s le long du meilleur aller (en énergie)
    t_back: np.ndarray   # s, pareil pour le retour
    e_ground: np.ndarray  # Wh, VTOL + largage
    usable_wh: float
    pred_out: np.ndarray
    pred_back: np.ndarray
    depot: int

    @property
    def total_wh(self):
        return self.e_out + self.e_back + self.e_ground

    @property
    def round_trip_s(self):
        return self.t_out + self.t_back

    @property
    def reachable(self):
        return self.total_wh <= self.usable_wh


def compute_reach(sc: Scenario, depot_latlon: tuple[float, float]) -> Reach:
    t = load_terrain()
    ny, nx = t.shape
    n = ny * nx
    e = _edges(float(sc.clearance))
    d = sc.drone
    m_out, m_back = d.empty_mass + sc.payload, d.empty_mass
    c_out, ts_out = _edge_cost(e, sc, m_out)
    c_back, ts_back = _edge_cost(e, sc, m_back)
    fin_o, fin_b = np.isfinite(c_out), np.isfinite(c_back)
    g_out = csr_matrix((c_out[fin_o] + 1e-9, (e.src[fin_o], e.dst[fin_o])), shape=(n, n))
    # Astuce du retour : on veut le coût cellule -> hub pour TOUTES les cellules d'un coup.
    # On inverse chaque arête (src->dst devient dst->src) et un seul Dijkstra depuis le hub suffit.
    g_back = csr_matrix((c_back[fin_b] + 1e-9, (e.dst[fin_b], e.src[fin_b])), shape=(n, n))
    i0, j0 = t.cell_of(*depot_latlon)
    depot = i0 * nx + j0
    e_out, p_out = dijkstra(g_out, indices=depot, return_predecessors=True)
    e_back, p_back = dijkstra(g_back, indices=depot, return_predecessors=True)
    # temps de vol le long des arbres optimaux (en énergie, pas en temps : nuance importante)
    t_out = _tree_times(e_out, p_out, e.src[fin_o], e.dst[fin_o], ts_out[fin_o], n)
    t_back = _tree_times(e_back, p_back, e.dst[fin_b], e.src[fin_b], ts_back[fin_b], n)
    rho0 = air_density(float(t.zmax.ravel()[depot]))
    rho = np.vectorize(air_density)(np.minimum(t.zmax.ravel() + sc.clearance, 4000.0))
    hover = np.vectorize(lambda r: d.ground_energy_wh(sc.payload, rho0, r))(rho)
    return Reach(e_out, e_back, t_out, t_back, hover, d.battery_wh * (1 - sc.reserve), p_out, p_back, depot)


def _tree_times(cost, pred, src, dst, secs, n):
    """Cumule le temps de vol le long d'un arbre de Dijkstra (arêtes données en src->dst)."""
    keys = src.astype(np.int64) * n + dst
    order_k = np.argsort(keys)
    keys, secs = keys[order_k], secs[order_k]
    t = np.full(n, np.inf)
    has = pred >= 0
    v_all = np.nonzero(has)[0]
    k = pred[v_all].astype(np.int64) * n + v_all
    edge_t = np.full(n, np.nan)
    pos = np.searchsorted(keys, k)
    edge_t[v_all] = secs[np.minimum(pos, keys.size - 1)]
    order = np.argsort(cost)
    for v in order:
        if not np.isfinite(cost[v]):
            break
        u = pred[v]
        t[v] = 0.0 if u < 0 else t[u] + edge_t[v]
    return t


def path_cells(pred: np.ndarray, target: int) -> list[int]:
    out, v = [], target
    while v >= 0:
        out.append(int(v))
        v = pred[v]
    return out[::-1]


def town_status(sc: Scenario, reach: Reach, towns=None):
    t = load_terrain()
    towns = towns if towns is not None else t.towns
    nx = t.shape[1]
    rows = []
    for tw in towns:
        i, j = t.cell_of(tw["lat"], tw["lon"])
        k = i * nx + j
        rows.append({**tw, "cell": k, "ok": bool(reach.reachable[k]),
                     "energy_wh": float(reach.total_wh[k]), "minutes": float(reach.round_trip_s[k] / 60)})
    return rows


def best_hubs(sc: Scenario, candidates: list[dict], k: int, towns=None):
    """Couverture maximale, version gloutonne : choisit ``k`` hubs qui, ensemble, servent le plus de monde.

    Le glouton n'est pas optimal en théorie, mais il garantit au moins (1 - 1/e) ≈ 63 % de l'optimum.
    Pour 5 hubs parmi 30 villes, c'est largement suffisant.
    """
    t = load_terrain()
    towns = towns if towns is not None else t.towns
    cover = {}
    for c in candidates:
        r = compute_reach(sc, (c["lat"], c["lon"]))
        cover[c["name"]] = {tw["name"] for tw in town_status(sc, r, towns) if tw["ok"]}
    pop = {tw["name"]: tw["pop"] for tw in towns}
    chosen, covered = [], set()
    for _ in range(k):
        best = max(cover, key=lambda nm: sum(pop[x] for x in cover[nm] - covered) if nm not in chosen else -1)
        gain = sum(pop[x] for x in cover[best] - covered)
        if gain <= 0:
            break
        chosen.append((best, gain))
        covered |= cover[best]
    return chosen, covered
