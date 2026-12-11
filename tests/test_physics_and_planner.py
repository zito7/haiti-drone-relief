import math

import numpy as np
import pytest

from haiti_drone.physics import DRONES, air_density, ground_speed, wind_vector
from haiti_drone import planner
from haiti_drone.planner import Scenario, compute_reach, great_circle_m, load_terrain, town_status

PAP = (18.54349, -72.33881)


# ---------- atmosphère et drones ----------

def test_isa_density_matches_standard_table():
    assert air_density(0) == pytest.approx(1.225, rel=1e-3)
    assert air_density(2000) == pytest.approx(1.0066, rel=2e-3)


def test_wing_calibrated_to_published_round_trip_range():
    """Les ailes médicales de cette catégorie annoncent ~160 km aller-retour (80 km de rayon)."""
    d = DRONES["wing"]
    usable = d.battery_wh * 0.8
    mean_mass = d.empty_mass + d.max_payload / 2
    km = usable / d.power(d.cruise_speed, mean_mass, 1.225) * d.cruise_speed * 3.6
    assert km == pytest.approx(160, rel=0.05)


def test_fixed_wing_minimum_power_speed_matches_theory():
    """La puissance minimale tombe là où traînée induite = 3 × traînée de profil. Merci Anderson."""
    d = DRONES["wing"]
    m, rho = d.empty_mass, 1.225
    w = m * 9.80665
    k = 1 / (math.pi * d.oswald * d.aspect_ratio)
    v_theory = math.sqrt(2 * w / (rho * d.wing_area) * math.sqrt(k / (3 * d.cd0)))
    vs = np.linspace(8, 40, 3201)
    v_num = vs[np.argmin([d.power(v, m, rho) for v in vs])]
    assert v_num == pytest.approx(v_theory, abs=0.02)


def test_multirotor_hover_power_is_momentum_theory():
    d = DRONES["quad"]
    m, rho = 30.0, 1.225
    w = m * 9.80665
    ideal = w ** 1.5 / math.sqrt(2 * rho * d.rotor_area) / d.efficiency
    assert d.power(0.0, m, rho) == pytest.approx(ideal, rel=1e-6)


def test_multirotor_translational_lift_lowers_power():
    d = DRONES["quad"]
    assert d.power(10.0, 30, 1.225) < d.power(0.0, 30, 1.225)


# ---------- triangle des vents ----------

def test_headwind_tailwind_and_crosswind():
    assert ground_speed(1, 0, -5, 0, 20) == pytest.approx(15)        # headwind
    assert ground_speed(1, 0, 5, 0, 20) == pytest.approx(25)         # tailwind
    assert ground_speed(1, 0, 0, 12, 20) == pytest.approx(16)        # pure crosswind: sqrt(20^2-12^2)
    assert ground_speed(1, 0, 0, 25, 20) == 0.0                      # impossible de tenir la route


@pytest.mark.parametrize("wind_dir", [0, 45, 90, 180, 270])
def test_any_wind_makes_a_round_trip_slower(wind_dir):
    """Résultat classique : sur un aller-retour, le vent coûte TOUJOURS du temps, peu importe sa direction."""
    va, w = 25.0, 10.0
    we, wn = wind_vector(w, wind_dir)
    out = ground_speed(1, 0, we, wn, va)
    back = ground_speed(-1, 0, we, wn, va)
    assert 1 / out + 1 / back > 2 / va


def test_wind_vector_meteorological_convention():
    we, wn = wind_vector(10, 90)     # un vent qui VIENT de l'est souffle vers l'ouest
    assert we == pytest.approx(-10) and wn == pytest.approx(0, abs=1e-9)


# ---------- données ----------

def test_terrain_has_haitis_highest_peak():
    t = load_terrain()
    assert t.zmax[t.haiti].max() == pytest.approx(2680, abs=25)   # pic la Selle, 2 680 m : si ce test casse, les données sont mal lues


def test_haiti_area_is_right():
    t = load_terrain()
    dy = 0.01 * math.pi / 180 * 6371
    area = sum(dy * dy * math.cos(math.radians(lat)) * t.haiti[i].sum() for i, lat in enumerate(t.lats))
    assert area == pytest.approx(27750, rel=0.05)


# ---------- planificateur ----------

def _flat_calm(monkeypatch):
    t = load_terrain()
    flat = planner.Terrain(t.lats, t.lons, t.zmean * 0, t.zmax * 0, t.haiti, t.land, t.towns)
    monkeypatch.setattr(planner, "load_terrain", lambda: flat)
    planner._edges.cache_clear()


def test_grid_paths_are_almost_straight_lines(monkeypatch):
    """Sans vent ni relief, le trajet sur la grille reste à moins de 3 % du grand cercle."""
    _flat_calm(monkeypatch)
    d = DRONES["wing"]
    sc = Scenario(d, payload=0, wind_speed=0)
    r = compute_reach(sc, PAP)
    t = planner.load_terrain()
    m = d.empty_mass
    wh_per_m = d.power(d.cruise_speed, m, air_density(sc.clearance)) / d.cruise_speed / 3600
    for name in ["Jacmel", "Saint-Marc", "Miragoâne", "Gonaïves"]:
        tw = next(x for x in t.towns if x["name"] == name)
        i, j = t.cell_of(tw["lat"], tw["lon"])
        k = i * t.shape[1] + j
        grid_m = r.e_out[k] / wh_per_m
        ci, cj = divmod(r.depot, t.shape[1])
        true_m = great_circle_m(t.lats[ci], t.lons[cj], t.lats[i], t.lons[j])
        assert grid_m == pytest.approx(true_m, rel=0.03), name
    planner._edges.cache_clear()


def test_round_trip_time_matches_distance_over_speed(monkeypatch):
    _flat_calm(monkeypatch)
    d = DRONES["wing"]
    r = compute_reach(Scenario(d, payload=0), PAP)
    t = planner.load_terrain()
    tw = next(x for x in t.towns if x["name"] == "Saint-Marc")
    i, j = t.cell_of(tw["lat"], tw["lon"])
    k = i * t.shape[1] + j
    ci, cj = divmod(r.depot, t.shape[1])
    expect = 2 * great_circle_m(t.lats[ci], t.lons[cj], t.lats[i], t.lons[j]) / d.cruise_speed
    assert r.round_trip_s[k] == pytest.approx(expect, rel=0.03)
    planner._edges.cache_clear()


def test_heavier_payload_never_reaches_more_towns():
    d = DRONES["wing"]
    light = compute_reach(Scenario(d, payload=0.5), PAP).reachable.sum()
    heavy = compute_reach(Scenario(d, payload=1.75), PAP).reachable.sum()
    assert heavy <= light


def test_strong_wind_shrinks_coverage():
    d = DRONES["wing"]
    calm = compute_reach(Scenario(d, payload=1.5), PAP).reachable.sum()
    storm = compute_reach(Scenario(d, payload=1.5, wind_speed=15, wind_from=90), PAP).reachable.sum()
    assert storm < calm


def test_mountains_cost_energy():
    """Les montagnes doivent coûter plus cher que le plat pour le même vol. Logique, mais on vérifie."""
    d = DRONES["wing"]
    sc = Scenario(d, payload=1.0)
    real = compute_reach(sc, PAP)
    t = load_terrain()
    tw = next(x for x in t.towns if x["name"] == "Jacmel")   # de l'autre côté du massif de la Selle
    i, j = t.cell_of(tw["lat"], tw["lon"])
    k = i * t.shape[1] + j
    ci, cj = divmod(real.depot, t.shape[1])
    flat_wh = 2 * great_circle_m(t.lats[ci], t.lons[cj], t.lats[i], t.lons[j]) * \
        d.power(d.cruise_speed, d.empty_mass + 0.5, 1.2) / d.cruise_speed / 3600
    assert real.e_out[k] + real.e_back[k] > flat_wh


def test_depot_town_is_always_served():
    st = town_status(Scenario(DRONES["quad"], payload=5), compute_reach(Scenario(DRONES["quad"], payload=5), PAP))
    assert next(x for x in st if x["name"] == "Port-au-Prince")["ok"]
