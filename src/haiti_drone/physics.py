"""La physique du vol : atmosphère, puissance des drones et triangle des vents.

Tout est en SI, sauf quand le nom de la variable dit le contraire (``_kmh``, ``_wh``...).
Règle d'or du fichier : si une formule n'est pas dans un manuel d'aéro, elle n'a rien à faire ici.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

G = 9.80665  # m/s^2


def air_density(h_m: float) -> float:
    """Densité de l'air ISA (kg/m³) à l'altitude ``h_m``. Valable sous 11 km, donc largement pour Haïti."""
    t = 288.15 - 0.0065 * h_m
    p = 101325.0 * (t / 288.15) ** 5.25588
    return p / (287.05 * t)


@dataclass(frozen=True)
class Drone:
    """Un drone de livraison.

    ``kind`` vaut ``"fixed_wing"`` (aile VTOL : décolle à la verticale, croise sur son aile et largue
    le colis en parachute) ou ``"multirotor"`` (vole sur ses rotors et fait du stationnaire pour
    descendre le colis au treuil).
    """

    key: str
    name_fr: str
    name_en: str
    kind: str
    empty_mass: float      # kg, batterie comprise
    max_payload: float     # kg
    battery_wh: float      # capacité nominale
    cruise_speed: float    # vitesse air, m/s
    efficiency: float      # rendement batterie -> puissance propulsive
    # aile fixe
    wing_area: float = 0.0
    aspect_ratio: float = 0.0
    cd0: float = 0.0
    oswald: float = 0.8
    # multirotor
    rotor_area: float = 0.0   # surface totale des disques rotors, m²
    drag_area: float = 0.0    # CdA du fuselage, m²
    # phases "au sol" : l'énergie dépensée au hub et à destination
    vtol_s: float = 60.0      # secondes de stationnaire pour décoller + atterrir au hub
    drop_s: float = 0.0       # secondes de stationnaire à destination pour descendre le colis
    hover_power_w: float = 0.0  # puissance en stationnaire à masse max, niveau de la mer (rotors de levage de l'aile)

    def power(self, airspeed: float, mass: float, rho: float) -> float:
        """Puissance électrique (W) pour tenir un vol en palier."""
        w = mass * G
        if self.kind == "fixed_wing":
            q = 0.5 * rho * airspeed ** 2
            drag = q * self.wing_area * self.cd0 + w ** 2 / (q * self.wing_area * math.pi * self.oswald * self.aspect_ratio)
            return drag * airspeed / self.efficiency
        # multirotor : quantité de mouvement en vol d'avancement (Glauert), résolue par point fixe.
        # 60 itérations, c'est overkill, mais ça converge à coup sûr et ça coûte trois fois rien.
        vi = math.sqrt(w / (2 * rho * self.rotor_area))
        for _ in range(60):
            vi_new = w / (2 * rho * self.rotor_area * math.sqrt(airspeed ** 2 + vi ** 2))
            vi = 0.5 * (vi + vi_new)
        parasite = 0.5 * rho * self.drag_area * airspeed ** 3
        return (w * vi + parasite) / self.efficiency

    def hover_power(self, mass: float, rho: float) -> float:
        if self.kind == "fixed_wing":
            mtow = self.empty_mass + self.max_payload
            return self.hover_power_w * (mass / mtow) ** 1.5 * math.sqrt(1.225 / rho)
        return self.power(0.0, mass, rho)

    def ground_energy_wh(self, payload: float, rho_depot: float, rho_dest: float) -> float:
        """Énergie de tout ce qui n'est pas de la croisière : VTOL au hub et largage à destination."""
        e = self.hover_power(self.empty_mass + payload, rho_depot) * self.vtol_s / 2
        e += self.hover_power(self.empty_mass, rho_depot) * self.vtol_s / 2
        e += self.hover_power(self.empty_mass + payload, rho_dest) * self.drop_s
        return e / 3600.0


DRONES = {
    "wing": Drone(
        key="wing", name_fr="Aile VTOL longue portée", name_en="Long-range VTOL wing", kind="fixed_wing",
        empty_mass=19.25, max_payload=1.75, battery_wh=1600, cruise_speed=28.0, efficiency=0.65,
        wing_area=0.95, aspect_ratio=11.5, cd0=0.035, oswald=0.8,
        vtol_s=60.0, drop_s=0.0, hover_power_w=3200.0,
    ),
    "quad": Drone(
        key="quad", name_fr="Multirotor cargo", name_en="Cargo multirotor", kind="multirotor",
        empty_mass=25.0, max_payload=8.0, battery_wh=2400, cruise_speed=15.0, efficiency=0.62,
        rotor_area=4.5, drag_area=0.55, vtol_s=60.0, drop_s=45.0,
    ),
}


def ground_speed(dx: float, dy: float, wind_e: float, wind_n: float, airspeed: float) -> float:
    """Triangle des vents : vitesse sol (m/s) le long de la direction unitaire (dx, dy).

    Le drone se met en crabe pour rester sur sa ligne, comme un avion de ligne par vent de travers.
    Renvoie ``0`` si le vent de travers dépasse la vitesse air ou si le vent de face cloue le drone
    sur place : la route n'est tout simplement pas volable.
    """
    along = wind_e * dx + wind_n * dy
    cross = -wind_e * dy + wind_n * dx
    if abs(cross) >= airspeed:
        return 0.0
    vg = along + math.sqrt(airspeed ** 2 - cross ** 2)
    return max(vg, 0.0)


def wind_vector(speed: float, from_deg: float) -> tuple[float, float]:
    """Convention météo : ``from_deg`` dit d'où VIENT le vent (0 = vent du nord). Piège classique, d'où ce rappel."""
    a = math.radians(from_deg)
    return -speed * math.sin(a), -speed * math.cos(a)
