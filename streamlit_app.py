"""Drones de secours pour Haïti : l'interface Streamlit (FR / EN)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
try:
    import requests
except ImportError:  # dans le navigateur (stlite), pas de requests : on passe par pyodide
    requests = None
import streamlit as st

from haiti_drone.physics import DRONES
from haiti_drone.planner import Scenario, best_hubs, compute_reach, load_terrain, path_cells, town_status

st.set_page_config(page_title="Haïti : drones de secours", page_icon="🚁", layout="wide")

TXT = {
    "fr": {
        "title": "Drones de secours pour Haïti",
        "intro": ("Après un ouragan, les routes d'Haïti sont souvent coupées. Ce planificateur calcule, sur le **vrai relief** "
                  "du pays (SRTM, cellules de ~1 km) et avec le **vent**, jusqu'où un drone peut livrer des médicaments "
                  "et revenir, avec une réserve de batterie."),
        "depot": "Hub de départ", "drone": "Drone", "payload": "Charge utile (kg)", "reserve": "Réserve de batterie",
        "wind_live": "Vent réel en ce moment (Open-Meteo, 80 m)", "wind_speed": "Vitesse du vent (m/s)",
        "wind_from": "Le vent vient de (°, 0 = nord, 90 = est)", "wind_now": "Vent mesuré au-dessus de Port-au-Prince : {s:.1f} m/s, venant de {d:.0f}°.",
        "wind_fail": "Le vent en direct n'a pas répondu ; utilise les curseurs.", "storm": "Scénario d'ouragan (20 m/s, est)",
        "tab_map": "Carte de portée", "tab_hubs": "Où placer les hubs ?", "tab_how": "Comment ça marche",
        "people": "Personnes desservies", "towns": "Localités desservies", "share": "de la population recensée",
        "farthest": "Plus loin desservi", "dest": "Destination à examiner", "route_ok": "✅ Livrable : aller-retour en {m:.0f} min, {e:.0f} Wh sur {u:.0f} Wh utilisables.",
        "route_no": "❌ Hors de portée : il faudrait {e:.0f} Wh, le drone n'en a que {u:.0f} utilisables.",
        "e_out": "Aller (chargé)", "e_back": "Retour (vide)", "e_ground": "Décollage / largage", "e_left": "Marge restante",
        "minutes": "Aller-retour (min)", "inh": "hab.", "served": "desservi", "not_served": "hors de portée", "depot_lbl": "Hub",
        "k": "Nombre de hubs", "hubs_btn": "Calculer le meilleur emplacement",
        "hubs_res": "Avec {k} hub(s), **{p:,} personnes** dans **{n} localités** peuvent être livrées ({s:.0%} de la population recensée).",
        "hub_row": "Hub {i} : **{name}** (+{g:,} personnes)", "computing": "Calcul des zones de portée…",
        "how": """
**Le modèle, en quatre étapes**

1. **Le terrain.** Les tuiles SRTM (1″) d'Haïti sont réduites à une grille de 0,01° (~1 km). Pour voler en sécurité, le drone
   reste à 120 m au-dessus du **point le plus haut** de chaque cellule. Contrôle : le sommet trouvé fait 2 678 m, le pic la Selle 2 680 m.
2. **La puissance.** Aile : traînée de profil + traînée induite, `P = (½ρv²S·CD0 + W²/(½ρv²·S·π·e·AR))·v/η`.
   Multirotor : théorie de la quantité de mouvement en vol d'avancement (Glauert) + traînée du fuselage. La densité de l'air suit l'atmosphère standard.
3. **Le vent.** Le drone se met en crabe pour tenir sa route : `v_sol = w∥ + √(v_air² − w⊥²)`. Les montées coûtent `m·g·Δh/η`, les descentes ne rendent rien.
4. **Le trajet.** Chaque cellule est reliée à 16 voisines. Dijkstra trouve l'aller le moins coûteux (chargé) et un second Dijkstra,
   sur le graphe inversé, le retour (à vide). Une localité est desservie si aller + retour + décollage/largage ≤ batterie utilisable.

**Validé par 20 tests automatisés**, dont : vitesse de puissance minimale = théorie, puissance en stationnaire = quantité de mouvement,
trajets sur grille à moins de 3 % de la ligne droite, et le résultat classique qu'un vent rallonge toujours un aller-retour.

**Données** : SRTM (AWS Terrain Tiles), frontières Natural Earth (datasets/geo-countries), localités et populations GeoNames.
Les deux drones sont **génériques** ; l'aile est calibrée sur la portée annoncée des ailes médicales de sa catégorie (~160 km aller-retour).
""",
    },
    "en": {
        "title": "Relief drones for Haiti",
        "intro": ("After a hurricane, Haiti's roads are often cut. This planner computes, over the country's **real terrain** "
                  "(SRTM, ~1 km cells) and with **wind**, how far a drone can deliver medicine and come back with a battery reserve."),
        "depot": "Launch hub", "drone": "Drone", "payload": "Payload (kg)", "reserve": "Battery reserve",
        "wind_live": "Real wind right now (Open-Meteo, 80 m)", "wind_speed": "Wind speed (m/s)",
        "wind_from": "Wind from (°, 0 = north, 90 = east)", "wind_now": "Wind over Port-au-Prince: {s:.1f} m/s, from {d:.0f}°.",
        "wind_fail": "Live wind did not respond; use the sliders.", "storm": "Hurricane scenario (20 m/s, east)",
        "tab_map": "Reach map", "tab_hubs": "Where to put hubs?", "tab_how": "How it works",
        "people": "People served", "towns": "Towns served", "share": "of the recorded population",
        "farthest": "Farthest served", "dest": "Destination to inspect", "route_ok": "✅ Deliverable: {m:.0f} min round trip, {e:.0f} Wh of {u:.0f} Wh usable.",
        "route_no": "❌ Out of reach: it would take {e:.0f} Wh, the drone only has {u:.0f} usable.",
        "e_out": "Out (loaded)", "e_back": "Back (empty)", "e_ground": "Take-off / drop", "e_left": "Margin left",
        "minutes": "Round trip (min)", "inh": "people", "served": "served", "not_served": "out of reach", "depot_lbl": "Hub",
        "k": "Number of hubs", "hubs_btn": "Find the best locations",
        "hubs_res": "With {k} hub(s), **{p:,} people** in **{n} towns** can get deliveries ({s:.0%} of the recorded population).",
        "hub_row": "Hub {i}: **{name}** (+{g:,} people)", "computing": "Computing reach zones…",
        "how": """
**The model, in four steps**

1. **Terrain.** Haiti's SRTM (1″) tiles are reduced to a 0.01° grid (~1 km). To fly safely, the drone stays 120 m above the
   **highest point** of each cell. Check: the highest summit found is 2,678 m; Pic la Selle is 2,680 m.
2. **Power.** Wing: profile + induced drag, `P = (½ρv²S·CD0 + W²/(½ρv²·S·π·e·AR))·v/η`.
   Multirotor: momentum theory in forward flight (Glauert) + body drag. Air density follows the standard atmosphere.
3. **Wind.** The drone crabs to hold its track: `v_ground = w∥ + √(v_air² − w⊥²)`. Climbs cost `m·g·Δh/η`; descents give nothing back.
4. **Route.** Each cell links to 16 neighbours. Dijkstra finds the cheapest way out (loaded) and a second Dijkstra on the reversed
   graph finds the way home (empty). A town is served if out + back + take-off/drop ≤ usable battery.

**Checked by 20 automated tests**, including: minimum-power speed = theory, hover power = momentum theory,
grid routes within 3 % of a straight line, and the classic result that wind always lengthens a round trip.

**Data**: SRTM (AWS Terrain Tiles), Natural Earth borders (datasets/geo-countries), GeoNames towns and populations.
Both drones are **generic**; the wing is calibrated on the advertised range of medical wings in its class (~160 km round trip).
""",
    },
}

c_title, c_lang = st.columns([6, 1])
with c_lang:
    lang = st.segmented_control("lang", ["FR", "EN"], default="FR", label_visibility="collapsed") or "FR"
L = TXT[lang.lower()]
with c_title:
    st.title(L["title"])
st.markdown(L["intro"])

terrain = load_terrain()
towns = terrain.towns
names = [t["name"] for t in towns]
total_pop = sum(t["pop"] for t in towns)


@st.cache_data(ttl=1800, show_spinner=False)
def live_wind():
    if requests is None:
        import json as _json
        from pyodide.http import open_url
        url = ("https://api.open-meteo.com/v1/forecast?latitude=18.54&longitude=-72.34"
               "&current=wind_speed_80m,wind_direction_80m&wind_speed_unit=ms")
        c = _json.loads(open_url(url).read())["current"]
        return float(c["wind_speed_80m"]), float(c["wind_direction_80m"])
    r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=6, params={
        "latitude": 18.54, "longitude": -72.34, "current": "wind_speed_80m,wind_direction_80m", "wind_speed_unit": "ms"})
    r.raise_for_status()
    c = r.json()["current"]
    return float(c["wind_speed_80m"]), float(c["wind_direction_80m"])


# ---------- les commandes ----------
col1, col2, col3 = st.columns(3)
with col1:
    depot_name = st.selectbox(L["depot"], names, index=names.index("Port-au-Prince"))
    drone_key = st.radio(L["drone"], list(DRONES), horizontal=True,
                         format_func=lambda k: getattr(DRONES[k], "name_" + lang.lower()))
drone = DRONES[drone_key]
with col2:
    payload = st.slider(L["payload"], 0.0, float(drone.max_payload), min(1.5, drone.max_payload), 0.25)
    reserve = st.slider(L["reserve"], 0, 40, 20, 5, format="%d %%") / 100
with col3:
    use_live = st.toggle(L["wind_live"], value=False)
    storm = st.toggle(L["storm"], value=False)
    ws, wd = 0.0, 90.0
    if use_live and not storm:
        try:
            ws, wd = live_wind()
            st.caption(L["wind_now"].format(s=ws, d=wd))
        except Exception:
            st.caption(L["wind_fail"])
            use_live = False
    if storm:
        ws, wd = 20.0, 90.0
    elif not use_live:
        ws = st.slider(L["wind_speed"], 0.0, 25.0, 0.0, 0.5)
        wd = st.slider(L["wind_from"], 0, 359, 90, 5)

depot = next(t for t in towns if t["name"] == depot_name)
sc = Scenario(drone, payload=payload, wind_speed=ws, wind_from=wd, reserve=reserve)


@st.cache_data(show_spinner=False, max_entries=64)
def reach_for(drone_key, payload, ws, wd, reserve, lat, lon):
    s = Scenario(DRONES[drone_key], payload=payload, wind_speed=ws, wind_from=wd, reserve=reserve)
    r = compute_reach(s, (lat, lon))
    return r


with st.spinner(L["computing"]):
    reach = reach_for(drone_key, payload, ws, wd, reserve, depot["lat"], depot["lon"])
status = town_status(sc, reach)
served = [t for t in status if t["ok"]]


# ---------- outils de carte partagés par les onglets ----------
def base_figure():
    z = terrain.zmean.copy()
    gy, gx = np.gradient(z)
    hill = np.clip(0.5 - 0.0025 * (gx - gy), 0, 1)
    shade = 0.55 * hill + 0.45 * np.clip(z / 1600, 0, 1)
    shade = np.where(terrain.land, shade, np.nan)
    fig = go.Figure()
    fig.add_heatmap(x=terrain.lons, y=terrain.lats, z=shade, colorscale=[[0, "#1a2130"], [0.5, "#4a5568"], [1, "#d5dbe5"]], zmin=0, zmax=1,
                    showscale=False, hoverinfo="skip")
    fig.add_contour(x=terrain.lons, y=terrain.lats, z=terrain.haiti.astype(float), contours=dict(start=0.5, end=0.5, coloring="none"),
                    line=dict(color="#e6edf3", width=1), showscale=False, hoverinfo="skip", showlegend=False)
    lat0 = np.radians(19.0)
    fig.update_layout(height=640, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="#0b111c", plot_bgcolor="#0b1a2e",
                      font=dict(color="#e6edf3"), legend=dict(orientation="h", y=1.02, x=0, font=dict(color="#e6edf3"), bgcolor="rgba(0,0,0,0)"),
                      xaxis=dict(range=[-74.5, -71.6], showgrid=False, zeroline=False, title=None),
                      yaxis=dict(range=[18.0, 20.1], showgrid=False, zeroline=False, title=None,
                                 scaleanchor="x", scaleratio=1 / np.cos(lat0)))
    return fig


def add_towns(fig, rows, show_legend=True):
    for ok, color, label in [(True, "#5FD3B0", L["served"]), (False, "#FF5D5D", L["not_served"])]:
        sel = [t for t in rows if t["ok"] == ok]
        if not sel:
            continue
        fig.add_scatter(x=[t["lon"] for t in sel], y=[t["lat"] for t in sel], mode="markers", name=label,
                        marker=dict(size=[6 + 22 * np.sqrt(t["pop"] / 1.3e6) for t in sel], color=color,
                                    line=dict(color="#0b111c", width=1), opacity=0.9),
                        text=[f"{t['name']} · {t['pop']:,} {L['inh']}" for t in sel], hoverinfo="text", showlegend=show_legend)


tab_map, tab_hubs, tab_how = st.tabs([L["tab_map"], L["tab_hubs"], L["tab_how"]])

with tab_map:
    m1, m2, m3, m4 = st.columns(4)
    pop_ok = sum(t["pop"] for t in served)
    m1.metric(L["people"], f"{pop_ok:,}".replace(",", " "))
    m2.metric(L["share"], f"{pop_ok / total_pop:.0%}")
    m3.metric(L["towns"], f"{len(served)} / {len(status)}")
    far = max((t for t in served if t["name"] != depot_name), key=lambda t: t["minutes"], default=None)
    m4.metric(L["farthest"], f"{far['name']} ({far['minutes']:.0f} min)" if far else "-")

    dest_name = st.selectbox(L["dest"], [n for n in names if n != depot_name],
                             index=[n for n in names if n != depot_name].index("Jacmel") if depot_name != "Jacmel" else 0)
    dest = next(t for t in status if t["name"] == dest_name)

    fig = base_figure()
    minutes = np.where(reach.reachable, reach.round_trip_s / 60, np.nan).reshape(terrain.shape)
    fig.add_heatmap(x=terrain.lons, y=terrain.lats, z=minutes, colorscale="Turbo", opacity=0.55, zmin=0,
                    colorbar=dict(title=L["minutes"], thickness=12, len=0.6), hovertemplate="%{z:.0f} min<extra></extra>")
    add_towns(fig, status)
    nx = terrain.shape[1]
    for pred, color, dash in [(reach.pred_out, "#FF8A3D", "solid")]:
        cells = path_cells(pred, dest["cell"])
        if len(cells) > 1:
            fig.add_scatter(x=[terrain.lons[c % nx] for c in cells], y=[terrain.lats[c // nx] for c in cells], mode="lines",
                            line=dict(color=color, width=3, dash=dash), name=dest_name, hoverinfo="skip")
    fig.add_scatter(x=[depot["lon"]], y=[depot["lat"]], mode="markers+text", text=[L["depot_lbl"]], textposition="top center",
                    marker=dict(symbol="star", size=20, color="#FFD166", line=dict(color="#0b111c", width=1)), name=L["depot_lbl"])
    st.plotly_chart(fig, width="stretch")

    k = dest["cell"]
    if dest["ok"]:
        st.success(L["route_ok"].format(m=dest["minutes"], e=dest["energy_wh"], u=reach.usable_wh))
    else:
        st.error(L["route_no"].format(e=dest["energy_wh"], u=reach.usable_wh))
    if np.isfinite(reach.e_out[k]) and np.isfinite(reach.e_back[k]):
        parts = [(L["e_out"], reach.e_out[k], "#FF8A3D"), (L["e_back"], reach.e_back[k], "#4DA3FF"),
                 (L["e_ground"], reach.e_ground[k], "#B48CFF")]
        left = reach.usable_wh - sum(p[1] for p in parts)
        bar = go.Figure()
        for name, val, col in parts + ([(L["e_left"], left, "#5FD3B0")] if left > 0 else []):
            bar.add_bar(y=["Wh"], x=[val], name=name, orientation="h", marker_color=col, hovertemplate=f"{name}: %{{x:.0f}} Wh<extra></extra>")
        bar.add_vline(x=reach.usable_wh, line=dict(color="#e6edf3", dash="dot"))
        bar.update_layout(barmode="stack", height=150, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="#0b111c",
                          plot_bgcolor="#0b111c", font=dict(color="#e6edf3"), legend=dict(orientation="h", y=1.4))
        st.plotly_chart(bar, width="stretch")


@st.cache_data(show_spinner=False, max_entries=16)
def hubs_for(drone_key, payload, ws, wd, reserve, k):
    s = Scenario(DRONES[drone_key], payload=payload, wind_speed=ws, wind_from=wd, reserve=reserve)
    t = load_terrain()
    cands = t.towns[:30]
    chosen, covered = best_hubs(s, cands, k)
    return chosen, sorted(covered)


with tab_hubs:
    k = st.slider(L["k"], 1, 5, 3)
    if st.button(L["hubs_btn"], type="primary"):
        st.session_state["hubs_req"] = (drone_key, payload, ws, wd, reserve, k)
    req = st.session_state.get("hubs_req")
    if req:
        with st.spinner(L["computing"]):
            chosen, covered = hubs_for(*req)
        covered = set(covered)
        rows = [{**t, "ok": t["name"] in covered} for t in towns]
        p = sum(t["pop"] for t in rows if t["ok"])
        st.markdown(L["hubs_res"].format(k=len(chosen), p=p, n=len(covered), s=p / total_pop).replace(",", " "))
        for i, (name, gain) in enumerate(chosen, 1):
            st.markdown("- " + L["hub_row"].format(i=i, name=name, g=gain).replace(",", " "))
        fig = base_figure()
        add_towns(fig, rows)
        hubs = [next(t for t in towns if t["name"] == n) for n, _ in chosen]
        fig.add_scatter(x=[h["lon"] for h in hubs], y=[h["lat"] for h in hubs], mode="markers+text",
                        text=[f"{i}" for i in range(1, len(hubs) + 1)], textfont=dict(color="#0b111c", size=12),
                        marker=dict(symbol="star", size=26, color="#FFD166", line=dict(color="#0b111c", width=1)),
                        name=L["depot_lbl"])
        st.plotly_chart(fig, width="stretch")

with tab_how:
    st.markdown(L["how"])
