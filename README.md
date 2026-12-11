# Drones de secours pour Haïti 🚁🇭🇹

*English summary below.*

Après un ouragan, les routes d'Haïti sont souvent coupées pendant des jours. Ce projet répond à une question simple :
**depuis un hub donné, quelles localités un drone peut-il ravitailler en médicaments, puis revenir, avec le vent du moment ?**

Le calcul se fait sur le **vrai relief** du pays (SRTM, ~1 km), avec un **modèle de puissance** pour deux types de drones,
le **triangle des vents** et une recherche du **trajet le moins énergivore** (Dijkstra) à l'aller comme au retour.

**▶ Démo en ligne : [https://zito7.github.io/haiti-drone-relief/](https://zito7.github.io/haiti-drone-relief/)**

La démo tourne **entièrement dans ton navigateur** : Python compilé en WebAssembly ([stlite](https://github.com/whitphx/stlite)),
servi par GitHub Pages. Pas de serveur, donc rien qui s'endort : elle est toujours en ligne. Le premier chargement prend
~20 s (le temps de télécharger Python), ensuite c'est instantané.

![Carte de portée depuis Port-au-Prince](docs/carte-portee.png)

## Ce que l'application montre

- **Carte de portée** : temps d'aller-retour partout où le drone peut aller, localités desservies ou non, trajet jusqu'à une
  destination et bilan d'énergie (aller chargé, retour à vide, décollage, marge).
- **Scénario d'ouragan** : avec 20 m/s de vent d'est, la zone se rétrécit et s'étire ; Jacmel passe juste hors de portée
  (1 296 Wh nécessaires pour 1 280 Wh utilisables).
- **Où placer les hubs ?** : un algorithme glouton choisit 1 à 5 hubs parmi les 30 plus grandes localités pour desservir le plus
  de monde. Avec 3 hubs et l'aile VTOL, 84 % de la population recensée peut être livrée.

| Scénario d'ouragan | Meilleurs hubs |
|---|---|
| ![Ouragan](docs/ouragan.png) | ![Hubs](docs/hubs.png) |

## Le modèle

1. **Terrain** : tuiles SRTM 1″ réduites à une grille de 0,01°. Le drone vole 120 m au-dessus du point le plus haut de chaque cellule.
2. **Puissance**
   - Aile : `P = (½ρv²S·CD0 + W²/(½ρv²·S·π·e·AR))·v/η`
   - Multirotor : théorie de la quantité de mouvement en vol d'avancement (Glauert) + traînée du fuselage
   - Densité de l'air : atmosphère standard (ISA)
3. **Vent** : le drone se met en crabe pour tenir sa route, `v_sol = w∥ + √(v_air² − w⊥²)`. Les montées coûtent `m·g·Δh/η`.
4. **Trajet** : grille à 16 voisins ; Dijkstra pour l'aller (chargé) et Dijkstra sur le graphe inversé pour le retour (à vide).

## Validation (20 tests, `pytest`)

| Vérification | Résultat |
|---|---|
| Plus haut sommet trouvé dans les données | 2 678 m (pic la Selle : 2 680 m) |
| Superficie d'Haïti sur la grille | à 5 % des 27 750 km² officiels |
| Densité ISA à 0 et 2 000 m | à 0,2 % de la table standard |
| Vitesse de puissance minimale de l'aile | identique à la théorie (traînée induite = 3 × traînée de profil) |
| Puissance du multirotor en stationnaire | identique à la théorie de la quantité de mouvement |
| Longueur des trajets sur grille, sans vent ni relief | à moins de 3 % de l'arc de grand cercle |
| Aller-retour avec vent, quelle que soit sa direction | toujours plus long que sans vent (résultat classique) |
| Portée de l'aile, sans vent, au niveau de la mer | 160 km aller-retour, l'ordre de grandeur annoncé pour cette catégorie |

## Lancer en local

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py      # version classique
python -m http.server               # version navigateur : ouvrir http://localhost:8000
pytest -q
```

Pour reconstruire les données : télécharger les sources listées dans `scripts/build_data.py` dans `raw/`, puis
`python scripts/build_data.py raw`.

## Données

- Relief : SRTM 1″, [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/)
- Frontières : Natural Earth via [datasets/geo-countries](https://github.com/datasets/geo-countries)
- Localités et populations : [GeoNames](https://www.geonames.org/) (CC BY 4.0)
- Vent en direct : [Open-Meteo](https://open-meteo.com/)

## Limites assumées

Les deux drones sont génériques ; le vent est uniforme sur tout le pays (pas de champ de vent 3D) ; les populations GeoNames
sont parfois celles de la commune entière. Ce sont des outils de **comparaison de scénarios**, pas un plan de vol certifié.

---

## English summary

A planner for medical drone deliveries in Haiti after a hurricane. It uses real SRTM terrain, an aircraft power model
(VTOL wing and cargo multirotor), the wind triangle and energy-optimal Dijkstra routing out (loaded) and back (empty) to show
which towns a drone can serve from a hub, how long it takes and where to place hubs to reach the most people.
Validated by 20 automated tests (terrain, atmosphere, aerodynamics, routing accuracy). Bilingual FR / EN interface.

Lenz Joseph, Polytechnique Montréal. MIT license.
