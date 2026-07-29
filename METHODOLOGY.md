# Méthodologie — Mangrove Extraction

## Décisions méthodologiques

### Séparation logique métier / API QGIS (core/preprocessing.py)

`core/preprocessing.py` (chargement, vérification d'alignement, empilement des bandes) n'importe que `rasterio`/`numpy`/GDAL, jamais `qgis.core` ni `qgis.gui` : ce choix permet de tester la logique de chargement/validation avec `pytest` en dehors de QGIS (voir `tests/test_preprocessing.py`, exécuté sur les données réelles de `sample_data/subset/`), et de la réutiliser telle quelle dans les futurs modules d'indices/classification sans dépendre du cycle de vie d'un projet QGIS.

### Indices spectraux de baseline (core/indices.py)

`core/indices.py` implémente NDVI, NDWI, MNDWI, MVI et CMRI — les indices publiés dans la littérature mangrove — comme **baseline de comparaison**, pas comme méthode finale : le cœur méthodologique du plugin sera le module de découverte automatique de la meilleure combinaison de bandes (session ultérieure), évalué en le comparant à ces indices classiques plutôt qu'en les remplaçant d'emblée. Comme `preprocessing.py`, ce module n'importe que `numpy` (aucune dépendance `qgis.core`/`qgis.gui`) et prend des tableaux numpy en entrée, pas des chemins de fichiers.

**MNDWI, MVI et CMRI ne sont pas exploitables sur `sample_data/subset/` en l'état** : ce sous-extrait ne contient que les 4 bandes R10 (B02, B03, B04, B08) ; ces trois indices nécessitent la bande SWIR B11 (résolution native 20 m, absente de ce dépôt — voir `sample_data/README.md`). Plutôt que de laisser ces fonctions produire un résultat silencieusement faux (ex. b11 confondu avec une autre bande) ou planter avec une erreur Python générique en cas d'appel sans SWIR, elles lèvent explicitement `MissingBandError` tant qu'un sous-extrait incluant B11 n'aura pas été fourni. NDVI et NDWI restent calculables et testés sur les données réelles disponibles.

Pour la division par zéro dans les indices normalisés `(a-b)/(a+b)` (pixels où les deux bandes sont nulles), la valeur de l'indice est fixée par convention à 0.0 plutôt que de laisser un NaN/inf se propager silencieusement — choix documenté directement dans le docstring de `_normalized_difference()`.
