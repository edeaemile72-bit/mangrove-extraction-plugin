# Méthodologie — Mangrove Extraction

## Décisions méthodologiques

### Séparation logique métier / API QGIS (core/preprocessing.py)

`core/preprocessing.py` (chargement, vérification d'alignement, empilement des bandes) n'importe que `rasterio`/`numpy`/GDAL, jamais `qgis.core` ni `qgis.gui` : ce choix permet de tester la logique de chargement/validation avec `pytest` en dehors de QGIS (voir `tests/test_preprocessing.py`, exécuté sur les données réelles de `sample_data/subset/`), et de la réutiliser telle quelle dans les futurs modules d'indices/classification sans dépendre du cycle de vie d'un projet QGIS.

### Indices spectraux de baseline (core/indices.py)

`core/indices.py` implémente NDVI, NDWI, MNDWI, MVI et CMRI — les indices publiés dans la littérature mangrove — comme **baseline de comparaison**, pas comme méthode finale : le cœur méthodologique du plugin sera le module de découverte automatique de la meilleure combinaison de bandes (session ultérieure), évalué en le comparant à ces indices classiques plutôt qu'en les remplaçant d'emblée. Comme `preprocessing.py`, ce module n'importe que `numpy` (aucune dépendance `qgis.core`/`qgis.gui`) et prend des tableaux numpy en entrée, pas des chemins de fichiers.

**MNDWI, MVI et CMRI ne sont pas exploitables sur `sample_data/subset/` en l'état** : ce sous-extrait ne contient que les 4 bandes R10 (B02, B03, B04, B08) ; ces trois indices nécessitent la bande SWIR B11 (résolution native 20 m, absente de ce dépôt — voir `sample_data/README.md`). Plutôt que de laisser ces fonctions produire un résultat silencieusement faux (ex. b11 confondu avec une autre bande) ou planter avec une erreur Python générique en cas d'appel sans SWIR, elles lèvent explicitement `MissingBandError` tant qu'un sous-extrait incluant B11 n'aura pas été fourni. NDVI et NDWI restent calculables et testés sur les données réelles disponibles.

Pour la division par zéro dans les indices normalisés `(a-b)/(a+b)` (pixels où les deux bandes sont nulles), la valeur de l'indice est fixée par convention à 0.0 plutôt que de laisser un NaN/inf se propager silencieusement — choix documenté directement dans le docstring de `_normalized_difference()`.

### Découverte automatique de combinaison de bandes (core/band_discovery.py)

`core/band_discovery.py` est la brique méthodologique centrale du plugin : plutôt que d'imposer d'emblée NDVI/NDWI/MNDWI, il génère systématiquement tous les ratios normalisés `(Bx-By)/(Bx+By)` pour les paires de bandes disponibles (en excluant les paires déjà couvertes par un indice classique de `core/indices.py`, pour ne pas re-tester ce qui sert déjà de baseline), les évalue par validation croisée k-fold stratifiée sur les pixels de vérité terrain (distance de Bhattacharyya + AUC, scikit-learn), puis compare la meilleure combinaison trouvée au NDVI et au NDWI **sur le même découpage de folds** (graine fixe `RANDOM_STATE`), pour une comparaison appariée. C'est cette comparaison — pas un score isolé — qui doit justifier (ou non) l'intérêt de la découverte automatique par rapport à une baseline publiée. Comme les modules précédents, aucune dépendance à `qgis.core`/`qgis.gui` ; `scikit-learn` est ici une dépendance assumée du module (validation croisée, AUC).

**⚠️ Vérité terrain SYNTHÉTIQUE ET PROVISOIRE.** `sample_data/subset/` ne dispose d'aucun polygone de mangrove digitalisé manuellement à ce stade. Les tests (`tests/test_band_discovery.py`) utilisent donc un masque synthétique généré par une heuristique NDVI/NDWI + contrainte spatiale (végétation dense au contact immédiat de l'eau), **uniquement pour valider que le module fonctionne mécaniquement** (pas d'erreur, pas de NaN, structure de sortie correcte) — **pas pour tirer une conclusion scientifique sur la meilleure combinaison de bandes.**

Premier run sur ce masque synthétique (k=5, mangrove ≈ 0,49 % des pixels) : la meilleure combinaison découverte est `ND_B02_B08` (score de Bhattacharyya ≈ 0,289), mais **NDWI la dépasse** (≈ 0,347) sur ce même masque. Ce résultat n'est pas surprenant et n'est pas exploitable en l'état : le masque synthétique est lui-même construit à partir de seuils NDVI/NDWI, donc NDWI y est artificiellement avantagé (fuite d'information entre la définition de la vérité terrain et l'indice évalué). **Ce module devra être ré-exécuté avec une vraie vérité terrain (polygones digitalisés manuellement, indépendants de tout indice spectral) avant toute conclusion scientifique sur la meilleure combinaison de bandes.**
