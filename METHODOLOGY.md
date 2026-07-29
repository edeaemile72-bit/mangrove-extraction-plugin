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

**Historique — vérité terrain synthétique (session précédente, obsolète).** En l'absence de polygones digitalisés, les premiers tests de ce module utilisaient un masque synthétique (heuristique NDVI/NDWI + contrainte spatiale), qui a servi uniquement à valider le fonctionnement mécanique du module. Ce masque est remplacé depuis par une vraie vérité terrain (voir ci-dessous et `core/ground_truth.py`) ; les résultats obtenus avec le masque synthétique n'ont plus lieu d'être cités.

### Vérité terrain vectorielle (core/ground_truth.py)

`core/ground_truth.py` convertit les polygones de vérité terrain digitalisés manuellement (`sample_data/ground_truth/Mangrove_AOI.shp`, champ `Classe` : 1=mangrove, 0=non-mangrove) en masque raster binaire aligné pixel à pixel sur une bande de référence, via `rasterio.features.rasterize`. La lecture vectorielle utilise `pyogrio` + `shapely` (paires géométrie/valeur en WKB → GeoJSON) plutôt que `qgis.core` : aucune dépendance QGIS, testable avec `pytest` (`tests/test_ground_truth.py`). Le CRS du fichier vectoriel et sa présence du champ `Classe` (entier, sans valeur nulle, uniquement 0/1) sont vérifiés explicitement avant rasterisation, avec `GroundTruthError` en cas d'incohérence.

**Résultat sur vérité terrain réelle — 2026-07-29.** `sample_data/ground_truth/Mangrove_AOI.shp` contient 28 polygones digitalisés manuellement : **11 polygones mangrove** (classe 1) et **17 polygones non-mangrove** (classe 0 : cocoteraie, fourré littoral marécageux, océan, plan d'eau, route bitumée, sable côtier, sol nu, zone habitée). Une fois rasterisés sur la grille du sous-extrait (504×266 px), cela donne **195 pixels mangrove** et **133 869 pixels non-mangrove** (≈ 0,145 % de la scène), une classe positive très minoritaire.

Résultat de `find_best_combination()` (Bhattacharyya, CV 5-fold stratifiée) :

| formule | score moyen | écart-type | AUC moyenne |
|---|---|---|---|
| ND_B02_B08 | 0,998 | 0,072 | 0,054 |
| ND_B02_B04 | 0,774 | 0,039 | 0,726 |
| ND_B03_B04 | 0,679 | 0,036 | 0,861 |
| ND_B02_B03 | 0,380 | 0,053 | 0,324 |

`compare_to_baseline()` (mêmes folds) : NDVI = 1,244 (± 0,090), NDWI = 1,074 (± 0,071), meilleure combinaison découverte (`ND_B02_B08`) = 0,998 (± 0,072). **Sur cette vérité terrain, ni la meilleure combinaison découverte ni NDWI ne dépassent le NDVI classique** (écart de −0,246 point de Bhattacharyya) — résultat rapporté tel quel, sans le présenter comme un succès de la découverte automatique. Note technique : `ND_B02_B08` a le score de Bhattacharyya le plus élevé des combinaisons découvertes mais une AUC moyenne très basse (0,054, donc <0,5) — signe que la séparation qu'il capture va dans le sens inverse de la convention "valeur haute = mangrove" (mangrove y a des valeurs *plus basses* que non-mangrove), pas une anomalie du calcul.

**⚠️ Résultat préliminaire, non généralisable.** 11 polygones mangrove et 195 pixels positifs sur une seule tuile (littoral béninois, `T31NDH`) constituent un échantillon très restreint : ce résultat ne permet pas de conclure que NDVI est systématiquement supérieur à une combinaison découverte pour la détection de mangrove — seulement que, sur cet échantillon limité et cette zone précise, il ne s'en dégage aucun gain. Une conclusion scientifique robuste nécessitera davantage de polygones, idéalement sur plusieurs tuiles/zones géographiques, avant toute généralisation.
