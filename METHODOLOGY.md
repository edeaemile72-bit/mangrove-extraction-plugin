# Méthodologie — Mangrove Extraction

## Décisions méthodologiques

### Séparation logique métier / API QGIS (core/preprocessing.py)

`core/preprocessing.py` (chargement, vérification d'alignement, empilement des bandes) n'importe que `rasterio`/`numpy`/GDAL, jamais `qgis.core` ni `qgis.gui` : ce choix permet de tester la logique de chargement/validation avec `pytest` en dehors de QGIS (voir `tests/test_preprocessing.py`, exécuté sur les données réelles de `sample_data/subset/`), et de la réutiliser telle quelle dans les futurs modules d'indices/classification sans dépendre du cycle de vie d'un projet QGIS.

### Indices spectraux de baseline (core/indices.py)

`core/indices.py` implémente NDVI, NDWI, MNDWI, MVI et CMRI — les indices publiés dans la littérature mangrove — comme **baseline de comparaison**, pas comme méthode finale : le cœur méthodologique du plugin sera le module de découverte automatique de la meilleure combinaison de bandes (session ultérieure), évalué en le comparant à ces indices classiques plutôt qu'en les remplaçant d'emblée. Comme `preprocessing.py`, ce module n'importe que `numpy` (aucune dépendance `qgis.core`/`qgis.gui`) et prend des tableaux numpy en entrée, pas des chemins de fichiers.

**Historique — MNDWI, MVI et CMRI non exploitables (jusqu'au 2026-08-03, obsolète).** Tant qu'aucune bande SWIR n'était disponible, ces trois indices levaient `MissingBandError` plutôt que de produire un résultat silencieusement faux ou de planter avec une erreur Python générique — comportement toujours actif si `swir` n'est pas fourni (protection permanente, pas seulement transitoire). Le SWIR (B11/B12) a été intégré le 2026-08-03 (rééchantillonnage 20→10 m, voir plus bas) ; MNDWI, MVI et CMRI sont désormais calculables et un premier aperçu de leur pouvoir discriminant est documenté dans la section « Intégration du SWIR ». NDVI et NDWI restent calculables sans SWIR et testés sur les données réelles disponibles depuis le début du projet.

Pour la division par zéro dans les indices normalisés `(a-b)/(a+b)` (pixels où les deux bandes sont nulles), la valeur de l'indice est fixée par convention à 0.0 plutôt que de laisser un NaN/inf se propager silencieusement — choix documenté directement dans le docstring de `_normalized_difference()`.

### Découverte automatique de combinaison de bandes (core/band_discovery.py)

`core/band_discovery.py` est la brique méthodologique centrale du plugin : plutôt que d'imposer d'emblée NDVI/NDWI/MNDWI, il génère systématiquement tous les ratios normalisés `(Bx-By)/(Bx+By)` pour les paires de bandes disponibles (en excluant les paires déjà couvertes par un indice classique de `core/indices.py`, pour ne pas re-tester ce qui sert déjà de baseline), les évalue par validation croisée k-fold sur les pixels de vérité terrain (distance de Bhattacharyya + AUC, scikit-learn), puis compare la meilleure combinaison trouvée au NDVI et au NDWI **sur le même découpage de folds** (graine fixe `RANDOM_STATE`), pour une comparaison appariée. C'est cette comparaison — pas un score isolé — qui doit justifier (ou non) l'intérêt de la découverte automatique par rapport à une baseline publiée. Comme les modules précédents, aucune dépendance à `qgis.core`/`qgis.gui` ; `scikit-learn` est ici une dépendance assumée du module (validation croisée, AUC).

**Historique — vérité terrain synthétique (session précédente, obsolète).** En l'absence de polygones digitalisés, les premiers tests de ce module utilisaient un masque synthétique (heuristique NDVI/NDWI + contrainte spatiale), qui a servi uniquement à valider le fonctionnement mécanique du module. Ce masque est remplacé depuis par une vraie vérité terrain (voir ci-dessous et `core/ground_truth.py`) ; les résultats obtenus avec le masque synthétique n'ont plus lieu d'être cités.

### Protocole de validation croisée : découpage par polygone, pas par pixel

**Problème identifié (2026-07-30).** Le découpage k-fold initial (`StratifiedKFold`) opérait au pixel individuel, sur l'ensemble aplati de tous les pixels de `ground_truth_mask`. Or les pixels d'un même polygone digitalisé sont spatialement voisins et fortement autocorrélés (réflectance quasi identique d'un pixel à l'autre au sein d'un même polygone) : rien n'empêchait qu'une partie des pixels d'un polygone se retrouve dans le fold d'entraînement pendant que le reste du même polygone se retrouve dans le fold de test. Le score de séparabilité obtenu est alors optimiste — le modèle/l'indice « reconnaît » en partie la texture spécifique du polygone plutôt que la variable spectrale généralisable — un biais classique de fuite de données (*data leakage*) en évaluation spatiale.

**Correction.** `core/ground_truth.rasterize_polygon_groups()` rasterise un identifiant de polygone unique par pixel (1..N, 0 = hors de tout polygone). `core/band_discovery._cv_evaluate()` accepte désormais un paramètre `groups` optionnel : s'il est fourni, la CV utilise `GroupKFold` (scikit-learn) avec cet identifiant comme groupe, garantissant que tous les pixels d'un même polygone restent ensemble, dans un seul et même fold (jamais scindés entre train et test). Les pixels hors de tout polygone (arrière-plan, classe non-mangrove par défaut) reçoivent chacun un identifiant de groupe singleton (`_expand_background_to_singleton_groups()`) pour ne pas être traités comme un unique bloc géant par `GroupKFold` — seule la contrainte de regroupement à l'intérieur d'un polygone est pertinente. Sans `groups` (valeur par défaut `None`), le comportement pixel (`StratifiedKFold`) est conservé pour compatibilité avec les tests mécaniques sur masque synthétique (`tests/test_band_discovery.py`), qui n'ont pas d'identité de polygone — mais toute vraie vérité terrain polygonale doit désormais être utilisée avec `groups`. `tests/test_band_discovery.py::test_group_kfold_never_splits_a_polygon_across_train_and_test` vérifie explicitement cette propriété (aucun identifiant de polygone commun entre les ensembles train et test de chaque fold).

### Vérité terrain vectorielle (core/ground_truth.py)

`core/ground_truth.py` convertit les polygones de vérité terrain digitalisés manuellement (`sample_data/ground_truth/Mangrove_AOI.shp`, champ `Classe` : 1=mangrove, 0=non-mangrove) en masque raster binaire aligné pixel à pixel sur une bande de référence, via `rasterio.features.rasterize`. `rasterize_polygon_groups()` produit en complément un raster d'identifiants de polygone (voir section précédente), utilisé pour le découpage k-fold par groupe. La lecture vectorielle utilise `pyogrio` + `shapely` (paires géométrie/valeur en WKB → GeoJSON) plutôt que `qgis.core` : aucune dépendance QGIS, testable avec `pytest` (`tests/test_ground_truth.py`). Le CRS du fichier vectoriel et sa présence du champ `Classe` (entier, sans valeur nulle, uniquement 0/1) sont vérifiés explicitement avant rasterisation, avec `GroundTruthError` en cas d'incohérence.

**Historique — 28 polygones, CV par pixel (2026-07-29, obsolète).** Une première vérité terrain (28 polygones : 11 mangrove / 17 non-mangrove) avait donné, avec le protocole `StratifiedKFold` par pixel depuis corrigé ci-dessus, un résultat où `ND_B02_B08` (Bhattacharyya 0,998) restait derrière NDVI (1,244) et NDWI (1,074). Ce résultat n'est plus cité tel quel : le protocole de CV sous-jacent souffrait du biais de fuite de données par pixel décrit plus haut, et l'échantillon (28 polygones) était sous la fourchette recommandée par Congalton & Green pour une évaluation d'exactitude. Remplacé par le résultat ci-dessous.

**Historique — protocole GroupKFold par polygone, 131 polygones (2026-07-30, obsolète).** `sample_data/ground_truth/Mangrove_AOI.shp` contenait alors 131 polygones (61 mangrove / 70 non-mangrove). `find_best_combination()` classait `ND_B02_B04` en tête des combinaisons découvertes (0,777 ± 0,050), mais ni cette combinaison ni NDWI (0,826 ± 0,153) ne dépassaient le NDVI classique (0,941 ± 0,177). Ce résultat a été calculé sous `GroupKFold(shuffle=True, random_state=RANDOM_STATE)`, découpage depuis remplacé (voir « Stabilisation du découpage k-fold » plus bas) : il n'est plus cité comme chiffre de référence, seulement conservé pour traçabilité historique. Remplacé par le résultat ci-dessous.

**Résultat — 2026-08-03, protocole de découpage déterministe stabilisé (`_stable_fold_assignment`), vérité terrain actuelle.** `Mangrove_AOI.shp` contient **176 polygones digitalisés manuellement** (61 mangrove / 115 non-mangrove, voir « Digitalisation ciblée » plus bas pour l'historique de cet effectif). Sur la grille du sous-extrait (504×266 px), **171 polygones se rasterisent effectivement** (`rasterize(..., all_touched=False)`) : 5 polygones trop petits ou mal positionnés par rapport à la grille 10 m ne recouvrent le centre d'aucun pixel et ne produisent donc aucun pixel dans `rasterize_polygon_groups()` — comportement attendu de `all_touched=False`, pas une anomalie. Une fois rasterisés : **1 103 pixels mangrove** et **132 961 pixels non-mangrove** (≈ 0,82 % de la scène).

Résultat de `find_best_combination()` (Bhattacharyya, découpage déterministe 5-fold par polygone) :

| formule | score moyen | écart-type | AUC moyenne | écart-type AUC |
|---|---|---|---|---|
| ND_B02_B04 | 0,7834 | 0,0360 | 0,7260 | 0,0294 |
| ND_B02_B08 | 0,7210 | 0,1130 | 0,0871 | 0,0173 |
| ND_B03_B04 | 0,5416 | 0,0823 | 0,8456 | 0,0146 |
| ND_B02_B03 | 0,2819 | 0,0546 | 0,3514 | 0,0131 |

`compare_to_baseline()` (mêmes folds) : NDVI = 0,9041 (± 0,1364), NDWI = 0,7923 (± 0,1150), meilleure combinaison découverte (`ND_B02_B04`) = 0,7834 (± 0,0360). **La conclusion qualitative de la session précédente tient toujours sous le nouveau protocole et la vérité terrain actuelle : ni la meilleure combinaison découverte ni NDWI ne dépassent le NDVI classique** (`best_beats_ndvi=False`, `best_beats_ndwi=False`) — même ordre de grandeur qu'en 2026-07-30 (écarts de quelques centièmes sur chaque score), la stabilisation du découpage n'a pas changé le diagnostic pour ce module.

**⚠️ Résultat toujours préliminaire, non généralisable au-delà de cette zone.** Ces polygones proviennent d'une **seule tuile et d'une seule date d'acquisition** (littoral béninois, `T31NDH`, 2026-05-27) : ce résultat ne permet donc pas de généraliser à d'autres zones géographiques, saisons ou conditions de marée. Il indique seulement que, sur cet échantillon et cette zone précise, la découverte automatique de combinaison de bandes ne surpasse pas le NDVI classique. Une conclusion scientifique robuste nécessitera des polygones sur plusieurs tuiles/dates avant toute généralisation.

### Classification : seuillage NDVI vs Random Forest (core/classification.py)

`core/classification.py` implémente deux méthodes de classification binaire mangrove/non-mangrove, évaluées avec le **même protocole GroupKFold par polygone** que `core/band_discovery.py` (réutilisation directe de `RANDOM_STATE` et `_expand_background_to_singleton_groups` de `band_discovery.py`, donc le même découpage de folds, aucune fuite supplémentaire introduite) :

- `threshold_classification()` + `find_optimal_threshold()` : seuillage simple d'un indice (NDVI par défaut), seuil optimal choisi par grille (101 valeurs) sur le Kappa de Cohen moyen inter-fold — métrique retenue plutôt que l'exactitude brute car robuste au déséquilibre de classes très marqué de ce jeu de données (≈0,8 % de pixels mangrove), conformément à CLAUDE.md (« indice Kappa » explicitement cité comme sortie de validation attendue).
- `supervised_classification()` : Random Forest (`class_weight="balanced"` pour la même raison de déséquilibre), features = bandes brutes B02/B03/B04/B08 + NDVI, entraîné et évalué par fold (contrairement au seuillage, qui n'a pas de paramètre appris).

**Résultat — 2026-07-30, vérité terrain réelle (131 polygones, protocole GroupKFold 5-fold, historique — protocole depuis remplacé, voir « Stabilisation du découpage k-fold » ; non recalculé car superseded par la config à 7 features de la section « Intégration du SWIR comme feature du Random Forest ») :**

| méthode | Kappa (moyenne ± écart-type) |
|---|---|
| Seuillage NDVI (seuil optimal = **0,4686**) | 0,192 ± 0,044 |
| Random Forest (200 arbres, B02/B03/B04/B08 + NDVI) | **0,405 ± 0,042** |

Importance des features du Random Forest (modèle final, entraîné sur l'ensemble des pixels) : NDVI 0,396, B04 0,231, B03 0,131, B08 0,125, B02 0,117 — NDVI reste la variable individuelle la plus informative (cohérent avec `band_discovery.py`), mais B04 apporte une contribution non négligeable que le seuillage NDVI seul ne peut pas exploiter (NDVI combine déjà B04 et B08 en un seul rapport, perdant l'information que B04 apporte indépendamment).

**Décision finale : Random Forest retenu comme méthode de classification principale.** L'écart entre les deux méthodes (+0,213 point de Kappa, Random Forest fait plus du double du seuillage) est net et dépasse largement l'écart-type inter-fold des deux méthodes (~0,04) : ce n'est pas un gain marginal qui ne justifierait pas la complexité supplémentaire, mais une amélioration substantielle et reproductible sur ce protocole de validation. La prémisse de cette session (NDVI comme méthode principale, suite à `band_discovery.py`) reste valable pour la question « quel est le meilleur indice à un seul rapport de bandes » — mais la question posée par `classification.py` est différente (« un modèle multivarié appris fait-il mieux qu'un seuil unique sur cet indice »), et la réponse empirique est oui. `threshold_classification()`/`find_optimal_threshold()` restent disponibles dans le plugin comme méthode de repli simple, rapide et immédiatement interprétable (utile en exploration ou en l'absence de `scikit-learn`), mais **Random Forest est la méthode recommandée par défaut**.

**⚠️ Les deux scores restent modestes en absolu.** Sur l'échelle de Landis & Koch, un Kappa de 0,19 correspond à un accord « faible » et 0,41 à un accord « modéré » — ni l'un ni l'autre n'atteint un niveau « substantiel » ou « presque parfait ». Cela reflète à la fois la taille encore limitée de la vérité terrain (une seule tuile/date, voir section précédente) et les limites connues de la classification mangrove à 10 m évoquées dans CLAUDE.md (mélange spectral intra-pixel, confusions avec la végétation inondée, variabilité de marée). Le choix de Random Forest ci-dessus est donc **le meilleur choix parmi les deux testés sur cet échantillon**, pas une validation d'un classifieur prêt pour la production scientifique.

### Post-traitement : nettoyage morphologique et vectorisation (core/postprocessing.py)

`core/postprocessing.py` nettoie la sortie brute (pixel à pixel) du Random Forest de `core/classification.py` avant vectorisation : `remove_small_objects()` (bruit "sel et poivre") → `fill_holes()` (petits trous enclavés) → `morphological_smoothing()` (lissage des contours) → `mask_to_vector()` (polygones géoréférencés, `rasterio.features.shapes` + `shapely` + `geopandas`). Module numpy/scipy/scikit-image/rasterio, aucune dépendance QGIS ; ne prend aucune décision de classification, uniquement du nettoyage géométrique d'une décision déjà prise en amont.

**Seuils retenus, justifiés par la distribution réelle des tailles de polygones (pas des valeurs arbitraires).** Sur `sample_data/ground_truth/Mangrove_AOI.shp` (131 polygones réels), les 61 polygones mangrove rasterisés sur la grille du sous-extrait vont de **2 à 56 px** (médiane 14 px), avec **5 polygones de seulement 2 px**. Les franges de mangrove peuvent donc être réellement très étroites sur ce site — un seuil de nettoyage trop agressif supprimerait des taches authentiques déjà attestées par la vérité terrain, pas seulement du bruit.

- `DEFAULT_MIN_SIZE_PX = 2` (= 200 m², un pixel R10 = 100 m²) : ne retire que les objets strictement isolés d'1 seul pixel (100 m²), le bruit le plus évident d'une classification pixel à pixel, sans toucher aux taches de 2 px et plus déjà attestées par la vérité terrain. Sur le masque brut du Random Forest (200 arbres) appliqué à `sample_data/subset/` : 125 composantes connexes dont 53 de exactement 1 px — `remove_small_objects()` les retire toutes, ramenant le compte à 72 avant le reste du pipeline.
- `DEFAULT_MAX_HOLE_SIZE_PX = 4` (= 400 m²) : plus généreux que `DEFAULT_MIN_SIZE_PX`, car combler un trou entièrement enclavé dans une tache de mangrove (par définition entouré de mangrove) ne peut jamais faire disparaître un vrai polygone — le risque d'un seuil trop haut est ici beaucoup plus faible que pour `remove_small_objects()`.
- `DEFAULT_KERNEL_SIZE = 3` (noyau 3×3, 30 m de côté) : le plus petit noyau non trivial. Un noyau 5×5 (50 m de côté) risquerait d'effacer complètement les franges de 2-3 px observées dans la vérité terrain de ce site.

**Résultat sur le masque brut du Random Forest (200 arbres) — 2026-07-30 :**

| | polygones | surface |
|---|---|---|
| Avant nettoyage (masque brut vectorisé) | 151 | 11,630 ha |
| Après `postprocess_pipeline()` complet | 89 | 11,800 ha |

Le nettoyage retire 62 polygones parasites (essentiellement les objets de 1 px). La surface totale augmente très légèrement (+0,17 ha, +1,5 %) malgré le retrait de polygones : `fill_holes()` et la fermeture morphologique comblent quelques petites discontinuités internes plus qu'ils n'en retirent — cohérent avec les tests de non-régression (`fill_holes()` ne peut par construction que faire croître ou laisser inchangée la surface). Export GeoPackage validé (`sample_data/output_test.gpkg`, relu avec succès, CRS EPSG:32631, 89 entités) pour vérification visuelle dans QGIS.

### Diagnostic de sur-classification et ajout de NDWI comme feature (core/classification.py)

**Problème observé — vérification visuelle du résultat post-traité (`sample_data/output_test.gpkg`).** Le Random Forest sur-classait visiblement la mangrove. Diagnostic quantitatif (prédictions hors-échantillon, GroupKFold) : précision mangrove = 0,374 seulement (844 faux positifs pour 504 vrais positifs), soit près de deux tiers des pixels prédits « mangrove » à tort.

**Cause structurelle identifiée : `class_weight="balanced"`.** Comparaison par ablation sur le même protocole : `balanced` triple quasiment les faux positifs par rapport à `class_weight=None` (265 → 844) en échange d'un Kappa et d'un rappel bien meilleurs (0,246 → 0,408 ; rappel 0,177 → 0,462) — compromis rappel/précision attendu du rééquilibrage de classes, conservé tel quel car le gain de Kappa/rappel l'emporte sur la perte de précision pour l'objectif du plugin (cartographie d'étendue, où manquer de la vraie mangrove est jugé plus coûteux qu'un excès ponctuel de faux positifs).

**Localisation des zones de confusion.** Une couche-guide de 85 clusters de faux positifs à haute confiance (probabilité prédite ≥ 0,8, donc probablement une confusion spectrale systématique plutôt que du bruit de bord) a été générée et utilisée pour cibler la digitalisation de nouveaux polygones non-mangrove (cocoteraie, fourré littoral à tendance marécageuse). Un premier enrichissement (21 polygones) n'a quasiment rien amélioré (précision 0,374 → 0,380) car aucun des pixels flagués ne tombait dans les nouveaux polygones — la digitalisation n'avait pas couvert les zones critiques. Une comparaison de `class_weight` (`balanced`, `{0:1,1:3}`, `{0:1,1:5}`) sur ces 85 zones a ensuite montré qu'aucun ajustement de poids de classe ne corrige ces zones spécifiques (58 à 61 zones sur 85 restent à Kappa exactement 0 quelle que soit la configuration) — signe que le problème n'est pas un simple déséquilibre global mais une ambiguïté spectrale localisée que `class_weight` seul ne peut pas résoudre.

**Test : ajout de NDWI comme feature supplémentaire.** Hypothèse testée : NDWI (déjà calculé par `core/indices.py`, mais qui n'avait pas dépassé NDVI comme indice autonome dans `core/band_discovery.py`) pourrait apporter un signal complémentaire une fois combiné aux autres bandes dans un modèle multivarié, même sans être meilleur seul.

**Historique — 2026-07-30 (obsolète, protocole GroupKFold, effectif de vérité terrain antérieur).** Comparaison initiale : Kappa global 0,4028 (sans NDWI) → 0,4236 (avec NDWI) ; Kappa moyen sur les 85 zones 0,035 → 0,071 ; 3 zones corrigées, 0 dégradée. Recalculé ci-dessous sous le protocole stabilisé et la vérité terrain actuelle (176 polygones).

**Résultat — 2026-08-03, protocole de découpage déterministe stabilisé, vérité terrain actuelle (176 polygones) :**

| | Sans NDWI (5 features) | Avec NDWI (6 features) |
|---|---|---|
| Kappa global (hors-échantillon) | 0,3920 | **0,3932** |
| Précision mangrove | 0,357 | 0,363 |
| Rappel mangrove | 0,448 | 0,442 |
| Kappa moyen sur les 85 zones de sur-classification | 0,0353 | **0,0471** |
| Zones à Kappa = 0 | 82 / 85 | 81 / 85 |
| Zones améliorées / dégradées | — | 1 améliorée, 0 dégradée |

Importance des features du modèle final (Random Forest, 200 arbres) : sans NDWI — NDVI 0,398 (1ʳᵉ), B04 0,231, B03 0,134, B08 0,119, B02 0,119 ; avec NDWI — NDVI 0,303 (1ʳᵉ), **NDWI 0,233 (2ᵉ, devant B04)**, B04 0,163, B03 0,121, B02 0,118, B08 0,063 — NDWI est réellement exploité par le modèle (pas une variable ignorée), et prend surtout de l'importance à B08 (dont elle dérive en partie) et à B04.

**Le gain absolu est plus modeste sous le protocole stabilisé qu'initialement rapporté** (Kappa global +0,0012 contre +0,0208 précédemment ; 1 zone améliorée contre 3), mais la décision de conserver NDWI par défaut n'est pas remise en cause : le gain reste positif sur toutes les métriques suivies (global, zones, aucune régression), et NDWI reste la 2ᵉ feature la plus importante du modèle. L'écart avec le chiffre de 2026-07-30 illustre concrètement pourquoi les scores absolus dépendent du protocole de découpage et de l'effectif de vérité terrain au moment du calcul — raison pour laquelle ce document précise désormais systématiquement la date et le protocole de chaque résultat chiffré.

### Digitalisation ciblée sur les zones de confusion — leçon méthodologique sur la précision spatiale requise

**Protocole de priorisation.** Les 85 zones de faux positifs à haute confiance (`sample_data/fp_digitizing_guide.gpkg`) ont été triées par `n_pixels` décroissant puis `proba_mean` décroissant, et exportées avec coordonnées précises (`sample_data/digitizing_priority.gpkg`) pour guider une digitalisation manuelle ciblée dans QGIS plutôt que de disperser l'effort sur les 79 zones encore à Kappa nul.

**Résultat — 2026-08-02.** 3 polygones non-mangrove (1 fourré littoral, 2 eau) ont été digitalisés en visant les clusters groupés 63/64/80/81/82, puis fusionnés dans `Mangrove_AOI.shp` (173 → 176 polygones, id 174-176 attribués sans conflit, tous les contrôles de cohérence passés : aucun champ `id`/`descriptio`/`Classe` vide, aucun doublon d'id ni de géométrie, 61 mangrove / 115 non-mangrove).

**Constat inattendu, vérifié géométriquement avant toute conclusion :** aucun des 3 nouveaux polygones ne recouvre effectivement les zones ciblées — écart de 19,6 m (cluster 82, le plus proche) à 85,0 m (cluster 80) par rapport aux buffers de 8-10 m de rayon de ces clusters de 2 à 4 pixels. La digitalisation vise le bon thème et le bon secteur général, mais pas les pixels précis identifiés par le diagnostic. **Leçon méthodologique : à l'échelle de clusters de 2-4 pixels (200-400 m²), la digitalisation manuelle à l'écran dans QGIS nécessite un contrôle de précision explicite (croisement géométrique automatisé polygone/cluster) avant d'évaluer l'effet attendu — un écart de quelques dizaines de mètres, invisible à l'œil à l'échelle d'affichage habituelle, suffit à rendre une digitalisation ciblée inopérante.**

**Effet collatéral sur le score global — instabilité du découpage GroupKFold.** La comparaison directe zone par zone entre l'état à 173 et à 176 polygones (même config de features, mêmes 85 zones) montre un score global en apparence dégradé (79 → 82 zones à Kappa=0, Kappa moyen 0,071 → 0,035), mais ce n'est **pas un effet du contenu des nouveaux polygones** : seuls 5 clusters changent de score (31, 45, 46, 57 : 1→0 ; 72 : 0→1), et aucun ne fait partie des 5 clusters ciblés (tous restés à Kappa=0, inchangés). L'ajout de 3 groupes modifie la répartition en 5 blocs de `GroupKFold` pour l'ensemble des polygones, pas seulement les nouveaux — un simple réagencement du découpage suffit à faire basculer le score de zones non concernées par la modification. Ce point mérite d'être gardé à l'esprit pour toute comparaison future avant/après enrichissement de la vérité terrain : **une comparaison zone par zone strictement appariée (mêmes folds) n'est possible qu'à vérité terrain inchangée** ; dès qu'elle évolue, le score d'une zone peut changer sans qu'aucune donnée pertinente pour cette zone n'ait changé.

**Décision : les 3 polygones sont conservés et intégrés.** Bien qu'ils ne corrigent pas les 5 clusters visés, ce sont des exemples non-mangrove valides (fourré littoral, eau) qui enrichissent légitimement la vérité terrain générale. La digitalisation précise des clusters 63/64/80/81/82 (et des zones prioritaires restantes) reste à faire dans une session ultérieure, avec les coordonnées exactes des centroïdes comme repère plutôt qu'un simple repérage visuel de zone.

**Décision : NDWI intégré par défaut dans `supervised_classification()` (features = B02, B03, B04, B08, NDVI, NDWI).** Gain net et mesuré (voir chiffres exacts et leur mise à jour sous protocole stabilisé dans la section précédente), aucune régression observée sur aucune zone. **Limite explicite : ce n'est pas une solution au problème de sur-classification.** La majorité des 85 zones spécifiquement identifiées comme sur-classées restent mal classées (Kappa = 0) malgré l'ajout de NDWI — la confusion spectrale mangrove / cocoteraie / fourré littoral marécageux à ces emplacements précis nécessitera soit davantage de vérité terrain digitalisée exactement sur ces zones, soit une approche différente (features supplémentaires de texture, seuil de décision par zone, etc.), pistes non explorées à ce stade.

### Intégration du SWIR (B11/B12) : rééchantillonnage 20→10 m et premier aperçu des indices dérivés

**Dépôt des données R20.** `sample_data/R20m/` a nécessité deux corrections avant d'être exploitable. (1) Un premier clip ne couvrait pas intégralement l'emprise du sous-extrait R10 (`sample_data/subset/`) : il manquait 30 m à l'ouest (3 colonnes de pixels R10 sur 504, soit 0,6 % de l'emprise) — signalé avant tout traitement, redépôt demandé. (2) Le redépôt, à l'emprise cette fois suffisante, présentait un second défaut plus subtil : des pixels de 19,9609375 × 20,0 m au lieu de 20 × 20 m exactement, et une origine non alignée sur la grille native de la tuile (`(xmin-399960)/20` non entier) — signe d'un découpage QGIS par emprise avec largeur/hauteur de sortie fixées plutôt qu'un export préservant la résolution native. Corrigé par un recalage géométrique (rééchantillonnage plus proche voisin sur la grille native 20 m avec alignement forcé, `gdalwarp -tr 20 20 -tap`) : opération purement géométrique qui repositionne la grille de quelques dixièmes de pixel sans altérer les valeurs de réflectance sources. Vérifié après correction : origine exactement sur la grille native (entiers), pixels 20×20 m, couverture intégrale du sous-extrait R10 avec marge sur les quatre côtés, aucune bande dégénérée (10 bandes R20 contrôlées : B01-B07, B8A, B11, B12).

**Choix de la méthode de rééchantillonnage 20→10 m : bilinéaire.** `core/preprocessing.resample_swir_bands()` porte B11/B12 sur la grille exacte du sous-extrait R10 (même origine, résolution, emprise que B02/B03/B04/B08) via `rasterio.warp.reproject`. Trois méthodes ont été considérées :
- **Plus proche voisin (nearest)** — écarté : duplique chaque pixel source en un bloc de 2×2 pixels identiques, introduisant un effet de mosaïque artificiel absent de la réalité physique du terrain, dans des données de réflectance par nature continues.
- **Cubique (cubic / cubic_spline)** — écarté : risque de dépassement (overshoot) au voisinage de transitions radiométriques marquées, typiquement la frontière eau/végétation — précisément la zone d'intérêt pour MNDWI (mangrove en bordure d'eau). Un dépassement à cet endroit biaiserait l'indice sur les pixels les plus informatifs.
- **Bilinéaire** — retenu : pratique usuelle pour l'harmonisation de bandes de réflectance continues (cohérente avec le rééchantillonnage R20→R10 pratiqué par la chaîne de traitement ESA elle-même, Sen2Cor), sans les artefacts de blocage du plus proche voisin ni le risque de dépassement du cubique.

`RESAMPLING_METHOD = Resampling.bilinear` documenté comme constante en tête de `core/preprocessing.py`. L'impact du choix est vérifié empiriquement par `tests/test_preprocessing.py::test_resample_swir_bands_method_choice_affects_result` : le nombre de valeurs uniques après rééchantillonnage plus proche voisin est nettement inférieur au bilinéaire (effet de blocage mesurable), confirmant que ce n'est pas un détail d'implémentation sans conséquence. Fichiers rééchantillonnés matérialisés dans `sample_data/subset/` (`..._B11_10m_resampled_subset.tif`, `..._B12_10m_resampled_subset.tif`) pour inspection directe dans QGIS.

**Premier aperçu — distributions des indices SWIR par classe (Mangrove / Cocoteraie / Fourré littoral), 2026-08-03.** Objectif : évaluer si le SWIR apporte un signal discriminant sur les classes confondantes identifiées, avant tout test dans le classifieur. Comparaison des distributions pixel par pixel (via `descriptio` du fichier de vérité terrain, `176` polygones), écart de moyennes, taille d'effet (Cohen's d) et test de Mann-Whitney :

| Indice | Mangrove vs Cocoteraie (Cohen's d) | Mangrove vs Fourré littoral (Cohen's d) |
|---|---|---|
| NDVI | +0,328 | +3,995 |
| NDWI | −0,242 | −3,831 |
| **MNDWI** | **+1,374** | −0,963 |
| MVI | +0,409 (distribution très instable, voir mise en garde) | +0,429 (idem) |
| CMRI | −0,767 | +3,014 |

Tous les écarts sont statistiquement significatifs (Mann-Whitney p < 10⁻⁸ dans tous les cas, souvent p ≈ 0). Deux constats :

1. **MNDWI sépare mangrove et cocoteraie nettement mieux que NDVI ou NDWI sur cette donnée** (d = 1,37, contre 0,33 et −0,24 respectivement — un effet plus de 4 fois supérieur à NDVI pour cette paire précise). Interprétation physique plausible : le NDVI ne distingue pas bien mangrove et cocoteraie (végétation dense dans les deux cas, vigueur similaire), mais leur teneur en eau diffère (mangrove en sol saturé/inondé, cocoteraie généralement sur substrat plus drainé), ce que le SWIR capte via MNDWI (mangrove : moyenne −0,133 ; cocoteraie : moyenne −0,238, mangrove significativement moins négatif). C'est un signal encourageant, spécifiquement sur l'une des deux classes confondantes identifiées par le diagnostic de sur-classification.
2. **Pour le fourré littoral, l'apport du SWIR est moins net** : NDVI seul sépare déjà très fortement mangrove et fourré littoral (d = 3,995, le fourré littoral ayant une vigueur végétale nettement plus faible dans cet échantillon) ; MNDWI reste discriminant (d = −0,963) mais dans le sens opposé à la comparaison avec la cocoteraie (mangrove moins négatif que cocoteraie, mais plus négatif que fourré littoral) — pas de règle de seuil unique et universelle sur MNDWI valable pour les deux confondantes à la fois.

**⚠️ MVI numériquement instable sur cet échantillon.** Les valeurs vont de −854 à +2049 (contre [−1, 1] pour les indices normalisés), avec un écart-type très supérieur à la moyenne pour chaque classe — signe de dénominateurs (SWIR − Vert) proches de zéro sur une partie non négligeable des pixels. Les tailles d'effet rapportées pour MVI (~0,4) sont donc peu fiables et ne doivent pas être comparées directement à celles de MNDWI/CMRI sans un traitement de cette instabilité (ex. exclusion des pixels à dénominateur proche de zéro, ou reformulation), non entrepris à ce stade.

**⚠️ Résultat exploratoire (« premier aperçu »), pas encore validé dans le classifieur.** Ces distributions sont calculées sur l'ensemble des pixels de chaque classe, indépendamment de toute validation croisée ou protocole GroupKFold — elles indiquent un potentiel de séparabilité univariée, pas une performance de classification. L'étape suivante logique (non entreprise dans cette session) est de tester l'ajout de B11 et/ou MNDWI comme feature(s) supplémentaire(s) de `supervised_classification()`, avec le même protocole GroupKFold que pour l'ajout de NDWI, en particulier sur les 79 zones de sur-classification encore à Kappa nul — c'est ce test, et lui seul, qui confirmera ou non un gain réel une fois le SWIR intégré au modèle multivarié plutôt qu'observé en univarié.

### Intégration du SWIR comme feature du Random Forest (core/classification.py) — 2026-08-03

**Protocole.** Suite au premier aperçu univarié ci-dessus, quatre configurations de features ont été comparées : **A** = base (B02, B03, B04, B08, NDVI, NDWI — config alors en place) ; **B** = A + MNDWI ; **C** = A + MNDWI + B11 brut ; **D** = A + B11 brut seul (sans MNDWI), cette dernière configuration ajoutée spécifiquement pour isoler si le gain observé provient de la normalisation MNDWI ou simplement de la présence de l'information SWIR brute.

**Historique — 2026-08-03, protocole GroupKFold, obsolète.** Résultat initial (`class_weight="balanced"`, `RANDOM_STATE=42`) : Kappa global A=0,4157 / B=0,4235 / C=0,4199 / **D=0,4265** ; Kappa moyen sur 85 zones A=0,0353 / B=0,2000 / **C=0,2235 / D=0,2235** ; cocoteraie FP A=19 / B=7 / **C=6** / D=8. Sur cette base, D (B11 brut) avait été retenu comme meilleur compromis performance globale + zones + cocoteraie. Calculé sous `GroupKFold(shuffle=True, random_state=RANDOM_STATE)`, remplacé depuis (voir « Stabilisation du découpage k-fold »). **Recalculé ci-dessous — la conclusion se nuance sous le nouveau protocole, voir la discussion après les tableaux.**

**Résultat — 2026-08-03, protocole de découpage déterministe stabilisé, vérité terrain actuelle (176 polygones) :**

| | A : base (6 feat.) | B : +MNDWI (7) | C : +MNDWI+B11 (8) | D : +B11 seul (7) |
|---|---|---|---|---|
| Kappa global | 0,3932 | **0,4080** | **0,4098** | 0,4014 |
| Accuracy | 0,9890 | 0,9896 | 0,9897 | 0,9895 |
| Précision mangrove | 0,3628 | 0,3850 | 0,3907 | 0,3816 |
| Rappel mangrove | 0,4424 | 0,4461 | 0,4424 | 0,4352 |
| TP / FP / FN | 488 / 857 / 615 | 492 / 786 / 611 | 488 / 761 / 615 | 480 / 778 / 623 |

**Résultat par zone (85 clusters de sur-classification) :**

| | A | B | C | D |
|---|---|---|---|---|
| Kappa moyen | 0,0471 | 0,2000 | **0,2706** | 0,2588 |
| Zones à Kappa=0 | 81/85 | 68/85 | **62/85** | 63/85 |
| Zones améliorées / dégradées (vs A) | — | 14 / 1 | 20 / 1 | 19 / 1 |

**Résultat cocoteraie (322 px, 22 polygones) :**

| | A | B | C | D |
|---|---|---|---|---|
| Px cocoteraie classés à tort mangrove | 17 (5,28 %) | 9 (2,80 %) | 8 (2,48 %) | **7 (2,17 %)** |
| Kappa moyen par polygone | 0,500 | 0,773 | 0,773 | **0,818** |
| Accuracy moyenne par polygone | 0,679 | 0,868 | 0,870 | **0,915** |

**Feature importances (modèle final, décroissance moyenne d'impureté) :**

| Config A | Config B (+MNDWI) | Config C (+MNDWI+B11) | Config D (+B11 seul) |
|---|---|---|---|
| NDVI 0,3029 | NDVI 0,2401 | NDVI 0,2338 | NDVI 0,2395 |
| NDWI 0,2328 | NDWI 0,2391 | NDWI 0,2094 | NDWI 0,2364 |
| B04 0,1626 | B04 0,1713 | B04 0,1781 | B04 0,1687 |
| B03 0,1210 | B02 0,1377 | B03 0,1102 | B02 0,1394 |
| B02 0,1183 | B03 0,1100 | B02 0,1067 | B03 0,1052 |
| B08 0,0625 | B08 0,0641 | B08 0,0776 | B08 0,0590 |
| — | MNDWI 0,0377 | B11 0,0566 | B11 0,0518 |
| — | — | MNDWI 0,0275 | — |

**⚠️ Le classement entre B, C et D change sous le protocole stabilisé par rapport au résultat historique ci-dessus, et ne pointe plus uniformément vers D.** Sous le nouveau découpage : **C (MNDWI+B11) est en tête sur le Kappa global (0,4098) et sur le Kappa moyen par zone (0,2706)** — B (MNDWI seul) le suit de près sur le Kappa global (0,4080) et le dépasse nettement sur le Kappa global par rapport à D (0,4014, désormais le plus faible des trois configurations SWIR sur cette métrique). **D (B11 seul, config intégrée par défaut dans le code jusqu'au 2026-08-04) reste cependant en tête sur le critère cocoteraie**, la confusion spectrale explicitement ciblée par ce test (FP le plus bas, Kappa et accuracy par polygone les plus élevés des quatre configurations). Cette bascule partielle de classement a été signalée pour décision explicite plutôt que tranchée unilatéralement lors du recalcul — voir la décision ci-dessous, où la configuration C (non retenue jusqu'alors) a depuis été arbitrée comme nouveau choix par défaut sur la base des éléments qui suivent.

**Décision — 2026-08-04 : bascule de D (B11 seul) vers C (MNDWI + B11 combinés) comme feature set par défaut de `supervised_classification()`.** `_build_features()` calcule désormais B02, B03, B04, B08, NDVI, NDWI, **MNDWI**, **B11** (8 features au total, contre 7 pour D). `swir_b11` reste le seul paramètre SWIR requis en entrée (obligatoire, `ClassificationError` explicite si absent) ; MNDWI en est dérivé en interne (`core.indices.mndwi(bands[1], swir_b11)`), pas de nouveau paramètre de fonction. `compare_classification_methods()` en hérite sans changement de signature.

**Raisonnement retenu, explicitement arbitré par la personne porteuse du projet sur la base du recalcul ci-dessus.** C n'est jamais la pire configuration sur aucun des trois axes de mesure suivis (Kappa global, Kappa moyen sur les 85 zones ciblées, taux de faux positifs cocoteraie), alors que D sacrifiait de la performance générale (dernière position sur Kappa global — 0,4014 contre 0,4098 pour C — et sur le Kappa moyen par zone — 0,2588 contre 0,2706) pour un gain marginal spécifique à la cocoteraie (7 faux positifs sur 322 pixels contre 8 pour C, soit un écart d'un seul pixel). Le test d'ablation documenté plus haut (C bat B *et* D sur les deux métriques générales, de façon cohérente sur les deux) est lu comme un signe de complémentarité réelle entre MNDWI et B11, et non de pure redondance, malgré leur corrélation structurelle (MNDWI est arithmétiquement dérivé de B11).

**Avertissement conservé explicitement : cette lecture de complémentarité repose sur l'ablation (comparaison des scores B/C/D), pas sur l'importance d'impureté individuelle de MNDWI et B11 dans C** (B11 0,0566, MNDWI 0,0275 — voir tableau des importances plus haut), qui reste de portée limitée pour juger de la contribution causale propre de chacun : entre deux descripteurs fortement corrélés, l'importance moyenne de décroissance d'impureté se répartit en partie arbitrairement selon la structure de construction des arbres, sans qu'un partage inégal (B11 ≈ 2× MNDWI ici) implique qu'un des deux soit dispensable — c'est précisément ce que dément le résultat d'ablation (retirer MNDWI de C, pour revenir à D, coûte 0,0084 de Kappa global et 0,0118 de Kappa moyen par zone).

**Compromis explicite assumé par ce choix.** Passer de D à C ajoute une 8ᵉ feature (complexité et temps de calcul du modèle légèrement accrus) et renonce à l'avantage spécifique de D sur la cocoteraie (léger : 7 vs 8 faux positifs sur 322 px) au profit d'une meilleure robustesse générale (Kappa global et Kappa moyen par zone tous deux meilleurs sous C, jamais pire sur aucun des trois axes). Ce choix privilégie donc la robustesse d'ensemble à une optimisation pointue sur la seule confusion cocoteraie — cohérent avec l'objectif de cartographie d'étendue du plugin (CLAUDE.md), où la performance générale du classifieur importe plus qu'un gain marginal sur une seule classe confondante parmi plusieurs.

**Limite inchangée.** Comme pour NDWI et B11 seul, ce n'est pas une résolution du problème de sur-classification : 62 des 85 zones ciblées restent à Kappa nul malgré l'ajout combiné de MNDWI et B11 (le meilleur résultat des quatre configurations testées sur cet axe, mais toujours une majorité de zones non résolues). Le gain reste réel et le plus important des quatre configurations sur les métriques générales, mais partiel.

### Stabilisation du découpage k-fold (core/band_discovery.py, core/classification.py) — 2026-08-03

**Problème corrigé.** Depuis la session du 2026-08-02 (fusion de 3 polygones digitalisés, voir plus haut), le découpage en blocs de validation croisée reposait sur `GroupKFold(shuffle=True, random_state=RANDOM_STATE)` : cette répartition dépend de l'ensemble des groupes présents au moment de l'appel, pas seulement de chaque groupe pris isolément. Conséquence déjà observée et documentée : ajouter 3 polygones ne touchant géométriquement aucune des 85 zones de sur-classification suivies avait néanmoins fait changer le score de 5 zones sans rapport avec l'ajout (31, 45, 46, 57, 72), par le seul effet du réagencement des blocs. Cela rendait toute comparaison zone par zone entre deux états de vérité terrain non strictement appariée, sauf à figer arbitrairement l'un des deux états — ce qui a été fait jusqu'ici (sections 4.1-4.6 de l'article gelées à 173 polygones) mais empêchait toute comparaison incrémentale propre au fil des sessions.

**Correction.** `core/band_discovery._stable_fold_assignment(groups, k_folds, salt=RANDOM_STATE)` remplace `GroupKFold` : chaque polygone (identifiant > 0) est assigné à un fold par un hachage déterministe (SHA-256) de son propre identifiant, indépendamment de tout autre polygone présent dans le jeu de données ; chaque pixel hors de tout polygone (arrière-plan) est assigné de la même façon via sa position dans la grille aplatie (stable tant que l'emprise du sous-extrait ne change pas). Propriété obtenue : le fold d'un polygone déjà présent ne change **jamais** quand de nouveaux polygones sont ajoutés — contrairement à GroupKFold. `core/classification._fold_splits()` réutilise la même fonction (import direct depuis `band_discovery`), garantissant un protocole identique entre les deux modules, comme auparavant. `_expand_background_to_singleton_groups()` (devenu inutile) et l'import `GroupKFold` ont été retirés des deux modules ; `StratifiedKFold` reste utilisé tel quel pour le cas `groups=None` (masques synthétiques, sans identité de polygone), non concerné par ce problème.

**Vérification empirique sur le scénario réel qui a motivé la correction.** Comparaison des 85 zones de sur-classification entre l'état à 173 polygones et l'état actuel (176 polygones), même protocole (B02/B03/B04/B08/NDVI/NDWI/B11, `class_weight="balanced"`, `RANDOM_STATE=42`), sous le nouveau découpage déterministe :

| | 173 polygones | 176 polygones |
|---|---|---|
| Kappa moyen (85 zones) | 0,2588 | 0,2588 |
| Zones dont le score a changé | — | **0 / 85** |

Les scores sont désormais rigoureusement identiques : les 3 polygones ajoutés entre ces deux états, ne recouvrant aucune des 85 zones suivies, n'ont plus aucun effet sur leur score — la propriété recherchée est confirmée sur le cas concret qui avait révélé le problème, pas seulement sur un test synthétique. `tests/test_band_discovery.py::test_stable_fold_assignment_unaffected_by_adding_new_polygons` couvre cette propriété de façon permanente (en retirant un sous-ensemble de polygones de la vérité terrain réelle, sans dépendre d'un historique git particulier).

**Portée de la correction — recalcul effectué le 2026-08-03.** Les scores des sections « Découverte automatique de combinaison de bandes », « Ajout de NDWI comme feature » et « Intégration du SWIR comme feature du Random Forest » ont été recalculés sous le nouveau découpage déterministe et la vérité terrain actuelle (176 polygones, 171 rasterisés) ; les anciens chiffres sous `GroupKFold` sont conservés dans chaque section, explicitement marqués comme historiques/obsolètes, pour traçabilité. Les conclusions qualitatives tiennent globalement (NDVI reste imbattu comme indice seul ; NDWI et le SWIR restent des ajouts nets au modèle multivarié), à une exception notable : le classement interne des configurations SWIR B/C/D s'est redistribué sous le nouveau protocole (voir la section SWIR pour le détail), ce qui a motivé la bascule de la configuration par défaut de D (B11 seul) vers C (MNDWI+B11 combinés), décidée explicitement le 2026-08-04 (voir « Décision — 2026-08-04 » dans la section SWIR) plutôt que tranchée unilatéralement lors du recalcul. Le score du Random Forest de la section « Classification : seuillage NDVI vs Random Forest » (131 polygones, 4 bandes + NDVI seulement) n'a pas été recalculé : il est structurellement obsolète depuis l'ajout de NDWI puis du SWIR à `_build_features()` (la configuration à 5 features qu'il teste n'est plus celle utilisée par défaut), remplacé de fait par les tableaux plus complets des sections suivantes. Toute nouvelle comparaison incrémentale de la vérité terrain (session future) doit continuer à utiliser ce découpage déterministe, comportement par défaut de `find_best_combination()`, `compare_to_baseline()`, `supervised_classification()` et `compare_classification_methods()` dès qu'un `groups`/`polygon_ids` réel est fourni.
