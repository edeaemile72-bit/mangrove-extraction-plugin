# Méthodologie — Mangrove Extraction

## Décisions méthodologiques

### Séparation logique métier / API QGIS (core/preprocessing.py)

`core/preprocessing.py` (chargement, vérification d'alignement, empilement des bandes) n'importe que `rasterio`/`numpy`/GDAL, jamais `qgis.core` ni `qgis.gui` : ce choix permet de tester la logique de chargement/validation avec `pytest` en dehors de QGIS (voir `tests/test_preprocessing.py`, exécuté sur les données réelles de `sample_data/subset/`), et de la réutiliser telle quelle dans les futurs modules d'indices/classification sans dépendre du cycle de vie d'un projet QGIS.

### Indices spectraux de baseline (core/indices.py)

`core/indices.py` implémente NDVI, NDWI, MNDWI, MVI et CMRI — les indices publiés dans la littérature mangrove — comme **baseline de comparaison**, pas comme méthode finale : le cœur méthodologique du plugin sera le module de découverte automatique de la meilleure combinaison de bandes (session ultérieure), évalué en le comparant à ces indices classiques plutôt qu'en les remplaçant d'emblée. Comme `preprocessing.py`, ce module n'importe que `numpy` (aucune dépendance `qgis.core`/`qgis.gui`) et prend des tableaux numpy en entrée, pas des chemins de fichiers.

**MNDWI, MVI et CMRI ne sont pas exploitables sur `sample_data/subset/` en l'état** : ce sous-extrait ne contient que les 4 bandes R10 (B02, B03, B04, B08) ; ces trois indices nécessitent la bande SWIR B11 (résolution native 20 m, absente de ce dépôt — voir `sample_data/README.md`). Plutôt que de laisser ces fonctions produire un résultat silencieusement faux (ex. b11 confondu avec une autre bande) ou planter avec une erreur Python générique en cas d'appel sans SWIR, elles lèvent explicitement `MissingBandError` tant qu'un sous-extrait incluant B11 n'aura pas été fourni. NDVI et NDWI restent calculables et testés sur les données réelles disponibles.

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

**Résultat sur vérité terrain réelle, protocole GroupKFold par polygone — 2026-07-30.** `sample_data/ground_truth/Mangrove_AOI.shp` contient désormais **131 polygones digitalisés manuellement** : **61 polygones mangrove** (classe 1) et **70 polygones non-mangrove** (classe 0). Cet effectif se situe dans la fourchette généralement recommandée par Congalton & Green (*Assessing the Accuracy of Remotely Sensed Data*) pour une évaluation d'exactitude par classe (de l'ordre de 50 à 100+ échantillons par classe selon la taille de la zone et le nombre de classes) — un progrès net par rapport aux 28 polygones de la session précédente, mais qui reste **une seule tuile Sentinel-2 à une seule date** (`T31NDH`, 2026-05-27) : voir la mise en garde en fin de section.

Une fois rasterisés sur la grille du sous-extrait (504×266 px) : **1 090 pixels mangrove** et **132 974 pixels non-mangrove** (≈ 0,81 % de la scène).

Résultat de `find_best_combination()` (Bhattacharyya, **GroupKFold 5-fold par polygone**) :

| formule | score moyen | écart-type | AUC moyenne |
|---|---|---|---|
| ND_B02_B04 | 0,777 | 0,050 | 0,723 |
| ND_B02_B08 | 0,748 | 0,146 | 0,084 |
| ND_B03_B04 | 0,550 | 0,093 | 0,846 |
| ND_B02_B03 | 0,289 | 0,069 | 0,351 |

`compare_to_baseline()` (mêmes folds) : NDVI = 0,941 (± 0,177), NDWI = 0,826 (± 0,153), meilleure combinaison découverte (`ND_B02_B04`) = 0,777 (± 0,050). **Sur cette vérité terrain élargie et avec un protocole de CV sans fuite de données, ni la meilleure combinaison découverte ni NDWI ne dépassent le NDVI classique** (écart de −0,164 point de Bhattacharyya) — résultat rapporté tel quel, sans le présenter comme un succès de la découverte automatique. À noter : le classement change par rapport à la session précédente (`ND_B02_B08` était en tête sous CV par pixel, `ND_B02_B04` prend la première place sous CV par polygone) — signe que le score de `ND_B02_B08` sous l'ancien protocole était probablement gonflé par la fuite de données inter-fold, ce qui renforce la pertinence de la correction du protocole plutôt que de l'affaiblir.

**⚠️ Résultat toujours préliminaire, non généralisable au-delà de cette zone.** Bien que l'effectif de polygones (131, dont 61 mangrove) soit désormais dans la fourchette recommandée par Congalton & Green pour une évaluation d'exactitude par classe, ces polygones proviennent d'une **seule tuile et d'une seule date d'acquisition** (littoral béninois, `T31NDH`, 2026-05-27) : ce résultat ne permet donc pas de généraliser à d'autres zones géographiques, saisons ou conditions de marée. Il indique seulement que, sur cet échantillon et cette zone précise, la découverte automatique de combinaison de bandes ne surpasse pas le NDVI classique. Une conclusion scientifique robuste nécessitera des polygones sur plusieurs tuiles/dates avant toute généralisation.

### Classification : seuillage NDVI vs Random Forest (core/classification.py)

`core/classification.py` implémente deux méthodes de classification binaire mangrove/non-mangrove, évaluées avec le **même protocole GroupKFold par polygone** que `core/band_discovery.py` (réutilisation directe de `RANDOM_STATE` et `_expand_background_to_singleton_groups` de `band_discovery.py`, donc le même découpage de folds, aucune fuite supplémentaire introduite) :

- `threshold_classification()` + `find_optimal_threshold()` : seuillage simple d'un indice (NDVI par défaut), seuil optimal choisi par grille (101 valeurs) sur le Kappa de Cohen moyen inter-fold — métrique retenue plutôt que l'exactitude brute car robuste au déséquilibre de classes très marqué de ce jeu de données (≈0,8 % de pixels mangrove), conformément à CLAUDE.md (« indice Kappa » explicitement cité comme sortie de validation attendue).
- `supervised_classification()` : Random Forest (`class_weight="balanced"` pour la même raison de déséquilibre), features = bandes brutes B02/B03/B04/B08 + NDVI, entraîné et évalué par fold (contrairement au seuillage, qui n'a pas de paramètre appris).

**Résultat — 2026-07-30, vérité terrain réelle (131 polygones, protocole GroupKFold 5-fold) :**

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

**Test : ajout de NDWI comme feature supplémentaire.** Hypothèse testée : NDWI (déjà calculé par `core/indices.py`, mais qui n'avait pas dépassé NDVI comme indice autonome dans `core/band_discovery.py`) pourrait apporter un signal complémentaire une fois combiné aux autres bandes dans un modèle multivarié, même sans être meilleur seul. Comparaison sur le même protocole GroupKFold (`class_weight="balanced"` inchangé, `RANDOM_STATE=42`) :

| | Sans NDWI (5 features) | Avec NDWI (6 features) |
|---|---|---|
| Kappa global (hors-échantillon) | 0,4028 | **0,4236** |
| Précision mangrove | 0,369 | 0,388 |
| Rappel mangrove | 0,457 | 0,480 |
| Kappa moyen sur les 85 zones de sur-classification | 0,035 | **0,071** |
| Zones à Kappa = 0 | 82 / 85 | 79 / 85 |
| Zones corrigées / dégradées | — | 3 corrigées, 0 dégradée |

Importance des features du modèle final (Random Forest, 200 arbres) : NDVI 0,303 (1ʳᵉ), **NDWI 0,233 (2ᵉ, devant B04)**, B04 0,163, B03 0,121, B02 0,118, B08 0,063 — NDWI est réellement exploité par le modèle (pas une variable ignorée), et prend surtout de l'importance à B08 (dont elle dérive en partie) et à B04.

### Digitalisation ciblée sur les zones de confusion — leçon méthodologique sur la précision spatiale requise

**Protocole de priorisation.** Les 85 zones de faux positifs à haute confiance (`sample_data/fp_digitizing_guide.gpkg`) ont été triées par `n_pixels` décroissant puis `proba_mean` décroissant, et exportées avec coordonnées précises (`sample_data/digitizing_priority.gpkg`) pour guider une digitalisation manuelle ciblée dans QGIS plutôt que de disperser l'effort sur les 79 zones encore à Kappa nul.

**Résultat — 2026-08-02.** 3 polygones non-mangrove (1 fourré littoral, 2 eau) ont été digitalisés en visant les clusters groupés 63/64/80/81/82, puis fusionnés dans `Mangrove_AOI.shp` (173 → 176 polygones, id 174-176 attribués sans conflit, tous les contrôles de cohérence passés : aucun champ `id`/`descriptio`/`Classe` vide, aucun doublon d'id ni de géométrie, 61 mangrove / 115 non-mangrove).

**Constat inattendu, vérifié géométriquement avant toute conclusion :** aucun des 3 nouveaux polygones ne recouvre effectivement les zones ciblées — écart de 19,6 m (cluster 82, le plus proche) à 85,0 m (cluster 80) par rapport aux buffers de 8-10 m de rayon de ces clusters de 2 à 4 pixels. La digitalisation vise le bon thème et le bon secteur général, mais pas les pixels précis identifiés par le diagnostic. **Leçon méthodologique : à l'échelle de clusters de 2-4 pixels (200-400 m²), la digitalisation manuelle à l'écran dans QGIS nécessite un contrôle de précision explicite (croisement géométrique automatisé polygone/cluster) avant d'évaluer l'effet attendu — un écart de quelques dizaines de mètres, invisible à l'œil à l'échelle d'affichage habituelle, suffit à rendre une digitalisation ciblée inopérante.**

**Effet collatéral sur le score global — instabilité du découpage GroupKFold.** La comparaison directe zone par zone entre l'état à 173 et à 176 polygones (même config de features, mêmes 85 zones) montre un score global en apparence dégradé (79 → 82 zones à Kappa=0, Kappa moyen 0,071 → 0,035), mais ce n'est **pas un effet du contenu des nouveaux polygones** : seuls 5 clusters changent de score (31, 45, 46, 57 : 1→0 ; 72 : 0→1), et aucun ne fait partie des 5 clusters ciblés (tous restés à Kappa=0, inchangés). L'ajout de 3 groupes modifie la répartition en 5 blocs de `GroupKFold` pour l'ensemble des polygones, pas seulement les nouveaux — un simple réagencement du découpage suffit à faire basculer le score de zones non concernées par la modification. Ce point mérite d'être gardé à l'esprit pour toute comparaison future avant/après enrichissement de la vérité terrain : **une comparaison zone par zone strictement appariée (mêmes folds) n'est possible qu'à vérité terrain inchangée** ; dès qu'elle évolue, le score d'une zone peut changer sans qu'aucune donnée pertinente pour cette zone n'ait changé.

**Décision : les 3 polygones sont conservés et intégrés.** Bien qu'ils ne corrigent pas les 5 clusters visés, ce sont des exemples non-mangrove valides (fourré littoral, eau) qui enrichissent légitimement la vérité terrain générale. La digitalisation précise des clusters 63/64/80/81/82 (et des zones prioritaires restantes) reste à faire dans une session ultérieure, avec les coordonnées exactes des centroïdes comme repère plutôt qu'un simple repérage visuel de zone.

**Décision : NDWI intégré par défaut dans `supervised_classification()` (features = B02, B03, B04, B08, NDVI, NDWI).** Gain net et mesuré (+0,021 Kappa global, Kappa moyen sur zones ciblées quasiment doublé), aucune régression observée sur aucune zone. **Limite explicite : ce n'est pas une solution au problème de sur-classification.** 79 des 85 zones spécifiquement identifiées comme sur-classées restent mal classées (Kappa = 0) malgré l'ajout de NDWI — la confusion spectrale mangrove / cocoteraie / fourré littoral marécageux à ces emplacements précis nécessitera soit davantage de vérité terrain digitalisée exactement sur ces zones, soit une approche différente (features supplémentaires de texture, seuil de décision par zone, etc.), pistes non explorées à ce stade.
