# sample_data — Jeu de données d'exemple

## Source

Produit Sentinel-2 **L2A** (réflectance de surface, Copernicus/ESA), tuile MGRS **T31NDH**.

- Nom des fichiers déposés : `T31NDH_20260527T100551_B0x_10m.jp2`
- Date/heure d'acquisition (déduite du nom de produit, horodatage de la prise de vue) : **2026-05-27 à 10:05:51 UTC**
- Résolution native des bandes fournies : 10 m
- CRS : **EPSG:32631 — WGS 84 / UTM zone 31N** (cohérent avec la tuile T31NDH)
- Emprise de la tuile complète : X 399960–509760 m, Y 690240–800040 m (110×110 km), soit environ 2,09°E–3,09°E / 6,24°N–7,24°N (littoral Bénin/Lagos).

**Limite connue :** seuls les fichiers bande individuels (.jp2) ont été déposés, sans le produit SAFE complet ni ses métadonnées (`MTD_MSIL2A.xml`, `MTD_TL.xml`). L'identifiant de produit exact, l'orbite relative et le taux de couverture nuageuse ne sont donc pas vérifiables à partir des seules données présentes ici. À compléter si le produit SAFE complet devient disponible.

**Bandes SWIR (B11/B12, R20) :** disponibles depuis le 2026-08-03 dans `R20m/` (10 bandes : B01-B07, B8A, B11, B12, résolution native 20 m). Deux dépôts antérieurs ont dû être corrigés avant utilisation : le premier ne couvrait pas intégralement l'emprise du sous-extrait R10 (30 m manquants à l'ouest) ; le second couvrait bien l'emprise mais avait des pixels légèrement hors grille (19,96 × 20,0 m au lieu de 20 × 20 m exactement, origine non alignée sur la grille native de la tuile) — corrigé par recalage géométrique (`gdalwarp -tr 20 20 -tap`, plus proche voisin, opération purement géométrique sans altération des valeurs). `core/preprocessing.resample_swir_bands()` porte B11/B12 sur la grille exacte du sous-extrait R10 (rééchantillonnage bilinéaire, choix justifié dans `METHODOLOGY.md`) ; les fichiers rééchantillonnés sont matérialisés dans `subset/` (voir ci-dessous).

## Zone de test (sous-extrait)

Bbox demandée (EPSG:32631) : `xmin=408558.10, ymin=700141.86, xmax=413583.94, ymax=702798.73`

Bbox effectivement découpée, **alignée sur la grille native 10 m de la tuile** (origine 399960, 800040) pour éviter tout ré-échantillonnage : `xmin=408550.0, ymin=700140.0, xmax=413590.0, ymax=702800.0` — soit 504 × 266 pixels (~5,04 × 2,66 km).

Emprise en coordonnées géographiques (WGS84) : environ **2,173°E–2,219°E / 6,333°N–6,358°N**, centre ≈ 2,196°E, 6,346°N. Zone côtière du littoral béninois, entre Ouidah et Cotonou (secteur lagunaire à confirmer avec vérité terrain locale — aucune assertion de nom de site précis à ce stade sans validation).

## Structure

```
sample_data/
├── R10m/                                        # bandes complètes de la tuile (source brute, non versionnées — voir .gitignore)
│   ├── T31NDH_20260527T100551_B02_10m.jp2        # bleu
│   ├── T31NDH_20260527T100551_B03_10m.jp2        # vert
│   ├── T31NDH_20260527T100551_B04_10m.jp2        # rouge
│   └── T31NDH_20260527T100551_B08_10m.jp2        # proche infrarouge
├── R20m/                                         # bandes R20 recadrées sur l'emprise du sous-extrait, versionné (~740 Ko)
│   ├── T31NDH_20260527T100551_B01_20m_clip.tif … B07, B8A, B11, B12
├── subset/                                       # sous-extrait de test, versionné dans git
│   ├── T31NDH_20260527T100551_B02_10m_subset.tif
│   ├── T31NDH_20260527T100551_B03_10m_subset.tif
│   ├── T31NDH_20260527T100551_B04_10m_subset.tif
│   ├── T31NDH_20260527T100551_B08_10m_subset.tif
│   ├── T31NDH_20260527T100551_B11_10m_resampled_subset.tif   # B11 rééchantillonné bilinéaire 20→10 m
│   └── T31NDH_20260527T100551_B12_10m_resampled_subset.tif   # B12 rééchantillonné bilinéaire 20→10 m
└── ground_truth/                                 # vérité terrain digitalisée manuellement, versionnée dans git
    └── Mangrove_AOI.shp (+ .dbf/.shx/.prj/.cpg/.qmd)
```

`R10m/` (≈246 Mo pour les 4 bandes) est exclu du dépôt git (voir `.gitignore`) : trop volumineux pour être versionné et non nécessaire à la reproductibilité, puisque le sous-extrait dans `subset/` suffit pour les tests unitaires du module `core/`. `R20m/` (recadré sur l'emprise du sous-extrait, ~74 Ko/bande) est en revanche assez petit pour être versionné directement.

## Vérification d'alignement et de projection

Vérifié avec GDAL (`gdalinfo -stats`, `gdalsrsinfo`) sur les 4 bandes de `subset/` :

| Bande | Taille (px) | Origine (X, Y) | Pixel | CRS | Min / Max / Moyenne |
|---|---|---|---|---|---|
| B02 | 504 × 266 | 408550.0, 702800.0 | 10 m | EPSG:32631 | 1229 / 9213 / 1708.3 |
| B03 | 504 × 266 | 408550.0, 702800.0 | 10 m | EPSG:32631 | 1248 / 9364 / 1917.5 |
| B04 | 504 × 266 | 408550.0, 702800.0 | 10 m | EPSG:32631 | 1250 / 9794 / 1883.6 |
| B08 | 504 × 266 | 408550.0, 702800.0 | 10 m | EPSG:32631 | 1210 / 8842 / 2724.6 |

Les 4 bandes partagent exactement la même grille (origine, taille, résolution) et le même CRS : elles sont superposables pixel à pixel sans ré-échantillonnage. Aucune valeur nulle/vide constatée.

**Anomalie corrigée en amont de ce sous-extrait :** un premier dépôt de données dans `sample_data/` présentait 3 bandes sur 4 entièrement à zéro et une incohérence de CRS/grille entre B02/B03 (EPSG:32631) et B04/B08 (EPSG:32628, coordonnées incompatibles avec une UTM réelle). Ces fichiers ont été remplacés par le dépôt actuel (format `.jp2`, nommage SAFE standard) avant la découpe ci-dessus.

## Vérité terrain (`ground_truth/`)

`Mangrove_AOI.shp` : **176 polygones** digitalisés manuellement, CRS EPSG:32631 (cohérent avec `subset/`), champ `Classe` (entier, sans valeur nulle) : **61 polygones classe 1 (mangrove)**, **115 polygones classe 0 (non-mangrove)**. `core/ground_truth.rasterize_polygon_groups()` rasterise en complément un identifiant de polygone par pixel, utilisé par `core/band_discovery.py` et `core/classification.py` pour un découpage k-fold **par polygone** (`GroupKFold`) plutôt que par pixel — voir `METHODOLOGY.md`.

`nouveaux_polygones_grappes.shp` : 3 polygones non-mangrove digitalisés le 2026-08-02 (1 fourré littoral à tendance marécageuse, 2 eau), fusionnés dans `Mangrove_AOI.shp` (id 174-176). Conservé séparément pour la traçabilité de la session de digitalisation d'origine — ces 3 entités sont déjà présentes dans `Mangrove_AOI.shp`, ne pas les compter deux fois en cas d'usage combiné des deux fichiers.

**Historique :** trois dépôts antérieurs sous le nom `Mangrove_AOI.shp` ont été remplacés ou enrichis avant d'atteindre l'état actuel — le premier ne contenait ni champ de classe ni polygone non-mangrove (11 polygones) ; le deuxième (28 polygones) a servi à un premier résultat depuis obsolète (protocole de CV par pixel, corrigé depuis en CV par polygone) ; le troisième (131 puis 152 puis 173 polygones) a servi aux résultats successifs de `band_discovery.py` et `classification.py` documentés dans `METHODOLOGY.md`.

**Échantillon dans la fourchette recommandée par Congalton & Green** (50-100+ échantillons par classe) pour une évaluation d'exactitude, mais toujours issu d'une seule tuile et d'une seule date d'acquisition : voir la mise en garde dans `METHODOLOGY.md` sur la portée encore préliminaire, non généralisable à d'autres zones/dates. Voir aussi `METHODOLOGY.md` pour la leçon méthodologique tirée de la digitalisation du 2026-08-02 (précision spatiale requise pour cibler efficacement des clusters de 2-4 pixels, et instabilité du découpage `GroupKFold` lors d'un enrichissement de la vérité terrain).
