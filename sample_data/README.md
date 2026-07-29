# sample_data — Jeu de données d'exemple

## Source

Produit Sentinel-2 **L2A** (réflectance de surface, Copernicus/ESA), tuile MGRS **T31NDH**.

- Nom des fichiers déposés : `T31NDH_20260527T100551_B0x_10m.jp2`
- Date/heure d'acquisition (déduite du nom de produit, horodatage de la prise de vue) : **2026-05-27 à 10:05:51 UTC**
- Résolution native des bandes fournies : 10 m
- CRS : **EPSG:32631 — WGS 84 / UTM zone 31N** (cohérent avec la tuile T31NDH)
- Emprise de la tuile complète : X 399960–509760 m, Y 690240–800040 m (110×110 km), soit environ 2,09°E–3,09°E / 6,24°N–7,24°N (littoral Bénin/Lagos).

**Limite connue :** seuls les fichiers bande individuels (.jp2) ont été déposés, sans le produit SAFE complet ni ses métadonnées (`MTD_MSIL2A.xml`, `MTD_TL.xml`). L'identifiant de produit exact, l'orbite relative et le taux de couverture nuageuse ne sont donc pas vérifiables à partir des seules données présentes ici. À compléter si le produit SAFE complet devient disponible.

**Bandes SWIR (B11/B12, R20) :** absentes de ce dépôt — aucun dossier `R20m/` n'a été fourni. Le plugin devra donc, pour l'instant, se limiter aux 4 bandes R10 pour ce jeu de test ; l'intégration SWIR (avec rééchantillonnage 20 m → 10 m) sera traitée dans une session ultérieure si des bandes R20 sont ajoutées.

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
├── subset/                                       # sous-extrait de test, versionné dans git (~1,2 Mo)
│   ├── T31NDH_20260527T100551_B02_10m_subset.tif
│   ├── T31NDH_20260527T100551_B03_10m_subset.tif
│   ├── T31NDH_20260527T100551_B04_10m_subset.tif
│   └── T31NDH_20260527T100551_B08_10m_subset.tif
└── ground_truth/                                 # vérité terrain digitalisée manuellement, versionnée dans git
    └── Mangrove_AOI.shp (+ .dbf/.shx/.prj/.cpg/.qmd)
```

`R10m/` (≈246 Mo pour les 4 bandes) est exclu du dépôt git (voir `.gitignore`) : trop volumineux pour être versionné et non nécessaire à la reproductibilité, puisque le sous-extrait dans `subset/` suffit pour les tests unitaires du module `core/`. Seul `subset/` est suivi par git.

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

`Mangrove_AOI.shp` : 28 polygones digitalisés manuellement, CRS EPSG:32631 (cohérent avec `subset/`), champ `Classe` (entier, sans valeur nulle) : **11 polygones classe 1 (mangrove)**, **17 polygones classe 0 (non-mangrove** : cocoteraie, fourré littoral marécageux, océan, plan d'eau, route bitumée, sable côtier, sol nu, zone habitée). Rasterisé sur la grille de `subset/` via `core/ground_truth.rasterize_ground_truth()` (voir `METHODOLOGY.md`) : 195 pixels mangrove / 133 869 non-mangrove.

**Historique :** un premier dépôt sous ce même nom de fichier ne contenait ni champ de classe ni polygone non-mangrove (11 polygones, tous étiquetés "Mangrove" via un champ `descriptio`) — remplacé par le dépôt actuel avant toute utilisation.

**Échantillon encore limité** (11 polygones mangrove sur une seule tuile) : voir la mise en garde dans `METHODOLOGY.md` sur la portée préliminaire, non généralisable, des résultats de `core/band_discovery.py` obtenus avec cette vérité terrain.
