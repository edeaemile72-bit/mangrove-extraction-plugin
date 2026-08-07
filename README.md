# Mangrove Extraction — Plugin QGIS

Plugin QGIS pour l'extraction automatique des mangroves à partir d'images Sentinel-2 (bandes R10 : B2, B3, B4, B8, avec intégration possible des bandes SWIR B11/B12 rééchantillonnées).

Voir [CLAUDE.md](CLAUDE.md) pour le contexte scientifique et méthodologique du projet, et [METHODOLOGY.md](METHODOLOGY.md) pour le journal des décisions méthodologiques.

## État actuel

Pipeline de classification complet et fonctionnel : chargement/vérification des bandes, indices spectraux, découverte automatique de combinaisons de bandes, classification supervisée (Random Forest, config à 8 descripteurs — B02/B03/B04/B08 + NDVI/NDWI/MNDWI/B11), validation croisée par polygone, post-traitement, et une interface QGIS (dialogue de classification + dialogue de résultats avec export Excel). Voir [METHODOLOGY.md](METHODOLOGY.md) pour l'état détaillé de chaque module et les décisions en cours.

## Installation pour test dans QGIS

1. Repérer le dossier des plugins QGIS de votre profil utilisateur :
   - Windows : `%APPDATA%\QGIS\QGIS3\profiles\default\python\plugins\`
   - Linux : `~/.local/share/QGIS/QGIS3/profiles/default/python/plugins/`
   - macOS : `~/Library/Application Support/QGIS/QGIS3/profiles/default/python/plugins/`
2. Copier (ou créer un lien symbolique vers) le dossier `mangrove_extraction/` de ce dépôt dans le dossier des plugins repéré ci-dessus (ou extraire directement une archive `mangrove_extraction-v*.zip` générée depuis un commit du dépôt).
3. Lancer QGIS, ouvrir **Extensions → Gérer/Installer les extensions → Installées**, et cocher **Mangrove Extraction** pour l'activer.
4. Une icône **Mangrove Extraction** apparaît dans le menu **Extensions** et dans une barre d'outils dédiée. Cliquer dessus ouvre le dialogue de classification.
5. Voir la section « Checklist de test manuel dans QGIS » de [METHODOLOGY.md](METHODOLOGY.md) pour une liste de vérifications à dérouler après toute nouvelle installation — l'interface QGIS n'étant pas testable par `pytest` (dépendance `qgis.gui`), c'est le seul filet de sécurité avant un usage réel.

## Vérité terrain et emprise raster : une contrainte à respecter à chaque exécution

**Le plugin ré-entraîne le modèle à chaque lancement — aucun modèle n'est préchargé ou réutilisé d'une exécution à l'autre.** La couche de vérité terrain sélectionnée dans le dialogue doit donc systématiquement correspondre à la **même zone géographique** que les bandes Sentinel-2 sélectionnées pour ce lancement précis. Un CRS identique entre la vérité terrain et les bandes ne suffit pas à garantir cela : deux couches peuvent partager le même système de référence (ex. EPSG:32631) tout en couvrant des zones totalement disjointes.

Si la vérité terrain sélectionnée ne recouvre pas (ou quasiment pas) l'emprise des bandes, le plugin refuse le calcul **avant** de lancer l'entraînement, avec un message explicite plutôt qu'un échec technique en cours de traitement (voir `core.ground_truth.check_ground_truth_coverage()`, appelée par `ui.controller.run_classification_pipeline()`). Si vous voyez ce message : vérifiez que la couche de vérité terrain chargée correspond bien à la scène Sentinel-2 en cours de traitement, ou digitalisez de nouveaux polygones directement sur cette zone.

## Développement

La logique métier (indices spectraux, classification, validation) est écrite en Python pur dans `mangrove_extraction/core/`, indépendante de `qgis.core`/`qgis.gui`, afin d'être testable avec `pytest` sans lancer QGIS.

Pour exécuter les tests : `pip install -r requirements-dev.txt` puis `pytest`.

**Dépannage (Windows) :** si une variable d'environnement `PROJ_LIB`/`PROJ_DATA` système pointe vers l'installation PROJ d'un autre logiciel (ex. PostGIS), `rasterio`/`pyogrio` peuvent échouer à résoudre un CRS (`CRSError`). Désactiver ces variables pour la session (`PROJ_LIB= PROJ_DATA= pytest` en shell POSIX) permet à `rasterio` d'utiliser son propre PROJ embarqué.
