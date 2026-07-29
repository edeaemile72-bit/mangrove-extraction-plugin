# Mangrove Extraction — Plugin QGIS

Plugin QGIS pour l'extraction automatique des mangroves à partir d'images Sentinel-2 (bandes R10 : B2, B3, B4, B8, avec intégration possible des bandes SWIR B11/B12 rééchantillonnées).

Voir [CLAUDE.md](CLAUDE.md) pour le contexte scientifique et méthodologique du projet, et [METHODOLOGY.md](METHODOLOGY.md) pour le journal des décisions méthodologiques.

## État actuel

Scaffolding initial uniquement : le plugin se charge dans QGIS et affiche un message de confirmation via une entrée de menu. Aucune logique de traitement d'image n'est implémentée pour l'instant.

## Installation pour test dans QGIS

1. Repérer le dossier des plugins QGIS de votre profil utilisateur :
   - Windows : `%APPDATA%\QGIS\QGIS3\profiles\default\python\plugins\`
   - Linux : `~/.local/share/QGIS/QGIS3/profiles/default/python/plugins/`
   - macOS : `~/Library/Application Support/QGIS/QGIS3/profiles/default/python/plugins/`
2. Copier (ou créer un lien symbolique vers) le dossier `mangrove_extraction/` de ce dépôt dans le dossier des plugins repéré ci-dessus.
3. Lancer QGIS, ouvrir **Extensions → Gérer/Installer les extensions → Installées**, et cocher **Mangrove Extraction** pour l'activer.
4. Une entrée **Mangrove Extraction** apparaît dans le menu **Raster**. Cliquer dessus doit afficher le message « Plugin chargé ».

## Développement

La logique métier (indices spectraux, classification, validation) est écrite en Python pur dans `mangrove_extraction/core/`, indépendante de `qgis.core`/`qgis.gui`, afin d'être testable avec `pytest` sans lancer QGIS.

Pour exécuter les tests : `pip install -r requirements-dev.txt` puis `pytest`.

**Dépannage (Windows) :** si une variable d'environnement `PROJ_LIB`/`PROJ_DATA` système pointe vers l'installation PROJ d'un autre logiciel (ex. PostGIS), `rasterio`/`pyogrio` peuvent échouer à résoudre un CRS (`CRSError`). Désactiver ces variables pour la session (`PROJ_LIB= PROJ_DATA= pytest` en shell POSIX) permet à `rasterio` d'utiliser son propre PROJ embarqué.
