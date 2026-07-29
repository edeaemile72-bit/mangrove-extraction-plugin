# CLAUDE.md — Plugin QGIS : Extraction des mangroves par télédétection Sentinel-2 (R10)

## Contexte du projet

Ce dépôt contient le développement d'un **plugin QGIS** dont l'objectif est d'**extraire automatiquement les mangroves** à partir d'images **Sentinel-2**, en priorité les bandes de résolution 10 m (R10 : B2, B3, B4, B8), avec les bandes SWIR (B11/B12) intégrables après rééchantillonnage depuis 20 m.

Le choix de Sentinel-2 plutôt que de l'imagerie très haute résolution (VHR) est délibéré et définitif pour ce projet : le VHR est coûteux, ce qui nuirait à la reproductibilité et à la diffusion scientifique de l'outil. Sentinel-2 est en accès libre (Copernicus), ce qui permet à n'importe quel chercheur de reproduire les résultats sans barrière financière. Conséquence directe : l'objectif du plugin est la **cartographie d'étendue et le suivi multi-temporel** des mangroves, pas la délinéation fine de canopée individuelle (hors de portée à 10 m de résolution).

Le projet est porté par un géographe télédétectionniste et cartographe. L'exigence n'est pas seulement fonctionnelle : le plugin doit avoir une **portée scientifique** — méthodologie justifiée, résultats validés, code reproductible et documentable pour une éventuelle publication ou présentation à la communauté QGIS/OSGeo.

## Principes de travail à respecter dans toute session

1. **Découpe modulaire.** Travailler module par module : prétraitement → indices spectraux → classification → post-traitement → validation → interface QGIS. Ne pas mélanger plusieurs modules dans une même série de modifications sans validation intermédiaire.

2. **Séparation logique métier / API QGIS.** Toute la logique scientifique (calcul d'indices, classification, validation) doit être écrite en Python pur, indépendante de `qgis.core`/`qgis.gui`, pour être testable avec `pytest` sans lancer QGIS. La couche d'intégration QGIS (widgets, actions de menu, `.ui`) reste une fine couche séparée qui appelle cette logique.

3. **Tests réels, pas de code non vérifié.** Utiliser le jeu de données d'exemple présent dans le dépôt (ou en générer un synthétique réaliste si absent) pour exécuter et valider chaque module avant de passer au suivant.

4. **Git systématique.** Un commit par fonctionnalité stable, avec message explicite sur le choix méthodologique effectué (utile pour la traçabilité scientifique).

5. **Documentation méthodologique en continu.** Pour chaque décision méthodologique (choix d'un indice spectral plutôt qu'un autre, choix du classifieur — seuillage, Random Forest, SVM, OBIA, etc.), consigner brièvement le raisonnement dans un fichier `METHODOLOGY.md` au fur et à mesure, pas a posteriori.

## Rappels méthodologiques du domaine

- Bandes disponibles à 10 m natif : B2 (bleu), B3 (vert), B4 (rouge), B8 (proche infrarouge). SWIR (B11/B12) disponibles à 20 m, à rééchantillonner vers 10 m si utilisées.
- Ne pas se contenter de reconduire un indice publié (NDVI, NDWI, MNDWI, MVI, CMRI) : ces indices servent de **baseline de comparaison**. Le cœur méthodologique du plugin est un module de **découverte automatique de la meilleure combinaison de bandes** (recherche systématique de ratios/différences normalisées sur B2/B3/B4/B8/B11/B12, calibrée sur données de vérité terrain locales, validée par validation croisée pour éviter le surapprentissage sur un seul site).
- Limites connues à 10 m à anticiper dans le code : confusions avec forêts inondées, ombres de canopée, variabilité liée à la marée, hétérogénéité de canopée, effet de mélange spectral intra-pixel (un pixel de 10 m peut couvrir plusieurs classes de couverture).
- Approches de classification à considérer et comparer plutôt qu'imposer d'emblée : seuillage d'indices (classique ou découvert), classification supervisée pixel-based (Random Forest/SVM), segmentation orientée-objet (OBIA), réseau de neurones convolutif léger.
- Validation : matrice de confusion, indice Kappa, précision/rappel par classe — à intégrer comme sortie du plugin, pas comme étape manuelle externe.

## Structure de dépôt attendue (à faire évoluer, pas figée)

```
mangrove_extraction_plugin/
├── mangrove_extraction/            # dossier chargé tel quel par QGIS
│   ├── __init__.py
│   ├── metadata.txt                # doit être directement dans ce dossier pour que QGIS reconnaisse le plugin
│   ├── plugin.py                   # point d'entrée QGIS
│   ├── ui/                         # fichiers .ui et logique d'interface
│   └── core/                       # logique métier pure Python (testable hors QGIS)
│       ├── preprocessing.py
│       ├── indices.py
│       ├── classification.py
│       ├── postprocessing.py
│       └── validation.py
├── tests/
├── sample_data/
├── METHODOLOGY.md
└── README.md
```

`metadata.txt` et `plugin.py` doivent impérativement se trouver au même niveau que `__init__.py`, dans `mangrove_extraction/` — pas à la racine du dépôt. QGIS charge un plugin depuis un unique dossier (celui copié dans `.../python/plugins/`) qui doit contenir directement `metadata.txt` et `__init__.py` ; la racine du dépôt git n'est pas ce dossier.

## Ce qu'il ne faut pas faire

- Ne pas écrire l'ensemble du plugin en une seule session sans point de validation intermédiaire.
- Ne pas coupler la logique de classification à l'API QGIS (ça bloque les tests automatisés).
- Ne pas choisir une méthode de classification sans la justifier par rapport aux alternatives dans `METHODOLOGY.md`.
