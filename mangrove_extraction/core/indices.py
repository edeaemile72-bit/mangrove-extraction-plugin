"""Indices spectraux de baseline pour la détection de mangrove.

Ces indices (NDVI, NDWI, MNDWI, MVI, CMRI) sont ceux publiés dans la
littérature mangrove ; ils servent de BASELINE de comparaison pour évaluer
le module de découverte automatique de combinaison de bandes développé dans
une session ultérieure (voir CLAUDE.md) — ce ne sont pas la méthode finale
du plugin.

RATIO_B04_B08 et RATIO_B02_B04, à la fin de ce fichier, sont d'une autre
nature : ce ne sont PAS des indices publiés dans la littérature, mais des
candidats originaux issus de l'exploration MTDI Phase 1
(scripts/explore_mtdi_candidates.py) sur les 172 polygones de vérité
terrain de ce projet — voir leur docstring respectif pour le détail de
leur sélection.

Module pur Python (numpy uniquement) : aucune dépendance à qgis.core /
qgis.gui, testable avec pytest sans lancer QGIS. Les fonctions prennent des
tableaux numpy en entrée (le chargement depuis des fichiers est du ressort
de core/preprocessing.py) et retournent des tableaux numpy de même forme
spatiale, en float32.

Aux pixels où le dénominateur d'un indice normalisé (a-b)/(a+b) est nul, la
valeur de l'indice est conventionnellement fixée à 0.0 (valeur neutre)
plutôt que de laisser numpy produire un NaN/inf : ce choix est documenté ici
pour que le résultat reste déterministe et interprétable en aval (classification, seuillage).
"""

import numpy as np


class MissingBandError(Exception):
    """Une bande requise par l'indice (typiquement SWIR B11/B12) n'a pas été fournie."""


def _normalized_difference(a, b):
    """Calcule (a - b) / (a + b) en float32, borné à [-1, 1], sans crash ni warning sur division par zéro."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    numerator = a - b
    denominator = a + b

    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.true_divide(numerator, denominator)

    result = np.where(denominator == 0, np.float32(0.0), result)
    return np.clip(result, -1.0, 1.0).astype(np.float32)


def ndvi(nir, red):
    """NDVI = (B08 - B04) / (B08 + B04) — indice de vigueur végétale (Rouse et al., 1974)."""
    return _normalized_difference(nir, red)


def ndwi(green, nir):
    """NDWI = (B03 - B08) / (B03 + B08) — indice d'eau de surface (McFeeters, 1996)."""
    return _normalized_difference(green, nir)


def mndwi(green, swir=None):
    """MNDWI = (B03 - B11) / (B03 + B11) — NDWI modifié substituant le SWIR au PIR (Xu, 2006).

    Nécessite la bande SWIR B11, à sa résolution native (20 m) ou rééchantillonnée à 10 m
    via core.preprocessing.resample_swir_bands() pour être combinable avec les autres bandes
    R10 — voir METHODOLOGY.md pour le choix de la méthode de rééchantillonnage (bilinéaire)
    et un premier aperçu du pouvoir discriminant de MNDWI sur les classes confondantes
    (cocoteraie, fourré littoral à tendance marécageuse).

    Raises:
        MissingBandError: si swir n'est pas fourni.
    """
    if swir is None:
        raise MissingBandError(
            "MNDWI nécessite la bande SWIR B11 (voir core.preprocessing.resample_swir_bands() "
            "pour la porter sur la grille R10)."
        )
    return _normalized_difference(green, swir)


def mvi(nir, green, swir=None):
    """MVI = (B08 - B03) / (B11 - B03) — Mangrove Vegetation Index (Baloloy et al., 2020).

    Ratio non borné à [-1, 1] par construction (contrairement à NDVI/NDWI/MNDWI) :
    aucun clip n'est appliqué, conformément à sa définition dans la littérature.

    Nécessite la bande SWIR B11 (voir mndwi() ci-dessus pour son obtention à 10 m).
    ATTENTION : dénominateur (SWIR - Vert) proche de zéro sur une partie non négligeable
    des pixels observés sur sample_data/subset/, produisant des valeurs extrêmes et une
    distribution numériquement instable — voir la mise en garde dans METHODOLOGY.md avant
    d'utiliser cet indice pour une comparaison quantitative entre classes.

    Raises:
        MissingBandError: si swir n'est pas fourni.
    """
    if swir is None:
        raise MissingBandError(
            "MVI nécessite la bande SWIR B11 (voir core.preprocessing.resample_swir_bands() "
            "pour la porter sur la grille R10)."
        )

    nir = nir.astype(np.float32)
    green = green.astype(np.float32)
    swir = swir.astype(np.float32)
    numerator = nir - green
    denominator = swir - green

    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.true_divide(numerator, denominator)

    result = np.where(denominator == 0, np.float32(0.0), result)
    return result.astype(np.float32)


def cmri(nir, red, green, swir=None):
    """CMRI = NDVI - MNDWI — Combined Mangrove Recognition Index (Gupta et al., 2018,
    variante utilisant le MNDWI plutôt que le NDWI classique pour renforcer le
    contraste végétation/eau en zone côtière).

    Nécessite la bande SWIR B11 (via MNDWI) — voir mndwi() ci-dessus pour son obtention à 10 m.

    Raises:
        MissingBandError: si swir n'est pas fourni.
    """
    if swir is None:
        raise MissingBandError(
            "CMRI nécessite la bande SWIR B11 (via MNDWI) (voir core.preprocessing.resample_swir_bands() "
            "pour la porter sur la grille R10)."
        )

    result = ndvi(nir, red) - mndwi(green, swir)
    return result.astype(np.float32)


def _ratio(a, b):
    """Calcule a / b en float32, sans crash ni warning sur division par zéro (0.0 par
    convention à dénominateur nul, même choix que _normalized_difference ci-dessus)."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.true_divide(a, b)

    return np.where(b == 0, np.float32(0.0), result).astype(np.float32)


def ratio_b04_b08(red, nir):
    """RATIO_B04_B08 = B04 / B08 — ratio rouge / proche infrarouge.

    Candidat original issu de l'exploration MTDI Phase 1
    (scripts/explore_mtdi_candidates.py, sur les 172 polygones de vérité
    terrain) : le plus important en Random Forest multivarié (features déjà
    établies + candidat) et le plus significatif (Mann-Whitney, p corrigée
    Benjamini-Hochberg < 1e-9) pour distinguer Mangrove de Fourré littoral à
    tendance marécageuse — la principale classe de confusion sur cet axe.
    """
    return _ratio(red, nir)


def ratio_b02_b04(blue, red):
    """RATIO_B02_B04 = B02 / B04 — ratio bleu / rouge.

    Candidat original issu de l'exploration MTDI Phase 1
    (scripts/explore_mtdi_candidates.py, sur les 172 polygones de vérité
    terrain) : le plus significatif (Mann-Whitney, p corrigée
    Benjamini-Hochberg ≈ 1e-5) pour distinguer Mangrove de Cocoteraie — la
    seconde classe de confusion ciblée par MTDI.
    """
    return _ratio(blue, red)
