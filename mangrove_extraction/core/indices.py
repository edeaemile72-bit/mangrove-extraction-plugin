"""Indices spectraux de baseline pour la détection de mangrove.

Ces indices (NDVI, NDWI, MNDWI, MVI, CMRI) sont ceux publiés dans la
littérature mangrove ; ils servent de BASELINE de comparaison pour évaluer
le module de découverte automatique de combinaison de bandes développé dans
une session ultérieure (voir CLAUDE.md) — ce ne sont pas la méthode finale
du plugin.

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

    Nécessite la bande SWIR B11 (résolution native 20 m), indisponible dans le
    sous-extrait actuel (sample_data/subset/, R10 seulement) : voir METHODOLOGY.md.

    Raises:
        MissingBandError: si swir n'est pas fourni.
    """
    if swir is None:
        raise MissingBandError(
            "MNDWI nécessite la bande SWIR B11, non fournie (indisponible dans le sous-extrait R10 actuel)."
        )
    return _normalized_difference(green, swir)


def mvi(nir, green, swir=None):
    """MVI = (B08 - B03) / (B11 - B03) — Mangrove Vegetation Index (Baloloy et al., 2020).

    Ratio non borné à [-1, 1] par construction (contrairement à NDVI/NDWI/MNDWI) :
    aucun clip n'est appliqué, conformément à sa définition dans la littérature.

    Nécessite la bande SWIR B11, indisponible dans le sous-extrait actuel : voir METHODOLOGY.md.

    Raises:
        MissingBandError: si swir n'est pas fourni.
    """
    if swir is None:
        raise MissingBandError(
            "MVI nécessite la bande SWIR B11, non fournie (indisponible dans le sous-extrait R10 actuel)."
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

    Nécessite la bande SWIR B11 (via MNDWI), indisponible dans le sous-extrait actuel :
    voir METHODOLOGY.md.

    Raises:
        MissingBandError: si swir n'est pas fourni.
    """
    if swir is None:
        raise MissingBandError(
            "CMRI nécessite la bande SWIR B11 (via MNDWI), non fournie (indisponible dans le sous-extrait R10 actuel)."
        )

    result = ndvi(nir, red) - mndwi(green, swir)
    return result.astype(np.float32)
