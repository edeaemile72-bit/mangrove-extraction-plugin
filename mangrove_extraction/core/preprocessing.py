"""Chargement et vérification des bandes Sentinel-2 R10 (B02, B03, B04, B08).

Module pur Python (rasterio/numpy/GDAL uniquement) : aucune dépendance à
qgis.core / qgis.gui, testable avec pytest sans lancer QGIS.
"""

import numpy as np
import rasterio

# Seuil au-delà duquel une bande est rejetée pour excès de NoData (proportion de pixels).
MAX_NODATA_FRACTION = 0.5


class BandLoadError(Exception):
    """Erreur lors du chargement ou de la validation d'une bande."""


class AlignmentError(Exception):
    """Les bandes fournies ne partagent pas la même grille (dimensions, CRS, transform)."""


def load_bands(band_paths):
    """Charge les bandes listées dans band_paths en tableaux numpy.

    Args:
        band_paths: dict {nom_bande: chemin_fichier}, ex. {"B02": "...tif", ...}

    Returns:
        dict {nom_bande: {"data": np.ndarray, "crs": CRS, "transform": Affine,
                           "width": int, "height": int, "nodata": float|None}}

    Raises:
        BandLoadError: fichier manquant, illisible, ou bande vide/entièrement
            NoData au-delà de MAX_NODATA_FRACTION.
    """
    bands = {}
    for name, path in band_paths.items():
        try:
            with rasterio.open(path) as src:
                data = src.read(1)
                crs = src.crs
                transform = src.transform
                width = src.width
                height = src.height
                nodata = src.nodata
        except rasterio.errors.RasterioIOError as exc:
            raise BandLoadError(f"Bande {name} : impossible d'ouvrir le fichier '{path}' ({exc})") from exc

        if data.size == 0:
            raise BandLoadError(f"Bande {name} ('{path}') est vide (taille nulle).")

        if nodata is not None:
            nodata_fraction = float(np.count_nonzero(data == nodata)) / data.size
        else:
            nodata_fraction = float(np.count_nonzero(data == 0)) / data.size

        if nodata_fraction > MAX_NODATA_FRACTION:
            raise BandLoadError(
                f"Bande {name} ('{path}') contient {nodata_fraction:.1%} de pixels NoData, "
                f"au-delà du seuil autorisé ({MAX_NODATA_FRACTION:.0%})."
            )

        bands[name] = {
            "data": data,
            "crs": crs,
            "transform": transform,
            "width": width,
            "height": height,
            "nodata": nodata,
        }

    return bands


def check_alignment(bands):
    """Vérifie que toutes les bandes partagent la même dimension, le même CRS et la même transform.

    Args:
        bands: dict retourné par load_bands().

    Returns:
        True si toutes les bandes sont alignées.

    Raises:
        AlignmentError: si une incohérence de dimension, CRS ou transform est détectée.
    """
    if not bands:
        raise AlignmentError("Aucune bande fournie pour la vérification d'alignement.")

    names = list(bands.keys())
    reference_name = names[0]
    reference = bands[reference_name]

    for name in names[1:]:
        band = bands[name]

        if (band["width"], band["height"]) != (reference["width"], reference["height"]):
            raise AlignmentError(
                f"Dimensions incohérentes : {reference_name} = "
                f"{reference['width']}x{reference['height']}, {name} = {band['width']}x{band['height']}."
            )

        if band["crs"] != reference["crs"]:
            raise AlignmentError(
                f"CRS incohérent : {reference_name} = {reference['crs']}, {name} = {band['crs']}."
            )

        if band["transform"] != reference["transform"]:
            raise AlignmentError(
                f"Transform géospatiale incohérente : {reference_name} = "
                f"{reference['transform']}, {name} = {band['transform']}."
            )

    return True


def stack_bands(bands, order):
    """Empile les bandes chargées dans un tableau 3D (bandes, hauteur, largeur).

    Args:
        bands: dict retourné par load_bands().
        order: liste de noms de bandes définissant l'ordre d'empilement, ex. ["B02", "B03", "B04", "B08"].

    Returns:
        np.ndarray de forme (len(order), hauteur, largeur).

    Raises:
        BandLoadError: si une bande listée dans order est absente de bands.
    """
    missing = [name for name in order if name not in bands]
    if missing:
        raise BandLoadError(f"Bande(s) demandée(s) absente(s) de bands : {', '.join(missing)}.")

    return np.stack([bands[name]["data"] for name in order], axis=0)
