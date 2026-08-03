"""Chargement, vérification et rééchantillonnage des bandes Sentinel-2 (R10 et R20).

Module pur Python (rasterio/numpy/GDAL uniquement) : aucune dépendance à
qgis.core / qgis.gui, testable avec pytest sans lancer QGIS.
"""

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

# Seuil au-delà duquel une bande est rejetée pour excès de NoData (proportion de pixels).
MAX_NODATA_FRACTION = 0.5

# Méthode de rééchantillonnage retenue pour porter les bandes R20 (B11, B12, résolution
# native 20 m) sur la grille R10 (10 m) : bilinéaire, pas plus proche voisin ni cubique.
#
# - Plus proche voisin (nearest) est exclu : il duplique chaque pixel source en un bloc de
#   2x2 pixels identiques, introduisant un effet de mosaïque artificiel dans des bandes de
#   réflectance continue. Pour un indice normalisé comme MNDWI, ce blocage crée des paliers
#   discrets à la frontière de chaque pixel R20 d'origine, indépendants de toute variation
#   physique réelle du terrain.
# - Cubique (cubic / cubic_spline) est exclu : ces méthodes peuvent produire un dépassement
#   (overshoot) au voisinage de transitions radiométriques marquées — typiquement la
#   frontière eau/végétation, qui est précisément la zone d'intérêt pour distinguer mangrove
#   et eau libre via MNDWI. Un léger dépassement à cet endroit précis biaiserait l'indice sur
#   les pixels les plus informatifs.
# - Bilinéaire est retenu comme compromis standard pour l'harmonisation de bandes de
#   réflectance continues (pratique usuelle, ex. rééchantillonnage R20->R10 de Sen2Cor/ESA) :
#   il lisse la transition entre pixels source sans les artefacts de blocage du plus proche
#   voisin, et sans le risque de dépassement du cubique sur les bords nets.
#
# Ce choix affecte directement la qualité des indices dérivés du SWIR (MNDWI, MVI, CMRI) :
# voir METHODOLOGY.md pour la justification complète et la maquette d'impact.
RESAMPLING_METHOD = Resampling.bilinear


class BandLoadError(Exception):
    """Erreur lors du chargement ou de la validation d'une bande."""


class AlignmentError(Exception):
    """Les bandes fournies ne partagent pas la même grille (dimensions, CRS, transform)."""


class RasterWriteError(Exception):
    """Erreur lors de l'écriture d'un raster de sortie (ex. résultat de classification)."""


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


def resample_swir_bands(swir_band_paths, reference_raster_path, resampling=RESAMPLING_METHOD):
    """Rééchantillonne des bandes R20 (typiquement B11, B12) sur la grille exacte d'un raster R10.

    Porte chaque bande à la même origine, résolution (10 m) et emprise que le raster de
    référence — même transform, même CRS, même dimensions — de sorte que le résultat soit
    directement combinable avec les bandes R10 déjà chargées (superposable pixel à pixel,
    utilisable avec check_alignment() et stack_bands()).

    Args:
        swir_band_paths: dict {nom_bande: chemin_fichier}, ex. {"B11": "...tif", "B12": "...tif"}.
            Les fichiers source doivent couvrir intégralement l'emprise du raster de référence
            (sans quoi les pixels hors couverture source deviennent NoData après reprojection).
        reference_raster_path: chemin vers un raster R10 (ex. une bande de sample_data/subset/)
            dont la grille (CRS, transform, dimensions) sert de cible.
        resampling: méthode de rééchantillonnage rasterio.warp.Resampling ; RESAMPLING_METHOD
            (bilinéaire) par défaut — voir sa justification en tête de ce module et METHODOLOGY.md.

    Returns:
        dict {nom_bande: {"data": np.ndarray, "crs": CRS, "transform": Affine,
        "width": int, "height": int, "nodata": float|None}} — même structure que load_bands(),
        mais avec la grille du raster de référence plutôt que celle des fichiers source.

    Raises:
        BandLoadError: fichier manquant/illisible, ou plus de MAX_NODATA_FRACTION de pixels du
            résultat rééchantillonné hors de la couverture de la bande source (typiquement un
            signe que reference_raster_path déborde de l'emprise de swir_band_paths).
    """
    with rasterio.open(reference_raster_path) as ref:
        ref_crs = ref.crs
        ref_transform = ref.transform
        ref_width = ref.width
        ref_height = ref.height

    resampled = {}
    for name, path in swir_band_paths.items():
        try:
            with rasterio.open(path) as src:
                src_data = src.read(1)
                src_crs = src.crs
                src_transform = src.transform
                src_nodata = src.nodata
        except rasterio.errors.RasterioIOError as exc:
            raise BandLoadError(f"Bande {name} : impossible d'ouvrir le fichier '{path}' ({exc})") from exc

        destination = np.zeros((ref_height, ref_width), dtype=src_data.dtype)
        reproject(
            source=src_data,
            destination=destination,
            src_transform=src_transform,
            src_crs=src_crs,
            src_nodata=src_nodata,
            dst_transform=ref_transform,
            dst_crs=ref_crs,
            dst_nodata=src_nodata,
            resampling=resampling,
        )

        if src_nodata is not None:
            nodata_fraction = float(np.count_nonzero(destination == src_nodata)) / destination.size
        else:
            nodata_fraction = float(np.count_nonzero(destination == 0)) / destination.size

        if nodata_fraction > MAX_NODATA_FRACTION:
            raise BandLoadError(
                f"Bande {name} ('{path}') rééchantillonnée contient {nodata_fraction:.1%} de pixels "
                f"NoData sur la grille de référence, au-delà du seuil autorisé "
                f"({MAX_NODATA_FRACTION:.0%}) — la bande source ne couvre probablement pas "
                f"intégralement l'emprise de '{reference_raster_path}'."
            )

        resampled[name] = {
            "data": destination,
            "crs": ref_crs,
            "transform": ref_transform,
            "width": ref_width,
            "height": ref_height,
            "nodata": src_nodata,
        }

    return resampled


def save_classification_raster(mask, reference_raster_path, output_path):
    """Écrit un masque de classification en GeoTIFF sur la grille d'un raster de référence.

    Symétrique de load_bands()/resample_swir_bands() : reprend le CRS, la transform et les
    dimensions de reference_raster_path (typiquement l'une des bandes R10 utilisées pour la
    classification) plutôt que de les redériver, garantissant que le fichier écrit reste
    géoréférencé exactement comme les données d'entrée sans étape de reprojection propre.

    Args:
        mask: np.ndarray 2D (hauteur, largeur) — typiquement la sortie de
            core.classification.predict_raster() (uint8, 1=mangrove, 0=non-mangrove).
        reference_raster_path: chemin vers un raster dont la grille (CRS, transform,
            dimensions) sert de référence pour le géoréférencement du fichier écrit.
        output_path: chemin du fichier GeoTIFF à créer (écrasé s'il existe déjà).

    Returns:
        output_path (str), pour un enchaînement direct (ex. chargement dans QGIS).

    Raises:
        RasterWriteError: reference_raster_path illisible, mask de forme incompatible avec
            la grille de référence, ou échec d'écriture (répertoire de sortie invalide,
            permissions).
    """
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise RasterWriteError(f"mask doit être un tableau 2D (hauteur, largeur) ; forme reçue : {mask.shape}.")

    try:
        with rasterio.open(reference_raster_path) as ref:
            ref_crs = ref.crs
            ref_transform = ref.transform
            ref_width = ref.width
            ref_height = ref.height
    except rasterio.errors.RasterioIOError as exc:
        raise RasterWriteError(
            f"Impossible d'ouvrir le raster de référence '{reference_raster_path}' ({exc})"
        ) from exc

    if mask.shape != (ref_height, ref_width):
        raise RasterWriteError(
            f"mask a la forme {mask.shape}, incompatible avec la grille de référence "
            f"({ref_height}, {ref_width})."
        )

    try:
        with rasterio.open(
            output_path,
            "w",
            driver="GTiff",
            height=ref_height,
            width=ref_width,
            count=1,
            dtype=rasterio.uint8,
            crs=ref_crs,
            transform=ref_transform,
            nodata=None,
        ) as dst:
            dst.write(mask.astype(np.uint8), 1)
    except (rasterio.errors.RasterioIOError, OSError) as exc:
        raise RasterWriteError(f"Échec d'écriture du raster '{output_path}' ({exc})") from exc

    return output_path
