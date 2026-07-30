"""Nettoyage morphologique et vectorisation de la sortie brute du classificateur.

Prend en entrée un masque binaire mangrove/non-mangrove déjà produit par
core/classification.py (ex. la prédiction pixel à pixel du Random Forest) et
produit un masque exploitable puis une couche vectorielle géoréférencée, prête
à être chargée dans QGIS. Aucune logique de classification ici — ce module ne
décide jamais qu'un pixel est mangrove, il ne fait que nettoyer/vectoriser une
décision déjà prise en amont.

Module pur Python (numpy + scipy + scikit-image + rasterio pour le raster,
geopandas/shapely/pyogrio pour la sortie vectorielle géoréférencée — la
dépendance la plus proche de "geopandas.GeoDataFrame" demandée par l'appelant),
aucune dépendance à qgis.core / qgis.gui.

Connectivité : remove_small_objects()/fill_holes() raisonnent en 8-connexité
(diagonales incluses) pour regrouper les pixels en objets/trous ; mask_to_vector()
utilise en revanche la connexité 4 par défaut de rasterio.features.shapes(), qui
garantit des polygones simples (non auto-intersectants) lors du traçage de
frontière — ce sont deux étapes différentes (regroupement de pixels vs. extraction
de contour) qui n'ont pas de raison d'utiliser la même convention.
"""

import numpy as np
import geopandas as gpd
from rasterio import features
from scipy import ndimage
from shapely.geometry import shape as shapely_shape
from skimage.morphology import closing, footprint_rectangle, opening
from skimage.morphology import remove_small_objects as _sk_remove_small_objects

# Résolution native des bandes R10 utilisées par ce plugin : 10 m -> chaque pixel
# couvre 10 * 10 = 100 m² au sol.
PIXEL_AREA_M2 = 100.0

# Nombre minimal de pixels connectés (8-connexité) pour qu'un objet mangrove soit
# conservé par remove_small_objects(). Choix justifié empiriquement, pas arbitraire :
# sur sample_data/ground_truth/Mangrove_AOI.shp (131 polygones réels), les polygones
# mangrove rasterisés vont de 2 à 56 px (médiane 14 px, 5 polygones de seulement
# 2 px) — les franges de mangrove peuvent donc être réellement très étroites sur ce
# site. Fixer min_size_px trop haut supprimerait des taches réelles attestées par la
# vérité terrain. DEFAULT_MIN_SIZE_PX = 2 px (= 200 m²) ne supprime donc que les
# pixels strictement isolés (1 px = 100 m², le bruit "sel et poivre" le plus évident
# d'un classificateur pixel à pixel), sans toucher aux petites taches de 2 px et plus
# déjà attestées par la vérité terrain. Voir METHODOLOGY.md.
DEFAULT_MIN_SIZE_PX = 2

# Taille maximale (en pixels) d'un trou entièrement enclavé dans une tache de
# mangrove pour qu'il soit comblé par fill_holes(). Combler un trou enclavé (par
# définition entouré de mangrove de tous côtés) ne peut pas faire disparaître un
# vrai polygone, contrairement à remove_small_objects() : seuil choisi plus
# généreux, 4 px (= 400 m²).
DEFAULT_MAX_HOLE_SIZE_PX = 4

# Taille de l'élément structurant (kernel_size x kernel_size) pour le lissage
# morphologique. 3 (30 m de côté) est le plus petit noyau non trivial : un noyau
# plus grand (5 -> 50 m de côté) risquerait d'effacer complètement les franges
# étroites de 2-3 px observées dans la vérité terrain de ce site (voir ci-dessus).
DEFAULT_KERNEL_SIZE = 3

_CONNECTIVITY_8 = np.ones((3, 3), dtype=np.uint8)


class PostprocessingError(Exception):
    """Erreur lors du nettoyage morphologique ou de la vectorisation du masque."""


def remove_small_objects(mask, min_size_px=DEFAULT_MIN_SIZE_PX):
    """Supprime les objets (groupes de pixels 8-connectés) plus petits que min_size_px.

    Filtre le bruit "sel et poivre" typique d'une classification pixel à pixel
    (pixels isolés classés mangrove au milieu de non-mangrove), sans dépendre de la
    forme des objets conservés.

    Args:
        mask: ndarray binaire 2D (1=mangrove, 0=non-mangrove).
        min_size_px: taille minimale (en pixels connectés) pour qu'un objet soit
            conservé ; voir DEFAULT_MIN_SIZE_PX pour la justification du défaut.

    Returns:
        np.ndarray uint8 de même forme que mask.
    """
    mask_bool = np.asarray(mask).astype(bool)
    if mask_bool.ndim != 2:
        raise PostprocessingError(f"mask doit être un tableau 2D (reçu : {mask_bool.ndim}D).")

    # skimage >= 0.26 remplace min_size (garder taille >= N) par max_size (retirer
    # taille <= N) ; min_size_px - 1 reproduit exactement l'ancienne sémantique
    # ("conserver les objets de taille >= min_size_px").
    cleaned = _sk_remove_small_objects(mask_bool, max_size=min_size_px - 1, connectivity=2)
    return cleaned.astype(np.uint8)


def morphological_smoothing(mask, operation="closing", kernel_size=DEFAULT_KERNEL_SIZE):
    """Lisse les contours du masque par fermeture ou ouverture morphologique.

    La fermeture (closing, par défaut) comble les petites indentations/encoches du
    contour et reconnecte des pixels quasi-adjacents, sans étendre significativement
    la forme générale des taches. L'ouverture (opening) élimine les petites
    excroissances isolées vers l'extérieur. Un noyau carré de kernel_size x
    kernel_size est utilisé (voir DEFAULT_KERNEL_SIZE pour la justification du défaut).

    Args:
        mask: ndarray binaire 2D (1=mangrove, 0=non-mangrove).
        operation: "closing" ou "opening".
        kernel_size: côté de l'élément structurant carré.

    Returns:
        np.ndarray uint8 de même forme que mask.

    Raises:
        PostprocessingError: si operation n'est ni "closing" ni "opening".
    """
    mask_bool = np.asarray(mask).astype(bool)
    footprint = footprint_rectangle((kernel_size, kernel_size))

    if operation == "closing":
        result = closing(mask_bool, footprint)
    elif operation == "opening":
        result = opening(mask_bool, footprint)
    else:
        raise PostprocessingError(f"operation doit valoir 'closing' ou 'opening' (reçu : '{operation}').")

    return result.astype(np.uint8)


def fill_holes(mask, max_hole_size_px=DEFAULT_MAX_HOLE_SIZE_PX):
    """Comble les petits trous entièrement enclavés dans une tache de mangrove.

    Un "trou" est une composante connexe (8-connexité) de non-mangrove qui ne touche
    aucun bord de l'image : elle est donc entièrement entourée de mangrove. Seuls les
    trous enclavés de taille <= max_hole_size_px sont comblés — un trou qui touche le
    bord de l'image fait partie du fond, pas d'une vraie discontinuité interne, et
    n'est jamais comblé quelle que soit sa taille.

    Args:
        mask: ndarray binaire 2D (1=mangrove, 0=non-mangrove).
        max_hole_size_px: taille maximale (en pixels) d'un trou enclavé à combler ;
            voir DEFAULT_MAX_HOLE_SIZE_PX pour la justification du défaut.

    Returns:
        np.ndarray uint8 de même forme que mask (aire >= aire de mask, par construction).
    """
    mask_bool = np.asarray(mask).astype(bool)
    if mask_bool.ndim != 2:
        raise PostprocessingError(f"mask doit être un tableau 2D (reçu : {mask_bool.ndim}D).")

    background_labels, n_labels = ndimage.label(~mask_bool, structure=_CONNECTIVITY_8)

    border_labels = (
        set(np.unique(background_labels[0, :]))
        | set(np.unique(background_labels[-1, :]))
        | set(np.unique(background_labels[:, 0]))
        | set(np.unique(background_labels[:, -1]))
    )
    border_labels.discard(0)

    result = mask_bool.copy()
    component_sizes = np.bincount(background_labels.ravel())
    for label_id in range(1, n_labels + 1):
        if label_id in border_labels:
            continue
        if component_sizes[label_id] <= max_hole_size_px:
            result[background_labels == label_id] = True

    return result.astype(np.uint8)


def mask_to_vector(mask, transform, crs):
    """Vectorise un masque binaire en polygones mangrove géoréférencés.

    Args:
        mask: ndarray binaire 2D (1=mangrove, 0=non-mangrove).
        transform: affine.Affine (ex. rasterio dataset.transform) associée à mask.
        crs: CRS du raster (ex. rasterio dataset.crs), affecté tel quel au GeoDataFrame.

    Returns:
        geopandas.GeoDataFrame (colonnes "classe"=1, "area_m2", "geometry"), un
        polygone (ou multipolygone) par objet mangrove connecté, dans le CRS fourni.
        Vide (0 ligne) si mask ne contient aucun pixel mangrove.
    """
    mask_uint8 = np.asarray(mask).astype(np.uint8)
    if mask_uint8.ndim != 2:
        raise PostprocessingError(f"mask doit être un tableau 2D (reçu : {mask_uint8.ndim}D).")

    geometries = [
        shapely_shape(geom)
        for geom, value in features.shapes(mask_uint8, mask=mask_uint8.astype(bool), transform=transform)
        if value == 1
    ]
    # Un contour issu d'un raster propre est normalement déjà valide ; .buffer(0) est
    # le correctif standard (no-op si déjà valide) au cas où une topologie limite
    # (ex. deux taches ne se touchant qu'en un point) produirait un polygone limite.
    geometries = [geom if geom.is_valid else geom.buffer(0) for geom in geometries]

    return gpd.GeoDataFrame(
        {"classe": [1] * len(geometries), "area_m2": [geom.area for geom in geometries]},
        geometry=geometries,
        crs=crs,
    )


def postprocess_pipeline(raw_mask, transform, crs, min_size_px=None, smoothing=True):
    """Enchaîne le nettoyage morphologique puis la vectorisation, dans l'ordre recommandé.

    Ordre : retire les petits objets parasites -> comble les petits trous internes ->
    lisse les contours (fermeture morphologique) -> vectorise. Combler les trous avant
    de lisser évite que la fermeture morphologique elle-même ne "invente" un comblement
    grossier de trous qui auraient dû être traités par fill_holes() avec son propre
    seuil de taille dédié.

    Args:
        raw_mask: ndarray binaire 2D, sortie brute du classificateur (1=mangrove).
        transform: affine.Affine associée à raw_mask.
        crs: CRS du raster.
        min_size_px: seuil de remove_small_objects() ; DEFAULT_MIN_SIZE_PX si None.
        smoothing: si True (défaut), applique morphological_smoothing() (fermeture,
            DEFAULT_KERNEL_SIZE) après le comblement des trous.

    Returns:
        geopandas.GeoDataFrame — voir mask_to_vector().
    """
    if min_size_px is None:
        min_size_px = DEFAULT_MIN_SIZE_PX

    cleaned = remove_small_objects(raw_mask, min_size_px=min_size_px)
    cleaned = fill_holes(cleaned, max_hole_size_px=DEFAULT_MAX_HOLE_SIZE_PX)

    if smoothing:
        cleaned = morphological_smoothing(cleaned, operation="closing", kernel_size=DEFAULT_KERNEL_SIZE)

    return mask_to_vector(cleaned, transform, crs)
