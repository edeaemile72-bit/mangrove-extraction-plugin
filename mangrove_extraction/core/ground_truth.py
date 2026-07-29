"""Rasterisation de la vérité terrain vectorielle (polygones mangrove / non-mangrove).

Convertit des polygones digitalisés manuellement (champ CLASS_FIELD, valeurs
1=mangrove / 0=non-mangrove) en masque raster binaire aligné pixel à pixel sur
un raster de référence (typiquement une bande de sample_data/subset/), ainsi
qu'un raster d'identifiants de polygone (voir rasterize_polygon_groups) utilisé
par core/band_discovery.py pour un découpage k-fold par groupe (GroupKFold)
plutôt que par pixel individuel.

Module pur Python : rasterio (rasterisation) + pyogrio/shapely (lecture
vectorielle) — aucune dépendance à qgis.core / qgis.gui, testable avec pytest
sans lancer QGIS.
"""

import numpy as np
import rasterio
from pyogrio.raw import read as read_vector
from rasterio.features import rasterize
from shapely import wkb
from shapely.geometry import mapping

# Nom du champ attribut portant la classe (1=mangrove, 0=non-mangrove) dans le
# fichier vectoriel de vérité terrain.
CLASS_FIELD = "Classe"


class GroundTruthError(Exception):
    """Erreur lors de la lecture ou de la rasterisation de la vérité terrain vectorielle."""


def _reference_grid(reference_raster_path):
    with rasterio.open(reference_raster_path) as ref:
        return ref.crs, ref.transform, ref.height, ref.width


def _read_ground_truth_vector(vector_path, ref_crs):
    """Lit et valide le fichier vectoriel de vérité terrain (CRS, champ CLASS_FIELD).

    Returns:
        (geometry_wkb, class_values) : tableau de géométries WKB et tableau entier
        des valeurs CLASS_FIELD, dans le même ordre (une entrée par polygone).

    Raises:
        GroundTruthError: fichier vide, champ CLASS_FIELD absent, valeur non 0/1
            ou nulle, CRS du vecteur incompatible avec ref_crs.
    """
    meta, _index, geometry_wkb, field_data = read_vector(vector_path, force_2d=True)
    fields = list(meta["fields"])

    if len(geometry_wkb) == 0:
        raise GroundTruthError(f"Aucune géométrie trouvée dans '{vector_path}'.")

    if CLASS_FIELD not in fields:
        raise GroundTruthError(
            f"Champ '{CLASS_FIELD}' absent de '{vector_path}' (champs trouvés : {fields})."
        )

    vector_crs = rasterio.crs.CRS.from_user_input(meta["crs"]) if meta["crs"] else None
    if vector_crs is None or vector_crs != ref_crs:
        raise GroundTruthError(
            f"CRS du fichier vectoriel ('{meta['crs']}') incompatible avec celui du "
            f"raster de référence ('{ref_crs}')."
        )

    class_values = field_data[fields.index(CLASS_FIELD)]

    # Un champ entier contenant une valeur nulle serait remonté par pyogrio/GDAL en
    # dtype flottant (NaN) plutôt qu'entier : ce test couvre donc à la fois le typage
    # et l'absence de valeur nulle.
    if not np.issubdtype(class_values.dtype, np.integer):
        raise GroundTruthError(
            f"Le champ '{CLASS_FIELD}' doit être entier et sans valeur nulle "
            f"(type détecté : {class_values.dtype})."
        )

    invalid_values = set(np.unique(class_values)) - {0, 1}
    if invalid_values:
        raise GroundTruthError(
            f"Le champ '{CLASS_FIELD}' doit contenir uniquement les valeurs 0 ou 1 "
            f"(valeur(s) invalide(s) trouvée(s) : {sorted(invalid_values)})."
        )

    return geometry_wkb, class_values


def rasterize_ground_truth(vector_path, reference_raster_path):
    """Rasterise les polygones de vérité terrain sur la grille d'un raster de référence.

    Args:
        vector_path: chemin vers un fichier vectoriel (Shapefile ou GeoPackage) avec un
            champ CLASS_FIELD ("Classe") contenant les valeurs entières 1 (mangrove) ou
            0 (non-mangrove), sans valeur nulle.
        reference_raster_path: chemin vers un raster (ex. une bande de sample_data/subset/)
            dont la grille (dimensions, transform, CRS) sert de référence : le masque
            retourné est aligné pixel à pixel dessus.

    Returns:
        np.ndarray uint8 de forme (height, width) du raster de référence : 1 pour les
        pixels couverts par un polygone Classe=1, 0 ailleurs (Classe=0 ou hors de tout
        polygone).

    Raises:
        GroundTruthError: champ CLASS_FIELD absent, valeur non 0/1 ou nulle, CRS du
            vecteur incompatible avec celui du raster de référence, ou fichier vide.
    """
    ref_crs, ref_transform, ref_height, ref_width = _reference_grid(reference_raster_path)
    geometry_wkb, class_values = _read_ground_truth_vector(vector_path, ref_crs)

    shapes = [
        (mapping(wkb.loads(geom_wkb)), int(class_value))
        for geom_wkb, class_value in zip(geometry_wkb, class_values)
    ]

    mask = rasterize(
        shapes=shapes,
        out_shape=(ref_height, ref_width),
        transform=ref_transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )

    return mask


def rasterize_polygon_groups(vector_path, reference_raster_path):
    """Rasterise un identifiant de polygone unique par pixel, pour un k-fold par groupe.

    Deux pixels voisins issus du même polygone digitalisé sont fortement
    autocorrélés spatialement (réflectance quasi identique) : les répartir
    indépendamment entre train et test d'un même fold surestimerait le pouvoir
    discriminant réel d'une formule (fuite de données). core/band_discovery.py
    utilise ce raster de groupes avec GroupKFold pour garantir que tous les
    pixels d'un même polygone restent dans le même fold.

    Args:
        vector_path: voir rasterize_ground_truth().
        reference_raster_path: voir rasterize_ground_truth().

    Returns:
        np.ndarray int32 de forme (height, width) : 1..N = identifiant de polygone
        (1-based, ordre de lecture du fichier vectoriel), 0 = hors de tout polygone.

    Raises:
        GroundTruthError: mêmes conditions que rasterize_ground_truth().
    """
    ref_crs, ref_transform, ref_height, ref_width = _reference_grid(reference_raster_path)
    geometry_wkb, _class_values = _read_ground_truth_vector(vector_path, ref_crs)

    shapes = [
        (mapping(wkb.loads(geom_wkb)), polygon_id)
        for polygon_id, geom_wkb in enumerate(geometry_wkb, start=1)
    ]

    groups = rasterize(
        shapes=shapes,
        out_shape=(ref_height, ref_width),
        transform=ref_transform,
        fill=0,
        dtype="int32",
        all_touched=False,
    )

    return groups
