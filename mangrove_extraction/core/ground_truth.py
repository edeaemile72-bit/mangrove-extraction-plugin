"""Rasterisation de la vérité terrain vectorielle (polygones mangrove / non-mangrove).

Convertit des polygones digitalisés manuellement (champ CLASS_FIELD, valeurs
1=mangrove / 0=non-mangrove) en masque raster binaire aligné pixel à pixel sur
un raster de référence (typiquement une bande de sample_data/subset/).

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
    with rasterio.open(reference_raster_path) as ref:
        ref_crs = ref.crs
        ref_transform = ref.transform
        ref_width = ref.width
        ref_height = ref.height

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
