"""Rasterisation de vecteurs de vérité terrain et de zones d'analyse.

Convertit des polygones digitalisés manuellement (champ CLASS_FIELD, valeurs
1=mangrove / 0=non-mangrove) en masque raster binaire aligné pixel à pixel sur
un raster de référence (typiquement une bande de sample_data/subset/), ainsi
qu'un raster d'identifiants de polygone (voir rasterize_polygon_groups) utilisé
par core/band_discovery.py pour un découpage k-fold déterministe par groupe
plutôt que par pixel individuel. rasterize_error_zones() applique la même
logique de rasterisation à un usage différent : des zones dessinées librement
par un opérateur (pas la vérité terrain officielle), consommées par
core.validation.evaluate_by_zone().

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

# Nombre minimal de pixels rasterisés (toutes classes confondues) en-deçà duquel la
# vérité terrain est considérée comme ne recouvrant pas (ou négligeablement) l'emprise
# du raster de référence — voir check_ground_truth_coverage(). Un CRS partagé (déjà
# vérifié par _read_ground_truth_vector()) n'empêche pas un recouvrement géométrique nul
# si la vérité terrain et les bandes sélectionnées correspondent à des zones différentes ;
# ce cas produirait sinon un ground_truth_mask/polygon_ids quasi entièrement à zéro, qui
# échoue plus loin dans le pipeline avec une erreur technique peu explicite (ex.
# RandomForestClassifier entraîné sur une seule classe) plutôt qu'avec un message clair.
DEFAULT_MIN_COVERAGE_PIXELS = 10

# Champs candidats (par ordre de priorité, insensible à la casse) pour associer un nom
# lisible à chaque zone dans rasterize_error_zones() — ce vecteur n'a pas de schéma
# imposé (contrairement à CLASS_FIELD pour la vérité terrain), donc pas de nom de champ
# unique garanti : on essaie les conventions les plus courantes plutôt que d'en imposer une.
_ID_FIELD_CANDIDATES = ("name", "nom", "id", "label", "descriptio", "zone")


class GroundTruthError(Exception):
    """Erreur lors de la lecture ou de la rasterisation d'un vecteur (vérité terrain ou zones)."""


def _reference_grid(reference_raster_path):
    with rasterio.open(reference_raster_path) as ref:
        return ref.crs, ref.transform, ref.height, ref.width


def _read_vector_geometries(vector_path):
    """Lit les géométries et attributs bruts d'un fichier vectoriel via pyogrio (2D forcé).

    Partagé par toutes les fonctions rasterize_*() de ce module : c'est la partie
    strictement identique de la lecture (peu importe qu'il s'agisse de vérité terrain
    avec CLASS_FIELD ou d'un vecteur de zones libre) ; chaque fonction appelante ajoute
    ensuite sa propre validation spécifique par-dessus.

    Raises:
        GroundTruthError: fichier vide (aucune géométrie).
    """
    meta, _index, geometry_wkb, field_data = read_vector(vector_path, force_2d=True)

    if len(geometry_wkb) == 0:
        raise GroundTruthError(f"Aucune géométrie trouvée dans '{vector_path}'.")

    return meta, geometry_wkb, field_data


def _to_geojson_geometries(geometry_wkb):
    """Convertit un tableau de géométries WKB (pyogrio) en géométries GeoJSON-like (rasterio.features.rasterize)."""
    return [mapping(wkb.loads(geom_wkb)) for geom_wkb in geometry_wkb]


def _read_ground_truth_vector(vector_path, ref_crs):
    """Lit et valide le fichier vectoriel de vérité terrain (CRS, champ CLASS_FIELD).

    Returns:
        (geometry_wkb, class_values) : tableau de géométries WKB et tableau entier
        des valeurs CLASS_FIELD, dans le même ordre (une entrée par polygone).

    Raises:
        GroundTruthError: fichier vide, champ CLASS_FIELD absent, valeur non 0/1
            ou nulle, CRS du vecteur incompatible avec ref_crs.
    """
    meta, geometry_wkb, field_data = _read_vector_geometries(vector_path)
    fields = list(meta["fields"])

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

    shapes = list(zip(_to_geojson_geometries(geometry_wkb), (int(v) for v in class_values)))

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
    utilise ce raster de groupes (via _stable_fold_assignment()) pour garantir
    que tous les pixels d'un même polygone restent dans le même fold.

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

    shapes = list(zip(_to_geojson_geometries(geometry_wkb), range(1, len(geometry_wkb) + 1)))

    groups = rasterize(
        shapes=shapes,
        out_shape=(ref_height, ref_width),
        transform=ref_transform,
        fill=0,
        dtype="int32",
        all_touched=False,
    )

    return groups


def check_ground_truth_coverage(polygon_ids, min_pixels=DEFAULT_MIN_COVERAGE_PIXELS):
    """Vérifie que la vérité terrain recouvre réellement l'emprise du raster de référence.

    À appeler après rasterize_polygon_groups(), avant tout entraînement : un CRS partagé
    entre le vecteur et le raster (déjà vérifié à la lecture) ne garantit pas que les deux
    couvrent la même zone géographique — une vérité terrain digitalisée sur un autre
    secteur, avec le même CRS, se rasterise silencieusement en un tableau presque
    entièrement à zéro. Sans ce garde-fou, l'échec se manifeste plus loin dans le pipeline
    (ex. RandomForestClassifier entraîné sur une seule classe) avec un message technique
    peu clair pour l'utilisateur final.

    Args:
        polygon_ids: np.ndarray retourné par rasterize_polygon_groups() (0 = hors de tout
            polygone, >0 = identifiant de polygone).
        min_pixels: nombre minimal de pixels rasterisés (toutes classes confondues)
            en-deçà duquel le recouvrement est jugé nul ou négligeable — voir
            DEFAULT_MIN_COVERAGE_PIXELS.

    Raises:
        GroundTruthError: si le nombre de pixels rasterisés est strictement inférieur à
            min_pixels, avec un message actionnable (pas seulement un chiffre).
    """
    n_covered = int(np.count_nonzero(polygon_ids))
    if n_covered < min_pixels:
        raise GroundTruthError(
            "La couche de vérité terrain sélectionnée ne recouvre pas (ou très peu) l'emprise des "
            f"bandes choisies ({n_covered} pixel(s) recouvert(s) sur {np.asarray(polygon_ids).size}, "
            f"seuil minimal {min_pixels}). Vérifiez que vous utilisez une vérité terrain correspondant "
            "à la même zone géographique que vos images, ou digitalisez de nouveaux polygones sur "
            "cette zone."
        )


def _detect_id_field(fields):
    """Cherche, par ordre de priorité dans _ID_FIELD_CANDIDATES, un champ pouvant servir de nom de zone."""
    fields_by_lower_name = {field.lower(): field for field in fields}
    for candidate in _ID_FIELD_CANDIDATES:
        if candidate in fields_by_lower_name:
            return fields_by_lower_name[candidate]
    return None


def rasterize_zone_geometries(geometries, zone_ids, geotransform, shape):
    """Rasterise directement des géométries déjà en mémoire, avec des identifiants fournis par l'appelant.

    Complète rasterize_error_zones() pour les cas où les zones ne proviennent pas
    (encore) d'un fichier vectoriel sur disque — ex. des points bufferisés en cercles
    avec shapely.geometry.Point.buffer() — ou lorsque l'identifiant de zone voulu n'est
    pas la numérotation séquentielle 1..N par ordre de fichier de rasterize_error_zones()
    mais un identifiant déjà porteur de sens à réutiliser tel quel (ex. un cluster_id
    existant, pour pouvoir croiser plus tard le résultat avec sa source).

    Args:
        geometries: liste de géométries, une par zone — shapely (avec __geo_interface__)
            ou GeoJSON-like (dict), tout ce qu'accepte rasterio.features.rasterize.
        zone_ids: liste d'identifiants entiers non nuls, même longueur et même ordre que
            geometries (0 est réservé à "hors de toute zone", ne pas le réutiliser).
        geotransform: affine.Affine décrivant la grille cible.
        shape: tuple (height, width) de la grille cible.

    Returns:
        np.ndarray int32 de forme `shape` : zone_ids fournis là où une géométrie
        recouvre le pixel (en cas de chevauchement, la dernière géométrie de la liste
        gagne — comportement standard de rasterio.features.rasterize), 0 ailleurs.

    Raises:
        GroundTruthError: geometries et zone_ids de longueurs différentes, ou 0 utilisé
            comme identifiant de zone.
    """
    if len(geometries) != len(zone_ids):
        raise GroundTruthError(
            f"geometries ({len(geometries)}) et zone_ids ({len(zone_ids)}) doivent avoir la même longueur."
        )
    if any(zone_id == 0 for zone_id in zone_ids):
        raise GroundTruthError("0 est réservé à 'hors de toute zone' : ne pas l'utiliser comme identifiant de zone.")

    shapes = list(zip(geometries, zone_ids))

    return rasterize(
        shapes=shapes,
        out_shape=shape,
        transform=geotransform,
        fill=0,
        dtype="int32",
        all_touched=False,
    )


def rasterize_error_zones(vector_path, geotransform, shape):
    """Rasterise des polygones de zones d'erreur dessinées librement, un identifiant entier par polygone.

    Contrairement à rasterize_ground_truth()/rasterize_polygon_groups(), ce vecteur
    n'est pas la vérité terrain officielle (aucun champ CLASS_FIELD attendu) : c'est
    une annotation libre, typiquement dessinée a posteriori par un opérateur pour
    délimiter où un classificateur s'est trompé (voir METHODOLOGY.md, diagnostic de
    sur-classification de core/classification.py). Le raster zone_ids produit est
    directement utilisable par core.validation.evaluate_by_zone() pour comparer la
    performance du classificateur zone par zone.

    Cette fonction prend directement une grille cible (geotransform, shape) plutôt
    qu'un raster de référence à ouvrir : le vecteur de zones n'est pas nécessairement
    accompagné d'un raster dédié, et l'appelant a généralement déjà cette grille en
    main (ex. depuis un rasterio dataset déjà ouvert). Le CRS du vecteur n'est donc
    pas revérifié ici (pas de CRS de référence disponible) — contrairement aux autres
    fonctions de ce module, c'est la responsabilité de l'appelant de s'assurer que le
    vecteur de zones est dans le même CRS que la grille décrite par geotransform.

    Args:
        vector_path: chemin vers un fichier vectoriel (Shapefile ou GeoPackage) de
            polygones de zones, dans le même CRS que la grille cible.
        geotransform: affine.Affine décrivant la grille cible (ex. dataset.transform).
        shape: tuple (height, width) de la grille cible.

    Returns:
        (zone_ids, id_to_attribute) :
        - zone_ids: np.ndarray int32 de forme `shape` : 1..N = identifiant de zone
          (1-based, ordre de lecture du fichier), 0 = hors de toute zone d'erreur.
        - id_to_attribute: dict {int: str} associant chaque identifiant de zone à la
          valeur du premier champ trouvé parmi _ID_FIELD_CANDIDATES (name, nom, id,
          label, descriptio, zone — insensible à la casse), ou None si aucun de ces
          champs n'existe dans le fichier.

    Raises:
        GroundTruthError: fichier vectoriel vide (aucune géométrie).
    """
    meta, geometry_wkb, field_data = _read_vector_geometries(vector_path)
    fields = list(meta["fields"])

    geometries = _to_geojson_geometries(geometry_wkb)
    sequential_ids = list(range(1, len(geometry_wkb) + 1))
    zone_ids = rasterize_zone_geometries(geometries, sequential_ids, geotransform, shape)

    id_field = _detect_id_field(fields)
    if id_field is None:
        id_to_attribute = None
    else:
        values = field_data[fields.index(id_field)]
        id_to_attribute = {zone_id: str(value) for zone_id, value in enumerate(values, start=1)}

    return zone_ids, id_to_attribute
