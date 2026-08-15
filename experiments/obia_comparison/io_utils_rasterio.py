# -*- coding: utf-8 -*-
"""
Remplacement de core.io_utils (EDEA SegClassify, base osgeo/GDAL) par des
equivalents bases sur rasterio/pyogrio, pour l'environnement de dev
mangrove_extraction qui n'a pas les bindings Python osgeo installes
(installation echouee : Visual C++ Build Tools requis pour compiler gdal
depuis les sources sur Windows).

Ne remplace PAS le code du plugin EDEA SegClassify lui-meme (qui doit
garder osgeo, disponible dans l'environnement Python de QGIS) -- ce fichier
sert uniquement a experiments/obia_comparison/compare_pixel_vs_objet.py.

Signatures et conventions de retour alignees sur core.io_utils d'EDEA
SegClassify (geotransform au format GDAL 6-tuple, projection en WKT) pour
que le reste du script (segmentation, features, classification -- qui ne
dependent pas d'osgeo) fonctionne sans modification.
"""
import numpy as np
import affine
import rasterio
from rasterio.features import rasterize
from pyogrio.raw import read as read_vector
from shapely import wkb
from shapely.geometry import mapping


def read_and_stack_bands_rio(band_paths):
    """Lit plusieurs rasters mono-bande (meme grille, meme emprise) et les
    empile en un tableau (n_bands, H, W), dans l'ordre de band_paths.

    Necessaire pour sample_data/R10m/ (bandes separees : B02_10m_clip.tif,
    B03_10m_clip.tif...), contrairement a sample_data/subset/stack_bandes.tif
    (deja empile).

    Retourne (bands (n_bands, H, W) float32, geotransform, projection, nodata),
    memes conventions que read_raster_bands_rio().

    Raises:
        ValueError: les rasters n'ont pas tous la meme forme (H, W).
    """
    bands_list = []
    ref_shape = None
    ref_gt = None
    ref_proj = None
    ref_nodata = None

    for path in band_paths:
        with rasterio.open(path) as ds:
            arr = ds.read(1).astype(np.float32)
            if ref_shape is None:
                ref_shape = arr.shape
                ref_gt = ds.transform.to_gdal()
                ref_proj = ds.crs.to_wkt() if ds.crs else None
                ref_nodata = ds.nodata
            elif arr.shape != ref_shape:
                raise ValueError(
                    f"Dimensions incoherentes : '{path}' a la forme {arr.shape}, "
                    f"attendu {ref_shape} (d'apres '{band_paths[0]}'). "
                    f"Les bandes doivent etre sur la meme grille (reechantillonnees "
                    f"si necessaire) avant d'etre empilees."
                )
            bands_list.append(arr)

    bands = np.stack(bands_list, axis=0)
    return bands, ref_gt, ref_proj, ref_nodata


def read_raster_bands_rio(path, band_indices=None):
    """Equivalent de core.io_utils.read_raster_bands(), via rasterio.

    Retourne (bands (n_bands, H, W) float32, geotransform (tuple GDAL),
    projection (WKT str ou None), nodata (float ou None)).
    """
    with rasterio.open(path) as ds:
        if band_indices is None:
            band_indices = list(range(1, ds.count + 1))
        bands = ds.read(band_indices).astype(np.float32)
        geotransform = ds.transform.to_gdal()
        projection = ds.crs.to_wkt() if ds.crs else None
        nodata = ds.nodata
    return bands, geotransform, projection, nodata


def write_raster_rio(array, path, geotransform, projection, nodata=None, dtype='int32'):
    """Equivalent de core.io_utils.write_raster(), via rasterio."""
    transform = affine.Affine.from_gdal(*geotransform)
    H, W = array.shape
    profile = {
        'driver': 'GTiff',
        'height': H,
        'width': W,
        'count': 1,
        'dtype': dtype,
        'crs': projection,
        'transform': transform,
        'compress': 'LZW',
    }
    if nodata is not None:
        profile['nodata'] = nodata
    with rasterio.open(path, 'w', **profile) as dst:
        dst.write(array.astype(dtype), 1)


def rasterize_training_layer_categorical_rio(vector_path, class_field, geotransform, projection, width, height):
    """Equivalent de core.io_utils.rasterize_training_layer_categorical()
    (EDEA SegClassify, base osgeo), via pyogrio + rasterio.features.rasterize().

    Pour un champ de classe TEXTE (categoriel), ex. "descriptio" avec des
    valeurs comme "Mangrove", "Cocoteraie", "Fourre littoral"... Construit
    automatiquement une correspondance texte -> code entier (ordre
    alphabetique, deterministe), les codes commencant a 1 -- jamais 0, qui
    reste reserve a "pas d'echantillon" dans core.classification.build_training_table().

    Retourne (training_raster (H, W) int32, mapping {texte: code entier}).

    Raises:
        ValueError: champ absent, aucune valeur non vide, ou couche vide.
    """
    transform = affine.Affine.from_gdal(*geotransform)

    meta, _index, geometry_wkb, field_data = read_vector(vector_path, force_2d=True)
    if len(geometry_wkb) == 0:
        raise ValueError(f"La couche '{vector_path}' ne contient aucune entite.")

    fields = list(meta['fields'])
    if class_field not in fields:
        raise ValueError(
            f"Le champ '{class_field}' n'existe pas dans '{vector_path}'. "
            f"Champs disponibles : {fields}"
        )

    raw_values = field_data[fields.index(class_field)]
    unique_values = sorted({str(v).strip() for v in raw_values if v is not None and str(v).strip()})
    if not unique_values:
        raise ValueError(
            f"Le champ '{class_field}' ne contient aucune valeur non vide."
        )
    class_mapping = {v: i + 1 for i, v in enumerate(unique_values)}

    geometries = [mapping(wkb.loads(g)) for g in geometry_wkb]
    codes = [class_mapping.get(str(v).strip()) if v is not None else None for v in raw_values]

    shapes = [(geom, code) for geom, code in zip(geometries, codes) if code is not None]

    training_raster = rasterize(
        shapes=shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype='int32',
        all_touched=False,
    )

    return training_raster, class_mapping


def rasterize_training_layer_rio(vector_path, class_field, geotransform, projection, width, height):
    """Equivalent (numerique uniquement) de core.io_utils.rasterize_training_layer(),
    via pyogrio + rasterio.features.rasterize().

    Retourne : ndarray (H, W) int32, 0 = pas d'echantillon.

    Raises:
        ValueError: champ absent, champ non entier, ou couche vide.
    """
    transform = affine.Affine.from_gdal(*geotransform)

    meta, _index, geometry_wkb, field_data = read_vector(vector_path, force_2d=True)
    if len(geometry_wkb) == 0:
        raise ValueError(f"La couche '{vector_path}' ne contient aucune entite.")

    fields = list(meta['fields'])
    if class_field not in fields:
        raise ValueError(
            f"Le champ '{class_field}' n'existe pas dans '{vector_path}'. "
            f"Champs disponibles : {fields}"
        )

    values = field_data[fields.index(class_field)]
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(
            f"Le champ '{class_field}' doit etre entier (type detecte : {values.dtype}). "
            f"Un champ texte ne peut pas etre utilise directement pour la classification."
        )

    geometries = [mapping(wkb.loads(g)) for g in geometry_wkb]
    shapes = list(zip(geometries, (int(v) for v in values)))

    training_raster = rasterize(
        shapes=shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype='int32',
        all_touched=False,
    )

    if training_raster.max() == 0:
        raise ValueError(
            f"La rasterisation de '{vector_path}' (champ '{class_field}') n'a produit "
            f"aucun pixel non nul. Verifiez que la couche recouvre bien l'emprise de "
            f"l'image et que les projections correspondent."
        )

    return training_raster


def build_fallback_zone_names(vector_path, max_fields=4):
    """
    Construit un identifiant lisible par zone a partir des champs
    numeriques disponibles dans le fichier (ex. n_pixels, proba_mean),
    pour les cas ou rasterize_error_zones() (mangrove_extraction) retourne
    id_to_attribute=None -- c'est-a-dire quand aucun champ nom/label/id
    reconnu (name, nom, id, label, descriptio, zone) n'existe dans le
    fichier de zones. Plus informatif qu'un simple "?" pour identifier
    quelle zone correspond a quel Kappa dans le resume par zone.
    """
    meta, _index, geometry_wkb, field_data = read_vector(vector_path, force_2d=True)
    fields = list(meta['fields'])
    dtypes = list(meta.get('dtypes', []))

    numeric_fields = []
    for i, (name, dtype) in enumerate(zip(fields, dtypes)):
        if dtype and ('int' in str(dtype) or 'float' in str(dtype)):
            numeric_fields.append((name, i))
    numeric_fields = numeric_fields[:max_fields]

    n_features = len(geometry_wkb)
    names = {}
    for zone_id in range(1, n_features + 1):
        row_idx = zone_id - 1
        if numeric_fields:
            parts = []
            for name, field_idx in numeric_fields:
                value = field_data[field_idx][row_idx]
                if isinstance(value, float):
                    parts.append(f"{name}={value:.3g}")
                else:
                    parts.append(f"{name}={value}")
            names[zone_id] = ", ".join(parts)
        else:
            names[zone_id] = f"zone {zone_id}"
    return names
