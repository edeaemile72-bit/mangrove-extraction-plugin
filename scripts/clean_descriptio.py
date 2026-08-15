# -*- coding: utf-8 -*-
"""
Nettoyage des doublons de saisie dans le champ "descriptio" de
sample_data/ground_truth/Mangrove_AOI.shp (variantes de casse/orthographe/
accents pour une meme classe reelle : COCOTERAIE/COCOTERAIRE/Cocoteraie,
Sol nu/SolNu, etc.).

Sauvegarde Mangrove_AOI.shp (tous les fichiers associes) vers
Mangrove_AOI_backup_before_cleanup.* AVANT toute modification, puis
reecrit le fichier original avec les valeurs nettoyees (meme schema,
meme CRS, geometries inchangees) via pyogrio.raw (coherent avec
experiments/obia_comparison/io_utils_rasterio.py, deja utilise dans ce
depot pour contourner l'absence d'osgeo/GDAL/fiona sous Windows).

"Ocean" reste volontairement DISTINCT de "Eau" dans ce mapping -- ne pas
fusionner sans validation explicite.
"""
import os
import shutil

from pyogrio.raw import read as read_vector
from pyogrio.raw import write as write_vector

GROUND_TRUTH_DIR = r"C:\Users\HP\mangrove_extraction_plugin\sample_data\ground_truth"
VECTOR_PATH = os.path.join(GROUND_TRUTH_DIR, "Mangrove_AOI.shp")
BACKUP_PATH = os.path.join(GROUND_TRUTH_DIR, "Mangrove_AOI_backup_before_cleanup.shp")
CLASS_FIELD = "descriptio"

# Extensions associees a un shapefile ESRI (toutes ne sont pas forcement
# presentes selon le fichier -- copiees seulement si elles existent).
SHAPEFILE_EXTENSIONS = [".shp", ".shx", ".dbf", ".prj", ".cpg", ".qmd"]

MAPPING = {
    'COCOTERAIE': 'Cocoteraie', 'COCOTERAIRE': 'Cocoteraie', 'Cocoteraie': 'Cocoteraie',
    'Eau': 'Eau',
    'Eau (corrige - anciennement Fourre littoral, verifie eau sur Sentinel-2)': 'Eau',
    'Fourré littoral à tendance marécageuse': 'Fourré littoral à tendance marécageuse',
    'fourré littoral à tendance marécageuse': 'Fourré littoral à tendance marécageuse',
    'Mangrove': 'Mangrove',
    'MOSAIQUE DE VEGETATION': 'Mosaique de vegetation',
    'Mosaique de vegetaion': 'Mosaique de vegetation',
    'Mosaique de vegetation': 'Mosaique de vegetation',
    'Océan': 'Océan',
    'Route bitumée': 'Route bitumée',
    'Sable côtier': 'Sable côtier',
    'Sol nu': 'Sol nu', 'SolNu': 'Sol nu',
    'Zone habitée': 'Zone habitée',
}


def backup_shapefile(vector_path, backup_path):
    src_base, _ = os.path.splitext(vector_path)
    dst_base, _ = os.path.splitext(backup_path)
    copied = []
    for ext in SHAPEFILE_EXTENSIONS:
        src = src_base + ext
        if os.path.exists(src):
            dst = dst_base + ext
            shutil.copy2(src, dst)
            copied.append(dst)
    return copied


def main():
    print(f"Sauvegarde de '{VECTOR_PATH}' vers '{BACKUP_PATH}' (avant toute modification)...")
    copied = backup_shapefile(VECTOR_PATH, BACKUP_PATH)
    for path in copied:
        print(f"  copie : {path}")

    print(f"\nLecture de '{VECTOR_PATH}'...")
    meta, _index, geometry_wkb, field_data = read_vector(VECTOR_PATH)
    fields = list(meta['fields'])
    field_idx = fields.index(CLASS_FIELD)
    values = field_data[field_idx]

    n_modified = 0
    unrecognized = set()
    for i, original in enumerate(values):
        if original is None:
            continue
        if original not in MAPPING:
            unrecognized.add(original)
            continue
        cleaned = MAPPING[original]
        if cleaned != original:
            values[i] = cleaned
            n_modified += 1

    print(f"\nReecriture de '{VECTOR_PATH}' (memes schema/CRS, geometries inchangees)...")
    write_vector(
        VECTOR_PATH,
        geometry_wkb,
        field_data,
        fields,
        geometry_type=meta['geometry_type'],
        crs=meta['crs'],
        driver='ESRI Shapefile',
        encoding=meta.get('encoding'),
    )

    print(f"\n{n_modified} entite(s) modifiee(s) sur {len(values)}.")
    if unrecognized:
        print(f"\nATTENTION : {len(unrecognized)} valeur(s) de '{CLASS_FIELD}' rencontree(s) "
              f"NE SONT PAS dans le mapping (laissees telles quelles) :")
        for v in sorted(unrecognized):
            print(f"  {v!r}")
    else:
        print("Aucune valeur non reconnue : toutes les valeurs du champ etaient dans le mapping.")


if __name__ == "__main__":
    main()
