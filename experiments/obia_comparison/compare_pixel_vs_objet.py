# -*- coding: utf-8 -*-
"""
Script exploratoire : classification par OBJET (segmentation EDEA SegClassify)
sur le sous-extrait Sentinel-2 de mangrove_extraction, evaluee avec le meme
protocole zone par zone que la classification pixel deja etablie.

Documente dans : journal_technique_combinaison_segmentation_mangrove.docx
Principe methodologique : voir la section "Objectif" de ce journal.

POINT METHODOLOGIQUE A VERIFIER : rasterize_ground_truth() utilise un champ
nomme "Classe" (0/1) sur Mangrove_AOI.shp -- distinct du champ texte
"descriptio" (categoriel : "Mangrove", "Cocoteraie", "Fourre littoral"...)
utilise pour l'entrainement RF objet. Les deux coexistent sur le meme
fichier sans conflit. La verite terrain binaire ainsi obtenue provient des
MEMES polygones que ceux utilises pour entrainer le RF objet (pas de jeu
de test tenu a l'ecart) : la comparaison reste donc optimiste tant
qu'aucun protocole hors-echantillon (ex. GroupKFold par polygone, comme
dans mangrove_extraction/core/band_discovery.py) n'est applique ici.

PREREQUIS D'ENVIRONNEMENT : ce script combine core/ de mangrove_extraction
(rasterio/pyogrio/shapely) et core/ de EDEA_SegClassify (segmentation.py,
features.py, classification.py -- sans dependance GDAL, importables tels
quels). Les fonctions d'E/S d'EDEA_SegClassify (core/io_utils.py) dependent
d'osgeo/GDAL, indisponible dans cet environnement de dev (installation
echouee : necessite Visual C++ Build Tools sous Windows) -- remplacees ici
par des equivalents rasterio/pyogrio (io_utils_rasterio.py, meme dossier
que ce script). Le plugin EDEA SegClassify lui-meme, dans QGIS, continue
d'utiliser osgeo sans changement -- ce remplacement ne concerne que ce
script d'experimentation.
"""
import os
import sys
import importlib.util
import numpy as np

# ---------------------------------------------------------------- Chemins
EDEA_SEGCLASSIFY_ROOT = r"C:\Projets\EDEA_SegClassify"

# Depot mangrove_extraction : core/ est A L'INTERIEUR du sous-dossier
# mangrove_extraction/ (pas a la racine du depot), alors que sample_data/
# reste a la racine du depot.
MANGROVE_REPO_ROOT = r"C:\Users\HP\mangrove_extraction_plugin"
MANGROVE_CORE_ROOT = os.path.join(MANGROVE_REPO_ROOT, "mangrove_extraction")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # io_utils_rasterio.py


def _load_package(unique_name, package_dir):
    """Charge un package Python (dossier avec __init__.py) sous un nom
    unique dans sys.modules, sans passer par sys.path -- indispensable ici
    car EDEA_SegClassify/core/ et mangrove_extraction/core/ portent tous
    les deux le nom 'core' : les inserer tous les deux dans sys.path fait
    que le second ecrase le premier (import core.xxx resout alors vers le
    mauvais package). Les imports relatifs internes au package (from
    .autre_module import ...) continuent de fonctionner normalement grace
    a submodule_search_locations.
    """
    init_path = os.path.join(package_dir, "__init__.py")
    spec = importlib.util.spec_from_file_location(
        unique_name, init_path, submodule_search_locations=[package_dir]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = module
    spec.loader.exec_module(module)
    return module


_load_package("edea_core", os.path.join(EDEA_SEGCLASSIFY_ROOT, "core"))
_load_package("mangrove_core", os.path.join(MANGROVE_CORE_ROOT, "core"))

# Zone d'etude reelle (littoral Ouidah-Cotonou), clippee, sur laquelle le
# diagnostic des ~85 zones de confusion a ete etabli -- contrairement a
# sample_data/subset/ (trop petit : seulement 2/85 zones y tombent
# geographiquement, comparaison non valide). Pas de stack_bandes.tif tout
# pret ici : les bandes sont separees, empilees a la volee par
# read_and_stack_bands_rio().
R10M_DIR = os.path.join(MANGROVE_REPO_ROOT, "sample_data", "R10m")
BAND_PATHS = [
    os.path.join(R10M_DIR, "T31NDH_20260527T100551_B02_10m_clip.tif"),
    os.path.join(R10M_DIR, "T31NDH_20260527T100551_B03_10m_clip.tif"),
    os.path.join(R10M_DIR, "T31NDH_20260527T100551_B04_10m_clip.tif"),
    os.path.join(R10M_DIR, "T31NDH_20260527T100551_B08_10m_clip.tif"),
]
TRAINING_VECTOR = os.path.join(MANGROVE_REPO_ROOT, "sample_data", "ground_truth", "Mangrove_AOI.shp")
# Fichier des ~85 zones de confusion deja caracterisees (confirme par
# verification manuelle du nombre d'entites), utilise par
# rasterize_error_zones() pour produire zone_ids.
ZONES_VECTOR = os.path.join(MANGROVE_REPO_ROOT, "sample_data", "fp_digitizing_guide.gpkg")

# Champ de classe TEXTE (categoriel), deja rempli avec les noms de classe
# ("Mangrove", "Cocoteraie", "Fourre littoral"...) -- rasterise via
# rasterize_training_layer_categorical_rio(), qui construit automatiquement
# la correspondance texte -> code entier (codes a partir de 1, jamais 0).
CLASS_FIELD = "descriptio"

# Parametres de segmentation a tester (TODO #3 du journal : sensibilite au scale)
SCALES_TO_TEST = [100, 170, 250]

OUTPUT_DIR = os.path.join(MANGROVE_REPO_ROOT, "experiments", "obia_comparison", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    # -------------------------------------------------- imports (core/ purs)
    import affine
    from io_utils_rasterio import (
        read_and_stack_bands_rio, write_raster_rio, rasterize_training_layer_categorical_rio,
        build_fallback_zone_names,
    )
    from edea_core.segmentation import multiresolution_segmentation
    from edea_core.features import compute_object_features
    from edea_core.classification import build_training_table, train_and_classify, classes_to_raster

    # mangrove_extraction/core/ : rasterio/pyogrio/shapely (dependances
    # differentes de celles d'EDEA_SegClassify, cf. avertissement en tete
    # de fichier).
    from mangrove_core.ground_truth import (
        rasterize_ground_truth, rasterize_error_zones, rasterize_polygon_groups,
    )
    from mangrove_core.validation import evaluate_by_zone
    from sklearn.model_selection import GroupKFold

    print("Lecture et empilement des bandes R10m (B02, B03, B04, B08)...")
    bands, gt, proj, nodata = read_and_stack_bands_rio(BAND_PATHS)
    H, W = bands.shape[1], bands.shape[2]
    print(f"  Image : {bands.shape[0]} bandes, {H}x{W} px, nodata={nodata}")

    print("Rasterisation de la verite terrain multi-classe (champ 'descriptio', pour l'entrainement RF)...")
    training_raster, class_mapping = rasterize_training_layer_categorical_rio(
        TRAINING_VECTOR, CLASS_FIELD, gt, proj, W, H
    )
    n_train_px = int((training_raster > 0).sum())
    print(f"  {n_train_px} pixels d'entrainement rasterises")
    print(f"  correspondance texte -> code : {class_mapping}")

    if "Mangrove" not in class_mapping:
        raise ValueError(
            f"'Mangrove' introuvable dans les valeurs de '{CLASS_FIELD}' "
            f"(valeurs trouvees : {list(class_mapping.keys())}). Verifiez "
            f"l'orthographe exacte dans le shapefile."
        )
    mangrove_class_code = class_mapping["Mangrove"]
    print(f"  code retenu pour 'Mangrove' : {mangrove_class_code}")

    print("Rasterisation de la verite terrain binaire officielle (champ 'Classe', pour l'evaluation)...")
    # BAND_PATHS[0] sert de raster de reference (grille identique aux 4
    # bandes empilees) : rasterize_ground_truth() n'a besoin que de la
    # geometrie de grille (transform/shape/crs), pas du contenu des pixels.
    y_true_full = rasterize_ground_truth(TRAINING_VECTOR, BAND_PATHS[0])
    print(f"  {int(y_true_full.sum())} pixels mangrove (Classe=1) sur {y_true_full.size} pixels")

    print("Rasterisation des zones de confusion (fp_digitizing_guide.gpkg)...")
    transform = affine.Affine.from_gdal(*gt)
    zone_ids_full, zone_names = rasterize_error_zones(ZONES_VECTOR, transform, (H, W))
    n_zones = len(set(zone_ids_full.flatten().tolist()) - {0})
    print(f"  {n_zones} zones detectees")
    if zone_names is None:
        zone_names = build_fallback_zone_names(ZONES_VECTOR)
        print("  aucun champ nom/label trouve dans le fichier de zones : "
              "identifiants de repli generes a partir des champs numeriques disponibles.")

    print("Rasterisation des identifiants de polygone (pour le GroupKFold objet)...")
    group_id_raster = rasterize_polygon_groups(TRAINING_VECTOR, BAND_PATHS[0])

    results_by_scale = {}

    for scale in SCALES_TO_TEST:
        print(f"\n=== scale={scale} ===")

        print("  Segmentation multi-resolution...")
        labels = multiresolution_segmentation(
            bands, scale=scale, shape_index=0.2, compactness_index=0.8, nodata=nodata
        )
        n_objects = int(labels.max())
        print(f"    {n_objects} objets")

        print("  Calcul des features par objet (spectral + forme)...")
        object_ids, feature_matrix, feature_names = compute_object_features(bands, labels)

        print("  Construction de la table d'entrainement (vote majoritaire par objet)...")
        X_train, y_train, trained_ids = build_training_table(
            object_ids, feature_matrix, labels, training_raster
        )
        print(f"    {len(trained_ids)} objets entraines")

        print("  Classification Random Forest complete (class_weight=None)...")
        predicted, score, importances, clf = train_and_classify(
            object_ids, feature_matrix, X_train, y_train, class_weight=None
        )
        print(f"    score OOB/CV (optimiste, tous objets entraines vus a l'entrainement) : {score:.3f}")

        top_idx = np.argsort(importances)[::-1][:5]
        print("    features les plus discriminantes :",
              ", ".join(f"{feature_names[i]} ({importances[i]:.2f})" for i in top_idx))

        print("  GroupKFold par polygone (protocole hors-echantillon, cf. TODO du journal)...")
        object_groups = {}
        for oid in trained_ids:
            mask = labels == oid
            group_values = group_id_raster[mask]
            group_values = group_values[group_values > 0]
            if len(group_values) == 0:
                object_groups[oid] = -1
            else:
                vals, counts = np.unique(group_values, return_counts=True)
                object_groups[oid] = int(vals[np.argmax(counts)])
        groups_array = np.array([object_groups[oid] for oid in trained_ids])

        n_unique_groups = len(set(groups_array.tolist()))
        n_splits = min(5, n_unique_groups)
        print(f"    {n_unique_groups} polygones distincts parmi les {len(trained_ids)} objets entraines "
              f"-> {n_splits} folds")

        oof_predicted = {}
        oof_correct = 0
        if n_splits >= 2:
            gkf = GroupKFold(n_splits=n_splits)
            for train_idx, test_idx in gkf.split(X_train, y_train, groups=groups_array):
                X_tr, y_tr = X_train[train_idx], y_train[train_idx]
                X_te = X_train[test_idx]
                test_ids_fold = np.asarray(trained_ids)[test_idx]
                fold_predicted, _, _, _ = train_and_classify(
                    test_ids_fold, X_te, X_tr, y_tr, class_weight=None
                )
                for oid, pred, true_cls in zip(test_ids_fold, fold_predicted, y_train[test_idx]):
                    oof_predicted[oid] = pred
                    if pred == true_cls:
                        oof_correct += 1
            oof_accuracy = oof_correct / len(oof_predicted) if oof_predicted else float("nan")
            print(f"    {len(oof_predicted)} objets avec prediction hors-echantillon, "
                  f"accuracy OOF (objets entraines) : {oof_accuracy:.3f}")
        else:
            print("    Pas assez de polygones distincts (< 2) pour un GroupKFold -- "
                  "predictions in-sample conservees pour ce scale (biais optimiste non corrige).")

        # Remplace, la ou disponible, la prediction in-sample par la version
        # hors-echantillon (GroupKFold) -- les objets non entraines gardent
        # la prediction du modele complet (aucun risque de fuite : jamais vus
        # a l'entrainement de toute facon).
        predicted_dict = dict(zip(object_ids, predicted))
        predicted_dict.update(oof_predicted)
        predicted_final = np.array([predicted_dict[oid] for oid in object_ids])

        class_raster = classes_to_raster(object_ids, predicted_final, labels)
        out_path = os.path.join(OUTPUT_DIR, f"classification_objet_scale{scale}.tif")
        write_raster_rio(class_raster, out_path, gt, proj, nodata=0, dtype='int32')
        print(f"    raster ecrit : {out_path}")

        print("  Evaluation zone par zone (protocole evaluate_by_zone, comparable au pixel)...")
        y_pred_binary = (class_raster == mangrove_class_code).astype(int).ravel()
        y_true_binary = y_true_full.astype(int).ravel()
        zone_ids_flat = zone_ids_full.ravel()

        zone_result = evaluate_by_zone(y_true_binary, y_pred_binary, zone_ids_flat)
        worst_5 = zone_result["summary"][:5]
        print(f"    {len(zone_result['summary'])} zones evaluees. 5 pires (Kappa croissant) :")
        for entry in worst_5:
            zname = zone_names.get(entry["zone_id"], f"zone {entry['zone_id']}")
            print(f"      zone {entry['zone_id']} ({zname}) : "
                  f"Kappa={entry['cohen_kappa']:.3f}, accuracy={entry['accuracy']:.3f}, "
                  f"n_pixels={entry['n_pixels']}")

        results_by_scale[scale] = {
            "n_objects": n_objects,
            "score": score,
            "class_raster_path": out_path,
            "zone_result": zone_result,
        }

    print("\n=== Resume ===")
    for scale, res in results_by_scale.items():
        mean_kappa = np.mean([e["cohen_kappa"] for e in res["zone_result"]["summary"]])
        n_zero_kappa = sum(1 for e in res["zone_result"]["summary"] if e["cohen_kappa"] == 0.0)
        n_zones_total = len(res["zone_result"]["summary"])
        print(f"  scale={scale} : {res['n_objects']} objets, score RF={res['score']:.3f}, "
              f"Kappa moyen (zones)={mean_kappa:.3f}, zones a Kappa=0 : {n_zero_kappa}/{n_zones_total}")
    print("\nComparer ces chiffres (desormais hors-echantillon via GroupKFold) a la version "
          "pixel deja etablie (Kappa moyen 0,035-0,071 selon config, 79-82/85 zones a "
          "Kappa=0 -- cf. journal technique). Contrairement au precedent run (2026-08-13), "
          "ce resultat n'est plus optimise par la fuite train/evaluation.")


if __name__ == "__main__":
    main()
