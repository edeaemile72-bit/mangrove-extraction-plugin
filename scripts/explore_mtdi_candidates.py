# -*- coding: utf-8 -*-
"""
Phase 1 (exploration) de la construction de MTDI : recherche d'un
candidat spectral discriminant Mangrove / Cocoteraie / Fourre littoral a
tendance marecageuse, sur les 172 polygones de verite terrain
(sample_data/ground_truth/Mangrove_AOI.shp, champ descriptio).

Correctif par rapport au document de methodologie initial : les 85
zones de confusion (sample_data/mtdi_zones_conception.gpkg /
mtdi_zones_confirmation.gpkg) NE servent PAS a choisir la formule --
elles ne sont pas des pixels etiquetes de facon fiable (83/85 ne
touchent aucun polygone digitalise). La formule est choisie sur les 172
polygones de verite terrain. Les zones de CONCEPTION peuvent servir de
verification ponctuelle en cours de route (etape 4 ci-dessous) ; les
zones de CONFIRMATION restent intouchees jusqu'a la Phase 2 (tache
separee) -- ce script ne lit JAMAIS mtdi_zones_confirmation.gpkg.

Espace de recherche (39 candidats, sur les 6 bandes B02/B03/B04/B08 (R10
natif) + B11/B12 (R20 reechantillonnees a 10m via
core.preprocessing.resample_swir_bands, bilineaire)) :
  a) 15 indices de difference normalisee (Bi-Bj)/(Bi+Bj), une formule
     par paire non ordonnee des 6 bandes -- inclut NDVI, NDWI, MNDWI
     (deja etablis dans core/indices.py, memes formule/signe/nom repris
     tels quels) comme reference de comparaison, pas seulement des
     candidats nouveaux.
  b) 15 ratios simples Bi/Bj (meme jeu de paires, direction Bi/Bj avec Bi
     precedant Bj dans l'ordre B02,B03,B04,B08,B11,B12).
  c) 9 combinaisons a 3 bandes (Bi - mean(Bj,Bk))/(Bi + mean(Bj,Bk)),
     Bi in {B08, B11, B12} x (Bj,Bk) = une des 3 paires possibles parmi
     les bandes visibles (B02,B03,B04) -- 3 choix de Bi x 3 paires
     visibles = 9. CHOIX D'INTERPRETATION A VALIDER : l'enonce ne
     precise pas explicitement combien de paires visibles tester par Bi
     ("les deux bandes visibles restantes") ; cette lecture (toutes les
     C(3,2)=3 paires de bandes visibles, pas une seule combinaison fixe)
     donne 15+15+9=39 candidats, coherent avec le "~30-40" mentionne
     pour la correction FDR -- a confirmer avant execution.
  PAS de recherche continue de poids (ex. regression logistique
  multi-bandes) : echantillon trop limite pour detecter un
  sur-ajustement sans jeu de test independant supplementaire.

Protocole de test, par candidat, sur les 123 polygones Mangrove (61) /
Cocoteraie (22) / Fourre littoral a tendance marecageuse (40) :
  a) Mann-Whitney U (scipy.stats.mannwhitneyu, bilateral) sur la valeur
     MOYENNE PAR POLYGONE du candidat (pas par pixel, pour eviter la
     pseudo-replication deja identifiee dans ce projet -- cf. le
     probleme de fuite train/evaluation deja traite par GroupKFold
     ailleurs dans ce depot) : Mangrove vs Cocoteraie, et Mangrove vs
     Fourre littoral, separement.
  b) Random Forest (RandomForestClassifier, n_estimators=200,
     class_weight=None, random_state=42, n_jobs=-1 -- memes
     hyperparametres que supervised_classification() dans
     mangrove_extraction/core/classification.py) entraine sur les
     features etablies du projet (B02,B03,B04,B08,NDVI,NDWI,MNDWI,B11 --
     memes noms/formules que _build_features()) PLUS le candidat, un
     candidat a la fois. importance_RF_multivariee = feature_importances_
     du candidat dans ce RF a 9 features (123 echantillons).
     NDVI/NDWI/MNDWI apparaissent a la fois comme candidats (garde comme
     reference de comparaison) ET comme features etablies : leur
     importance_RF_multivariee attendue est proche de zero (colonne
     dupliquee) -- ce n'est pas une anomalie, c'est le comportement
     attendu (le rang univarie ne predit pas l'utilite multivariee).
  c) Correction de Benjamini-Hochberg (scipy.stats.false_discovery_control,
     method='bh') appliquee en une seule passe sur les 78 p-values
     univariees (39 candidats x 2 comparaisons).

Simplification documentee : chaque candidat/indice etabli est calcule
sur l'image complete (raster (H,W)), puis moyenne par polygone (zonal
mean via scipy.ndimage.mean) -- pas moyenne des bandes brutes suivie du
calcul du candidat sur les moyennes. Les deux approches different
legerement pour des formules non lineaires (ratio, difference
normalisee) ; celle retenue ici est la plus proche de "la valeur
typique du candidat a l'interieur du polygone".
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from rasterio.features import rasterize
from rasterio.transform import rowcol
from scipy import ndimage
from scipy.stats import mannwhitneyu, false_discovery_control
from sklearn.ensemble import RandomForestClassifier
from shapely import wkb
from shapely.geometry import mapping
from pyogrio.raw import read as read_vector

REPO_ROOT = r"C:\Users\HP\mangrove_extraction_plugin"
sys.path.insert(0, REPO_ROOT)

from mangrove_extraction.core.preprocessing import (  # noqa: E402
    load_bands, resample_swir_bands, check_alignment, stack_bands,
)
from mangrove_extraction.core.indices import ndvi, ndwi, mndwi, _normalized_difference  # noqa: E402
from mangrove_extraction.core.band_discovery import RANDOM_STATE  # noqa: E402

R10_DIR = os.path.join(REPO_ROOT, "sample_data", "R10m")
R20_DIR = os.path.join(REPO_ROOT, "sample_data", "R20m")
GROUND_TRUTH_PATH = os.path.join(REPO_ROOT, "sample_data", "ground_truth", "Mangrove_AOI.shp")
CONCEPTION_ZONES_PATH = os.path.join(REPO_ROOT, "sample_data", "mtdi_zones_conception.gpkg")
# mtdi_zones_confirmation.gpkg n'est delibrement PAS reference ici -- reserve a la Phase 2.

OUTPUT_DIR = os.path.join(REPO_ROOT, "experiments", "mtdi_exploration", "outputs")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "mtdi_phase1_candidates.csv")

CLASS_FIELD = "descriptio"
TARGET_CLASSES = ("Mangrove", "Cocoteraie", "Fourré littoral à tendance marécageuse")

BAND_ORDER_6 = ["B02", "B03", "B04", "B08", "B11", "B12"]
VISIBLE_BANDS = ["B02", "B03", "B04"]
NIR_SWIR_BANDS = ["B08", "B11", "B12"]

ESTABLISHED_FEATURE_NAMES = ["B02", "B03", "B04", "B08", "NDVI", "NDWI", "MNDWI", "B11"]

N_TOP_CANDIDATES_FOR_ZONE_CHECK = 5
FDR_ALPHA = 0.05


def _band_paths():
    r10 = {
        "B02": os.path.join(R10_DIR, "T31NDH_20260527T100551_B02_10m_clip.tif"),
        "B03": os.path.join(R10_DIR, "T31NDH_20260527T100551_B03_10m_clip.tif"),
        "B04": os.path.join(R10_DIR, "T31NDH_20260527T100551_B04_10m_clip.tif"),
        "B08": os.path.join(R10_DIR, "T31NDH_20260527T100551_B08_10m_clip.tif"),
    }
    r20_swir = {
        "B11": os.path.join(R20_DIR, "T31NDH_20260527T100551_B11_20m_clip.tif"),
        "B12": os.path.join(R20_DIR, "T31NDH_20260527T100551_B12_20m_clip.tif"),
    }
    return r10, r20_swir


def build_band_stack():
    r10_paths, r20_swir_paths = _band_paths()
    reference_path = r10_paths["B02"]

    r10_bands = load_bands(r10_paths)
    swir_bands = resample_swir_bands(r20_swir_paths, reference_path)

    all_bands = {**r10_bands, **swir_bands}
    check_alignment(all_bands)

    stack = stack_bands(all_bands, BAND_ORDER_6).astype(np.float32)  # (6, H, W)
    transform = all_bands["B02"]["transform"]
    crs = all_bands["B02"]["crs"]
    height, width = all_bands["B02"]["height"], all_bands["B02"]["width"]
    return stack, transform, crs, height, width


def generate_candidates(band_arrays):
    """band_arrays : dict {"B02": ndarray, ...} (6 bandes, float32, meme grille).

    Retourne une liste de dict {"name":..., "formula":..., "raster": ndarray (H,W)}.
    """
    candidates = []

    known_pairs = {
        frozenset({"B04", "B08"}): ("NDVI", "(B08-B04)/(B08+B04)",
                                     ndvi(band_arrays["B08"], band_arrays["B04"])),
        frozenset({"B03", "B08"}): ("NDWI", "(B03-B08)/(B03+B08)",
                                     ndwi(band_arrays["B03"], band_arrays["B08"])),
        frozenset({"B03", "B11"}): ("MNDWI", "(B03-B11)/(B03+B11)",
                                     mndwi(band_arrays["B03"], band_arrays["B11"])),
    }

    # a) 15 indices de difference normalisee
    for bi, bj in itertools.combinations(BAND_ORDER_6, 2):
        key = frozenset({bi, bj})
        if key in known_pairs:
            name, formula, raster = known_pairs[key]
        else:
            name = f"ND_{bi}_{bj}"
            formula = f"({bi}-{bj})/({bi}+{bj})"
            raster = _normalized_difference(band_arrays[bi], band_arrays[bj])
        candidates.append({"name": name, "formula": formula, "raster": raster})

    # b) 15 ratios simples
    for bi, bj in itertools.combinations(BAND_ORDER_6, 2):
        name = f"RATIO_{bi}_{bj}"
        formula = f"{bi}/{bj}"
        denom = band_arrays[bj]
        raster = np.where(denom == 0, np.float32(0.0), band_arrays[bi] / denom).astype(np.float32)
        candidates.append({"name": name, "formula": formula, "raster": raster})

    # c) 9 combinaisons a 3 bandes
    for bi in NIR_SWIR_BANDS:
        for bj, bk in itertools.combinations(VISIBLE_BANDS, 2):
            name = f"COMBO3_{bi}_mean_{bj}_{bk}"
            formula = f"({bi}-mean({bj},{bk}))/({bi}+mean({bj},{bk}))"
            mean_jk = (band_arrays[bj] + band_arrays[bk]) / 2.0
            raster = _normalized_difference(band_arrays[bi], mean_jk)
            candidates.append({"name": name, "formula": formula, "raster": raster})

    return candidates


def read_ground_truth_polygons():
    meta, _index, geometry_wkb, field_data = read_vector(GROUND_TRUTH_PATH)
    fields = list(meta['fields'])
    class_idx = fields.index(CLASS_FIELD)
    labels_all = field_data[class_idx]

    keep_mask = np.isin(labels_all, TARGET_CLASSES)
    kept_idx = np.where(keep_mask)[0]

    geometries = [wkb.loads(geometry_wkb[i]) for i in kept_idx]
    labels = labels_all[kept_idx]
    return geometries, labels, meta['crs']


def rasterize_polygon_ids(geometries, transform, shape):
    shapes = [(mapping(geom), i + 1) for i, geom in enumerate(geometries)]
    return rasterize(
        shapes=shapes, out_shape=shape, transform=transform,
        fill=0, dtype='int32', all_touched=False,
    )


def zonal_means(raster, polygon_id_raster, ids):
    return np.asarray(ndimage.mean(raster, labels=polygon_id_raster, index=ids))


def sample_points_gpkg(path, raster, transform):
    _meta, _index, geometry_wkb, _field_data = read_vector(path)
    height, width = raster.shape
    values = []
    for wkb_bytes in geometry_wkb:
        geom = wkb.loads(wkb_bytes)
        row, col = rowcol(transform, geom.x, geom.y)
        if 0 <= row < height and 0 <= col < width:
            values.append(float(raster[row, col]))
    return values


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Construction du stack 6 bandes (B02,B03,B04,B08 R10 natif + B11,B12 R20->10m bilineaire)...")
    stack, transform, crs, height, width = build_band_stack()
    band_arrays = {name: stack[i] for i, name in enumerate(BAND_ORDER_6)}
    print(f"  grille : {height}x{width}, CRS={crs}")

    print("\nLecture des polygones de verite terrain (descriptio)...")
    geometries, labels, gt_crs = read_ground_truth_polygons()
    n_polygons = len(geometries)
    counts = {c: int(np.sum(labels == c)) for c in TARGET_CLASSES}
    print(f"  {n_polygons} polygones retenus (Mangrove/Cocoteraie/Fourre littoral) : {counts}")
    if str(gt_crs) != str(crs):
        print(f"  ATTENTION : CRS verite terrain ({gt_crs}) != CRS raster ({crs})")

    polygon_id_raster = rasterize_polygon_ids(geometries, transform, (height, width))
    polygon_ids = np.arange(1, n_polygons + 1)

    pixel_counts = ndimage.sum(
        np.ones((height, width), dtype=np.int32), labels=polygon_id_raster, index=polygon_ids
    )
    empty = polygon_ids[pixel_counts == 0]
    if len(empty) > 0:
        print(f"  ATTENTION : {len(empty)} polygone(s) sans aucun pixel rasterise (all_touched=False), exclus : "
              f"{[labels[i - 1] for i in empty]}")
        valid_mask = pixel_counts > 0
        polygon_ids = polygon_ids[valid_mask]
        labels = labels[valid_mask]
        n_polygons = len(polygon_ids)
    print(f"  pixels par polygone : min={int(pixel_counts.min())}, "
          f"mediane={int(np.median(pixel_counts))}, max={int(pixel_counts.max())}")

    print("\nCalcul des rasters des features etablies (NDVI, NDWI, MNDWI)...")
    established_rasters = {
        "B02": band_arrays["B02"], "B03": band_arrays["B03"],
        "B04": band_arrays["B04"], "B08": band_arrays["B08"],
        "NDVI": ndvi(band_arrays["B08"], band_arrays["B04"]),
        "NDWI": ndwi(band_arrays["B03"], band_arrays["B08"]),
        "MNDWI": mndwi(band_arrays["B03"], band_arrays["B11"]),
        "B11": band_arrays["B11"],
    }
    established_matrix = np.column_stack([
        zonal_means(established_rasters[name], polygon_id_raster, polygon_ids)
        for name in ESTABLISHED_FEATURE_NAMES
    ])

    print("\nGeneration des candidats (39 attendus : 15 differences normalisees + 15 ratios + "
          "9 combinaisons a 3 bandes)...")
    candidates = generate_candidates(band_arrays)
    print(f"  {len(candidates)} candidats generes.")

    mangrove_mask = labels == "Mangrove"
    cocoteraie_mask = labels == "Cocoteraie"
    fourre_mask = labels == "Fourré littoral à tendance marécageuse"

    rows = []
    all_pvalues_mvc = []
    all_pvalues_mvf = []
    polygon_means_by_candidate = {}

    print("\nTest de chaque candidat (Mann-Whitney U + Random Forest multivarie)...")
    for c in candidates:
        polygon_means = zonal_means(c["raster"], polygon_id_raster, polygon_ids)
        polygon_means_by_candidate[c["name"]] = polygon_means

        _stat_mvc, p_mvc = mannwhitneyu(
            polygon_means[mangrove_mask], polygon_means[cocoteraie_mask], alternative="two-sided"
        )
        _stat_mvf, p_mvf = mannwhitneyu(
            polygon_means[mangrove_mask], polygon_means[fourre_mask], alternative="two-sided"
        )

        X = np.column_stack([established_matrix, polygon_means])
        clf = RandomForestClassifier(n_estimators=200, class_weight=None, random_state=RANDOM_STATE, n_jobs=-1)
        clf.fit(X, labels)
        importance_candidat = float(clf.feature_importances_[-1])

        rows.append({
            "nom_candidat": c["name"],
            "formule": c["formula"],
            "p_value_MvC": p_mvc,
            "p_value_MvF": p_mvf,
            "importance_RF_multivariee": importance_candidat,
        })
        all_pvalues_mvc.append(p_mvc)
        all_pvalues_mvf.append(p_mvf)

    print("Correction de Benjamini-Hochberg (FDR) sur l'ensemble des p-values univariees...")
    all_pvalues = np.array(all_pvalues_mvc + all_pvalues_mvf)
    all_corrected = false_discovery_control(all_pvalues, method="bh")
    n = len(candidates)
    corrected_mvc = all_corrected[:n]
    corrected_mvf = all_corrected[n:]

    for i, row in enumerate(rows):
        row["p_value_MvC_corrigee"] = corrected_mvc[i]
        row["p_value_MvF_corrigee"] = corrected_mvf[i]

    df = pd.DataFrame(rows)
    df = df.sort_values("importance_RF_multivariee", ascending=False).reset_index(drop=True)
    df["rang_importance"] = np.arange(1, len(df) + 1)
    df = df[[
        "nom_candidat", "formule", "p_value_MvC", "p_value_MvF",
        "p_value_MvC_corrigee", "p_value_MvF_corrigee",
        "importance_RF_multivariee", "rang_importance",
    ]]

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nTableau ecrit : {OUTPUT_CSV}")

    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 200)
    print("\n=== Resultats (tries par importance_RF_multivariee decroissante) ===")
    print(df.to_string(index=False))

    n_sig_mvc = int((df["p_value_MvC_corrigee"] < FDR_ALPHA).sum())
    n_sig_mvf = int((df["p_value_MvF_corrigee"] < FDR_ALPHA).sum())
    print(f"\nCandidats significatifs apres correction FDR (seuil {FDR_ALPHA}) : "
          f"{n_sig_mvc}/{n} (Mangrove vs Cocoteraie), {n_sig_mvf}/{n} (Mangrove vs Fourre littoral).")

    print(f"\nVerification ponctuelle sur les {N_TOP_CANDIDATES_FOR_ZONE_CHECK} candidats les plus prometteurs "
          f"(zones de CONCEPTION uniquement -- {os.path.basename(CONCEPTION_ZONES_PATH)}, indicatif, "
          f"pas un critere de selection) :")
    top_candidates = df.head(N_TOP_CANDIDATES_FOR_ZONE_CHECK)
    candidates_by_name = {c["name"]: c for c in candidates}
    for _, row in top_candidates.iterrows():
        name = row["nom_candidat"]
        raster = candidates_by_name[name]["raster"]
        zone_values = sample_points_gpkg(CONCEPTION_ZONES_PATH, raster, transform)
        gt_mean_mangrove = float(np.mean(polygon_means_by_candidate[name][mangrove_mask]))
        print(f"  {name} : moyenne verite terrain (Mangrove) = {gt_mean_mangrove:.4f}, "
              f"moyenne sur {len(zone_values)} zones de conception = {np.mean(zone_values):.4f}")


if __name__ == "__main__":
    main()
