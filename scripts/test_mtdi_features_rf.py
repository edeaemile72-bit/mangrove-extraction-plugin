# -*- coding: utf-8 -*-
"""
Teste si RATIO_B04_B08 et RATIO_B02_B04 (retenus lors de l'exploration MTDI
Phase 1, scripts/explore_mtdi_candidates.py, désormais dans
core/indices.py) améliorent la classification PIXEL existante
(mangrove_extraction/core/classification.py), évaluée honnêtement
(découpage déterministe par polygone, déjà établi dans ce projet —
core/band_discovery._stable_fold_assignment(), réutilisé tel quel via
core.classification._fold_splits()).

Config A (référence actuelle) : features EXACTES de
core.classification._build_features() -- B02, B03, B04, B08, NDVI, NDWI,
MNDWI, B11 (8 features). Vérifié dans le code source avant d'écrire ce
script : la config de production INCLUT MNDWI (voir _build_features(),
historique du 2026-08-04) -- Config A utilise donc cette liste vérifiée,
pas B02,B03,B04,B08,NDVI,NDWI,B11 (MNDWI manquant dans le brief initial).

Config B (test) : Config A + RATIO_B04_B08 + RATIO_B02_B04 (10 features).

Protocole honnête, identique pour les deux configs : RandomForestClassifier
(n_estimators=200, class_weight=None, random_state=42 -- RANDOM_STATE de
core.band_discovery), découpage déterministe par polygone
(core.classification._fold_splits(), 5 folds). IMPORTANT -- ce découpage
couvre TOUTE la scène, pas seulement les polygones : chaque pixel hors de
tout polygone reçoit une étiquette non-mangrove et un fold individuel
déterministe (voir _stable_fold_assignment()). Les prédictions
hors-échantillon (OOF) agrégées sur les 5 folds couvrent donc déjà
l'intégralité de l'image, y compris les 85 zones de confusion de
sample_data/fp_digitizing_guide.gpkg -- utilisées ici plutôt que le
modèle final (entraîné sur 100% des pixels, donc moins honnête pour cette
évaluation) pour la comparaison Config A vs Config B.

core.classification.supervised_classification() a un jeu de features figé
(non paramétrable) et ne retourne pas le tableau OOF brut (seulement la
matrice de confusion agrégée) : ce script réimplémente donc localement la
même boucle GroupKFold (mêmes fonctions _fold_splits/RANDOM_STATE
importées telles quelles, mêmes hyperparamètres RF) pour les deux
configs, SANS modifier core/classification.py. Sanité vérifiée au
démarrage : la boucle locale appliquée aux features de Config A reproduit
exactement le score_mean de supervised_classification() appelée
directement (même calcul, juste plus de sorties exposées).

Sources de données : mêmes fichiers que experiments/obia_comparison/
compare_pixel_vs_objet.py (R10m/R20m, Mangrove_AOI.shp,
fp_digitizing_guide.gpkg) -- directement comparable à la référence pixel
déjà connue (Kappa moyen 0,035-0,071 selon config, 79-82/85 zones à Kappa
nul).
"""
import os
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import cohen_kappa_score

REPO_ROOT = r"C:\Users\HP\mangrove_extraction_plugin"
sys.path.insert(0, REPO_ROOT)

from mangrove_extraction.core import ground_truth, indices, preprocessing, validation  # noqa: E402
from mangrove_extraction.core.band_discovery import RANDOM_STATE  # noqa: E402
from mangrove_extraction.core.classification import (  # noqa: E402
    BAND_ORDER,
    _build_features,
    _fold_splits,
    supervised_classification,
)

R10_DIR = os.path.join(REPO_ROOT, "sample_data", "R10m")
R20_DIR = os.path.join(REPO_ROOT, "sample_data", "R20m")
GROUND_TRUTH_PATH = os.path.join(REPO_ROOT, "sample_data", "ground_truth", "Mangrove_AOI.shp")
ZONES_PATH = os.path.join(REPO_ROOT, "sample_data", "fp_digitizing_guide.gpkg")

R10_BAND_PATHS = {
    "B02": os.path.join(R10_DIR, "T31NDH_20260527T100551_B02_10m_clip.tif"),
    "B03": os.path.join(R10_DIR, "T31NDH_20260527T100551_B03_10m_clip.tif"),
    "B04": os.path.join(R10_DIR, "T31NDH_20260527T100551_B04_10m_clip.tif"),
    "B08": os.path.join(R10_DIR, "T31NDH_20260527T100551_B08_10m_clip.tif"),
}
R20_SWIR_PATHS = {
    "B11": os.path.join(R20_DIR, "T31NDH_20260527T100551_B11_20m_clip.tif"),
}

OUTPUT_DIR = os.path.join(REPO_ROOT, "experiments", "mtdi_exploration", "outputs")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "test_mtdi_features_rf_comparison.csv")

K_FOLDS = 5
N_ESTIMATORS = 200
CLASS_WEIGHT = None
DECISION_THRESHOLD = 0.20  # DEFAULT_DECISION_THRESHOLD de core.classification


def build_inputs():
    r10_bands = preprocessing.load_bands(R10_BAND_PATHS)
    swir_bands = preprocessing.resample_swir_bands(R20_SWIR_PATHS, R10_BAND_PATHS["B02"])
    all_bands = {**r10_bands, **swir_bands}
    preprocessing.check_alignment(all_bands)

    bands = preprocessing.stack_bands(all_bands, list(BAND_ORDER))  # (4, H, W)
    swir_b11 = swir_bands["B11"]["data"].astype(np.float32)
    reference = r10_bands["B02"]

    gt_mask = ground_truth.rasterize_ground_truth(GROUND_TRUTH_PATH, R10_BAND_PATHS["B02"])
    polygon_ids = ground_truth.rasterize_polygon_groups(GROUND_TRUTH_PATH, R10_BAND_PATHS["B02"])
    ground_truth.check_ground_truth_coverage(polygon_ids)

    transform = reference["transform"]
    height, width = reference["height"], reference["width"]
    zone_ids, _id_to_attribute = ground_truth.rasterize_error_zones(ZONES_PATH, transform, (height, width))

    return bands, swir_b11, gt_mask, polygon_ids, zone_ids, height, width


def train_evaluate(features, feature_names, gt_mask, polygon_ids, k_folds=K_FOLDS,
                    n_estimators=N_ESTIMATORS, class_weight=CLASS_WEIGHT,
                    decision_threshold=DECISION_THRESHOLD):
    """Même boucle que core.classification.supervised_classification(), généralisée à un
    jeu de features arbitraire -- pour pouvoir tester la Config B (features étendues)
    sans modifier core/classification.py. Retourne aussi le tableau OOF brut (aligné sur
    toute la scène), que supervised_classification() n'expose pas."""
    mask, _groups, fold_splits = _fold_splits(gt_mask, polygon_ids, k_folds)

    oof_predicted = np.empty(mask.shape[0], dtype=np.uint8)
    oof_probability = np.empty(mask.shape[0], dtype=np.float64)
    kappas = []
    for train_idx, test_idx in fold_splits:
        fold_model = RandomForestClassifier(
            n_estimators=n_estimators, class_weight=class_weight, random_state=RANDOM_STATE, n_jobs=-1
        )
        fold_model.fit(features[train_idx], mask[train_idx])
        mangrove_column = list(fold_model.classes_).index(1)
        probability = fold_model.predict_proba(features[test_idx])[:, mangrove_column]
        predicted = (probability >= decision_threshold).astype(np.uint8)
        oof_predicted[test_idx] = predicted
        oof_probability[test_idx] = probability
        kappas.append(cohen_kappa_score(mask[test_idx], predicted))

    final_model = RandomForestClassifier(
        n_estimators=n_estimators, class_weight=class_weight, random_state=RANDOM_STATE, n_jobs=-1
    )
    final_model.fit(features, mask)

    return {
        "score_mean": float(np.mean(kappas)),
        "score_std": float(np.std(kappas)),
        "feature_importances": dict(zip(feature_names, final_model.feature_importances_.astype(float).tolist())),
        "oof_predicted": oof_predicted,
        "oof_probability": oof_probability,
    }


def summarize_zone_eval(zone_eval):
    kappas = [entry["cohen_kappa"] for entry in zone_eval["summary"]]
    n_zero = sum(1 for k in kappas if k == 0.0)
    return {
        "kappa_zone_moyen": float(np.mean(kappas)),
        "n_zones": len(kappas),
        "n_zones_kappa_nul": n_zero,
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Construction des entrées (bandes R10/R20, vérité terrain, zones de confusion)...")
    bands, swir_b11, gt_mask, polygon_ids, zone_ids, height, width = build_inputs()
    n_zones_total = len(set(zone_ids.ravel().tolist()) - {0})
    print(f"  grille {height}x{width}, {int(gt_mask.sum())} pixels mangrove vérité terrain, "
          f"{n_zones_total} zones de confusion")

    # ---------------------------------------------------------------- Config A
    print("\n=== Config A (référence : B02,B03,B04,B08,NDVI,NDWI,MNDWI,B11) ===")
    features_a, feature_names_a = _build_features(bands, swir_b11)

    print("  Vérification de sanité : boucle locale vs supervised_classification()...")
    result_a_ref = supervised_classification(
        bands, swir_b11, gt_mask, polygon_ids,
        k_folds=K_FOLDS, n_estimators=N_ESTIMATORS, class_weight=CLASS_WEIGHT,
        decision_threshold=DECISION_THRESHOLD,
    )
    train_a = train_evaluate(features_a, feature_names_a, gt_mask, polygon_ids)
    diff = abs(train_a["score_mean"] - result_a_ref["score_mean"])
    print(f"    score_mean boucle locale = {train_a['score_mean']:.6f}, "
          f"supervised_classification() = {result_a_ref['score_mean']:.6f}, "
          f"écart = {diff:.2e}")
    if diff > 1e-9:
        raise RuntimeError(
            "La boucle locale ne reproduit PAS supervised_classification() à l'identique "
            f"(écart {diff:.2e}) -- résultats de Config B non fiables tant que cet écart "
            "n'est pas expliqué."
        )
    print("    OK : boucle locale identique à la production.")

    print(f"  Kappa GroupKFold (pixels, toute la scène) : "
          f"{train_a['score_mean']:.4f} +/- {train_a['score_std']:.4f}")
    print("  Importances (Config A) :",
          {k: round(v, 4) for k, v in train_a["feature_importances"].items()})

    zone_eval_a = validation.evaluate_by_zone(gt_mask.ravel(), train_a["oof_predicted"], zone_ids.ravel())
    summary_a = summarize_zone_eval(zone_eval_a)
    print(f"  Zones (evaluate_by_zone, prédictions OOF) : Kappa moyen = "
          f"{summary_a['kappa_zone_moyen']:.4f}, zones à Kappa nul = "
          f"{summary_a['n_zones_kappa_nul']}/{summary_a['n_zones']}")

    # ---------------------------------------------------------------- Config B
    print("\n=== Config B (Config A + RATIO_B04_B08 + RATIO_B02_B04) ===")
    b02, b04, b08 = bands[0], bands[2], bands[3]
    ratio_b04_b08 = indices.ratio_b04_b08(b04, b08).ravel()
    ratio_b02_b04 = indices.ratio_b02_b04(b02, b04).ravel()
    features_b = np.column_stack([features_a, ratio_b04_b08, ratio_b02_b04]).astype(np.float32)
    feature_names_b = [*feature_names_a, "RATIO_B04_B08", "RATIO_B02_B04"]

    train_b = train_evaluate(features_b, feature_names_b, gt_mask, polygon_ids)
    print(f"  Kappa GroupKFold (pixels, toute la scène) : "
          f"{train_b['score_mean']:.4f} +/- {train_b['score_std']:.4f}")
    print("  Importances (Config B) :",
          {k: round(v, 4) for k, v in train_b["feature_importances"].items()})

    zone_eval_b = validation.evaluate_by_zone(gt_mask.ravel(), train_b["oof_predicted"], zone_ids.ravel())
    summary_b = summarize_zone_eval(zone_eval_b)
    print(f"  Zones (evaluate_by_zone, prédictions OOF) : Kappa moyen = "
          f"{summary_b['kappa_zone_moyen']:.4f}, zones à Kappa nul = "
          f"{summary_b['n_zones_kappa_nul']}/{summary_b['n_zones']}")

    # ---------------------------------------------------------------- Tableau comparatif
    import csv

    rows = [
        {
            "config": "A (référence)",
            "n_features": len(feature_names_a),
            "kappa_pixels_groupkfold": train_a["score_mean"],
            "kappa_zone_moyen": summary_a["kappa_zone_moyen"],
            "n_zones_kappa_nul": summary_a["n_zones_kappa_nul"],
            "n_zones_total": summary_a["n_zones"],
            "importance_RATIO_B04_B08": None,
            "importance_RATIO_B02_B04": None,
        },
        {
            "config": "B (+RATIO_B04_B08+RATIO_B02_B04)",
            "n_features": len(feature_names_b),
            "kappa_pixels_groupkfold": train_b["score_mean"],
            "kappa_zone_moyen": summary_b["kappa_zone_moyen"],
            "n_zones_kappa_nul": summary_b["n_zones_kappa_nul"],
            "n_zones_total": summary_b["n_zones"],
            "importance_RATIO_B04_B08": train_b["feature_importances"]["RATIO_B04_B08"],
            "importance_RATIO_B02_B04": train_b["feature_importances"]["RATIO_B02_B04"],
        },
    ]

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nTableau écrit : {OUTPUT_CSV}")
    print("\n=== Tableau comparatif Config A vs Config B ===")
    header = f"{'':35s}{'Kappa zone moyen':>18s}{'Zones Kappa=0':>16s}{'Kappa pixels (CV)':>20s}"
    print(header)
    for r in rows:
        print(f"{r['config']:35s}{r['kappa_zone_moyen']:>18.4f}"
              f"{r['n_zones_kappa_nul']:>10d}/{r['n_zones_total']:<5d}"
              f"{r['kappa_pixels_groupkfold']:>20.4f}")

    print(f"\nImportance des 2 nouvelles features dans le RF de la Config B "
          f"({len(feature_names_b)} features) :")
    print(f"  RATIO_B04_B08 : {train_b['feature_importances']['RATIO_B04_B08']:.4f}")
    print(f"  RATIO_B02_B04 : {train_b['feature_importances']['RATIO_B02_B04']:.4f}")

    delta_zone = summary_b["kappa_zone_moyen"] - summary_a["kappa_zone_moyen"]
    delta_zero = summary_b["n_zones_kappa_nul"] - summary_a["n_zones_kappa_nul"]
    print(f"\nDelta Config B - Config A : Kappa zone moyen {delta_zone:+.4f}, "
          f"zones à Kappa nul {delta_zero:+d} (négatif = amélioration, moins de zones ratées).")


if __name__ == "__main__":
    main()
