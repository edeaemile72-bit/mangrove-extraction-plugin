# -*- coding: utf-8 -*-
"""
Diagnostic ponctuel : la Config A du test MTDI (scripts/test_mtdi_features_rf.py,
8 features B02,B03,B04,B08,NDVI,NDWI,MNDWI,B11, vérifiées dans
core/classification._build_features()) donne Kappa zone moyen=0.1059,
76/85 zones à Kappa nul -- différent de la référence connue (0,035-0,071,
79-82/85). Teste si retirer MNDWI (Config C, 7 features
B02,B03,B04,B08,NDVI,NDWI,B11, sans MNDWI) rapproche le résultat de cette
référence, pour savoir si l'écart vient de MNDWI ou d'autre chose (seuil
de décision, sous-ensemble de zones).

Réutilise telles quelles les fonctions de test_mtdi_features_rf.py
(build_inputs, train_evaluate, summarize_zone_eval) -- même protocole,
mêmes données, seule la liste de features change.
"""
import sys

REPO_ROOT = r"C:\Users\HP\mangrove_extraction_plugin"
sys.path.insert(0, REPO_ROOT + r"\scripts")
sys.path.insert(0, REPO_ROOT)

import test_mtdi_features_rf as base  # noqa: E402
from mangrove_extraction.core import validation  # noqa: E402


def main():
    print("Construction des entrées (identique à test_mtdi_features_rf.py)...")
    bands, swir_b11, gt_mask, polygon_ids, zone_ids, height, width = base.build_inputs()

    features_a, feature_names_a = base._build_features(bands, swir_b11)
    mndwi_idx = feature_names_a.index("MNDWI")
    keep_idx = [i for i in range(len(feature_names_a)) if i != mndwi_idx]
    features_c = features_a[:, keep_idx]
    feature_names_c = [feature_names_a[i] for i in keep_idx]
    print(f"  Config C features ({len(feature_names_c)}) : {feature_names_c}")

    train_c = base.train_evaluate(features_c, feature_names_c, gt_mask, polygon_ids)
    print(f"  Kappa GroupKFold (pixels, toute la scène) : "
          f"{train_c['score_mean']:.4f} +/- {train_c['score_std']:.4f}")
    print("  Importances (Config C) :",
          {k: round(v, 4) for k, v in train_c["feature_importances"].items()})

    zone_eval_c = validation.evaluate_by_zone(gt_mask.ravel(), train_c["oof_predicted"], zone_ids.ravel())
    summary_c = base.summarize_zone_eval(zone_eval_c)
    print(f"  Zones (evaluate_by_zone, prédictions OOF) : Kappa moyen = "
          f"{summary_c['kappa_zone_moyen']:.4f}, zones à Kappa nul = "
          f"{summary_c['n_zones_kappa_nul']}/{summary_c['n_zones']}")

    print("\n=== Comparaison avec la référence connue et la Config A (8 features) ===")
    print(f"{'':40s}{'Kappa zone moyen':>18s}{'Zones Kappa=0':>16s}")
    print(f"{'Référence connue (attendue)':40s}{'0.035-0.071':>18s}{'79-82/85':>16s}")
    print(f"{'Config A (8 features, avec MNDWI)':40s}{'0.1059':>18s}{'76/85':>16s}")
    print(f"{'Config C (7 features, SANS MNDWI)':40s}{summary_c['kappa_zone_moyen']:>18.4f}"
          f"{summary_c['n_zones_kappa_nul']:>10d}/{summary_c['n_zones']:<5d}")

    in_range_kappa = 0.035 <= summary_c["kappa_zone_moyen"] <= 0.071
    in_range_zero = 79 <= summary_c["n_zones_kappa_nul"] <= 82
    print(f"\nConfig C dans la fourchette Kappa attendue (0,035-0,071) : {in_range_kappa}")
    print(f"Config C dans la fourchette zones à Kappa nul attendue (79-82/85) : {in_range_zero}")
    if in_range_kappa and in_range_zero:
        print("=> MNDWI explique bien l'écart observé sur la Config A.")
    else:
        print("=> MNDWI ne semble PAS être la cause principale de l'écart -- "
              "à chercher ailleurs (seuil de décision, sous-ensemble de zones).")


if __name__ == "__main__":
    main()
