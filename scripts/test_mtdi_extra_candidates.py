# -*- coding: utf-8 -*-
"""
Teste 3 candidats supplémentaires du tableau complet des 39 candidats de
la Phase 1 MTDI (experiments/mtdi_exploration/outputs/mtdi_phase1_candidates.csv),
choisis pour couvrir des angles non encore testés (RATIO_B04_B08 et
RATIO_B02_B04 ont déjà été testés, sans amélioration -- voir
scripts/test_mtdi_pr_auc.py) :

  1. COMBO3_B08_mean_B03_B04 = (B08-mean(B03,B04))/(B08+mean(B03,B04))
     -- meilleur candidat de la famille "combo3" (3 bandes) non encore
     testé (rang 5/39 en importance RF Phase 1, imp=0.1398).
  2. ND_B08_B12 = (B08-B12)/(B08+B12)
     -- meilleur candidat utilisant B12 SEUL (pas B11) (rang 12/39,
     imp=0.1251 ; RATIO_B08_B12, rang 13, très proche, mais ND_B08_B12
     légèrement devant).
  3. ND_B02_B04 = (B02-B04)/(B02+B04)
     -- meilleur candidat restant contre Cocoteraie, différent de
     RATIO_B02_B04 déjà écarté (2e position du Top 10 MvC de la Phase 1,
     p_value_MvC_corrigee = 1.0e-05, quasi identique à RATIO_B02_B04).

Chaque candidat est testé SÉPARÉMENT (Config A + 1 seul candidat à la
fois, 9 features), jamais les 3 ensemble -- même protocole que
scripts/test_mtdi_pr_auc.py : RandomForestClassifier (n_estimators=200,
class_weight=None, random_state=42), découpage déterministe par polygone
(core.classification._fold_splits()), PR-AUC/ROC-AUC
(core.validation.probability_metrics()) sur les probabilités OOF --
indépendant du seuil de décision (voir le problème de seuil découvert
dans scripts/test_mtdi_decision_threshold.py).

Referme le sujet MTDI pour la classification pixel si aucun des 3
n'améliore le PR-AUC : consigne explicite de ne rien tester d'autre après
ces 3, même si un autre candidat du tableau Phase 1 semble prometteur.
"""
import sys

import numpy as np

REPO_ROOT = r"C:\Users\HP\mangrove_extraction_plugin"
sys.path.insert(0, REPO_ROOT + r"\scripts")
sys.path.insert(0, REPO_ROOT)

import test_mtdi_features_rf as base  # noqa: E402
from mangrove_extraction.core import validation  # noqa: E402
from mangrove_extraction.core.indices import _normalized_difference  # noqa: E402

REFERENCE_PR_AUC = 0.3768  # Config A, déjà mesuré dans test_mtdi_pr_auc.py -- recalculé ici aussi.


def main():
    print("Construction des entrées (identique aux scripts précédents)...")
    bands, swir_b11, gt_mask, polygon_ids, zone_ids, height, width = base.build_inputs()
    gt_flat = gt_mask.ravel()
    b02, b03, b04, b08 = bands[0], bands[1], bands[2], bands[3]

    # B12 nécessaire pour le candidat #2, absent de `bands` (4 bandes R10 + swir_b11=B11
    # seulement) : rééchantillonné séparément, comme dans explore_mtdi_candidates.py.
    import os

    from mangrove_extraction.core.preprocessing import resample_swir_bands
    b12_path = os.path.join(base.R20_DIR, "T31NDH_20260527T100551_B12_20m_clip.tif")
    swir_b12 = resample_swir_bands(
        {"B12": b12_path}, base.R10_BAND_PATHS["B02"],
    )["B12"]["data"].astype(np.float32)

    print("\n=== Config A (référence, 8 features) ===")
    features_a, feature_names_a = base._build_features(bands, swir_b11)
    train_a = base.train_evaluate(features_a, feature_names_a, gt_mask, polygon_ids)
    metrics_a = validation.probability_metrics(gt_flat, train_a["oof_probability"])
    print(f"  PR-AUC = {metrics_a['pr_auc']:.4f}, ROC-AUC = {metrics_a['roc_auc']:.4f}")
    if abs(metrics_a["pr_auc"] - REFERENCE_PR_AUC) > 1e-3:
        print(f"  ATTENTION : PR-AUC recalculé ({metrics_a['pr_auc']:.4f}) diffère de la "
              f"référence connue ({REFERENCE_PR_AUC}) de plus de 1e-3.")

    candidates = [
        ("COMBO3_B08_mean_B03_B04", "(B08-mean(B03,B04))/(B08+mean(B03,B04))",
         _normalized_difference(b08, (b03 + b04) / 2.0)),
        ("ND_B08_B12", "(B08-B12)/(B08+B12)", _normalized_difference(b08, swir_b12)),
        ("ND_B02_B04", "(B02-B04)/(B02+B04)", _normalized_difference(b02, b04)),
    ]

    results = []
    for name, formula, raster in candidates:
        print(f"\n=== Config A + {name} = {formula} (9 features) ===")
        col = raster.ravel()
        features_ext = np.column_stack([features_a, col]).astype(np.float32)
        feature_names_ext = [*feature_names_a, name]

        train_ext = base.train_evaluate(features_ext, feature_names_ext, gt_mask, polygon_ids)
        metrics_ext = validation.probability_metrics(gt_flat, train_ext["oof_probability"])
        importance = train_ext["feature_importances"][name]

        delta_pr = metrics_ext["pr_auc"] - metrics_a["pr_auc"]
        delta_roc = metrics_ext["roc_auc"] - metrics_a["roc_auc"]
        improves = delta_pr > 0.005

        print(f"  PR-AUC = {metrics_ext['pr_auc']:.4f} (delta {delta_pr:+.4f}), "
              f"ROC-AUC = {metrics_ext['roc_auc']:.4f} (delta {delta_roc:+.4f})")
        print(f"  Importance de {name} dans ce RF (9 features) : {importance:.4f}")

        results.append({
            "name": name,
            "formula": formula,
            "pr_auc": metrics_ext["pr_auc"],
            "delta_pr_auc": delta_pr,
            "roc_auc": metrics_ext["roc_auc"],
            "delta_roc_auc": delta_roc,
            "importance": importance,
            "improves": improves,
        })

    print("\n" + "=" * 90)
    print("=== Tableau récapitulatif des 3 tests ===")
    print(f"{'Candidat':28s}{'Formule':38s}{'PR-AUC':>9s}{'Delta':>9s}{'Importance':>12s}")
    print(f"{'Config A (référence)':28s}{'':38s}{metrics_a['pr_auc']:>9.4f}{'':>9s}{'':>12s}")
    for r in results:
        print(f"{r['name']:28s}{r['formula']:38s}{r['pr_auc']:>9.4f}{r['delta_pr_auc']:>+9.4f}"
              f"{r['importance']:>12.4f}")

    n_improving = sum(1 for r in results if r["improves"])
    print(f"\nCandidats améliorant le PR-AUC (seuil delta > +0.005) : {n_improving}/3")
    if n_improving == 0:
        print("=> Aucun des 3 candidats n'améliore le PR-AUC par rapport à la Config A.")
        print("=> Conformément à la consigne : arrêt ici, aucun autre candidat testé.")
    else:
        for r in results:
            if r["improves"]:
                print(f"  -> {r['name']} améliore le PR-AUC de {r['delta_pr_auc']:+.4f}.")


if __name__ == "__main__":
    main()
