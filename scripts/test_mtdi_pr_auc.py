# -*- coding: utf-8 -*-
"""
Reprend la comparaison Config A vs Config B (RATIO_B04_B08 + RATIO_B02_B04,
candidats MTDI Phase 1) avec le PR-AUC (core.validation.probability_metrics(),
déjà implémenté dans le projet -- métrique de référence pour ce jeu de
données très déséquilibré, cf. sa docstring) plutôt qu'avec un Kappa à
seuil fixe : évite le problème de seuil découvert dans
scripts/test_mtdi_decision_threshold.py et
scripts/test_mtdi_threshold_recall.py (le choix du seuil, à lui seul,
change radicalement le Kappa sur les 85 zones sans que ça dise grand-chose
du pouvoir de classement réel du modèle).

NOTE IMPORTANTE sur "pas besoin de réentraîner" : chaque exécution de
script est un nouveau processus Python, les probabilités OOF calculées
lors des runs précédents (test_mtdi_features_rf.py,
test_mtdi_decision_threshold.py, test_mtdi_threshold_recall.py) n'ont
jamais été persistées sur disque et ne sont donc plus disponibles en
mémoire. Ce script entraîne donc à nouveau Config A et Config B -- mais
UNE SEULE FOIS chacune (pas de balayage de seuil, pas de boucle
supplémentaire), pour calculer le PR-AUC/ROC-AUC directement sur les
probabilités OOF de cet entraînement -- coût comparable au tout premier
run de test_mtdi_features_rf.py, pas aux scripts de diagnostic du seuil.

Signale séparément (pas mélangé à la comparaison PR-AUC) le problème déjà
découvert : le seuil de décision de production (0.20) rate 35,7% de la
vraie mangrove sur l'ensemble de la scène -- sujet à traiter après MTDI,
pas trancher ici.
"""
import sys

import numpy as np

REPO_ROOT = r"C:\Users\HP\mangrove_extraction_plugin"
sys.path.insert(0, REPO_ROOT + r"\scripts")
sys.path.insert(0, REPO_ROOT)

import test_mtdi_features_rf as base  # noqa: E402
from mangrove_extraction.core import indices, validation  # noqa: E402


def main():
    print("Construction des entrées (identique aux scripts précédents)...")
    bands, swir_b11, gt_mask, polygon_ids, zone_ids, height, width = base.build_inputs()
    gt_flat = gt_mask.ravel()

    # ---------------------------------------------------------------- Config A
    print("\n=== Config A (8 features : B02,B03,B04,B08,NDVI,NDWI,MNDWI,B11) ===")
    features_a, feature_names_a = base._build_features(bands, swir_b11)
    train_a = base.train_evaluate(features_a, feature_names_a, gt_mask, polygon_ids)
    metrics_a = validation.probability_metrics(gt_flat, train_a["oof_probability"])
    print(f"  ROC-AUC = {metrics_a['roc_auc']:.4f}, PR-AUC = {metrics_a['pr_auc']:.4f}")

    # ---------------------------------------------------------------- Config B
    print("\n=== Config B (Config A + RATIO_B04_B08 + RATIO_B02_B04, 10 features) ===")
    b02, b04, b08 = bands[0], bands[2], bands[3]
    ratio_b04_b08 = indices.ratio_b04_b08(b04, b08).ravel()
    ratio_b02_b04 = indices.ratio_b02_b04(b02, b04).ravel()
    features_b = np.column_stack([features_a, ratio_b04_b08, ratio_b02_b04]).astype(np.float32)
    feature_names_b = [*feature_names_a, "RATIO_B04_B08", "RATIO_B02_B04"]

    train_b = base.train_evaluate(features_b, feature_names_b, gt_mask, polygon_ids)
    metrics_b = validation.probability_metrics(gt_flat, train_b["oof_probability"])
    print(f"  ROC-AUC = {metrics_b['roc_auc']:.4f}, PR-AUC = {metrics_b['pr_auc']:.4f}")
    print("  Importances (Config B) :",
          {k: round(v, 4) for k, v in train_b["feature_importances"].items()})

    # ---------------------------------------------------------------- Comparaison
    print("\n=== Tableau comparatif (PR-AUC / ROC-AUC, indépendant du seuil) ===")
    print(f"{'Config':38s}{'PR-AUC':>10s}{'ROC-AUC':>10s}")
    print(f"{'A (référence, 8 features)':38s}{metrics_a['pr_auc']:>10.4f}{metrics_a['roc_auc']:>10.4f}")
    print(f"{'B (+2 candidats MTDI, 10 features)':38s}{metrics_b['pr_auc']:>10.4f}{metrics_b['roc_auc']:>10.4f}")
    delta_pr = metrics_b["pr_auc"] - metrics_a["pr_auc"]
    delta_roc = metrics_b["roc_auc"] - metrics_a["roc_auc"]
    print(f"{'Delta B - A':38s}{delta_pr:>+10.4f}{delta_roc:>+10.4f}")

    print(f"\nImportance des 2 nouvelles features (Config B) :")
    print(f"  RATIO_B04_B08 : {train_b['feature_importances']['RATIO_B04_B08']:.4f}")
    print(f"  RATIO_B02_B04 : {train_b['feature_importances']['RATIO_B02_B04']:.4f}")

    if delta_pr > 0.005:
        verdict = "amélioration nette du PR-AUC avec les 2 candidats MTDI."
    elif delta_pr < -0.005:
        verdict = "le PR-AUC se dégrade avec les 2 candidats MTDI."
    else:
        verdict = "PAS d'amélioration mesurable du PR-AUC (écart dans le bruit) -- confirme, " \
                   "avec une métrique indépendante du seuil, le verdict déjà observé au seuil fixe."
    print(f"\nVerdict PR-AUC : {verdict}")

    # ---------------------------------------------------------------- Sujet séparé : seuil
    print("\n" + "=" * 78)
    print("SUJET SÉPARÉ (à traiter après MTDI, pas tranché ici) :")
    print("Le seuil de décision de production actuel (0.20) rate 35,7% de la vraie mangrove")
    print("sur l'ensemble de la scène (394/1103 pixels, rappel 64.3% -- voir")
    print("scripts/test_mtdi_threshold_recall.py). Le Kappa par zone (85 zones de faux positifs)")
    print("s'améliore avec un seuil plus haut, mais en bonne partie par un effet dégénéré")
    print("(moins de prédictions positives = moins d'erreurs mécaniquement sur des zones")
    print("majoritairement non-mangrove), pas par une vraie amélioration de détection.")
    print("=" * 78)


if __name__ == "__main__":
    main()
