# -*- coding: utf-8 -*-
"""
Diagnostic ponctuel (suite) : retirer MNDWI (Config C) rapprochait
légèrement la Config A de la référence connue (0,035-0,071 Kappa zone
moyen ; 79-82/85 zones à Kappa nul) sans l'expliquer entièrement -- teste
maintenant si le SEUIL DE DÉCISION (P(mangrove) >= seuil => mangrove,
DEFAULT_DECISION_THRESHOLD=0.20 en production) est en cause.

Entraîne la Config A (8 features, config de production actuelle) UNE
SEULE FOIS pour récupérer les probabilités hors-échantillon (OOF) brutes,
puis balaie une grille de seuils sans ré-entraîner le Random Forest à
chaque fois (le seuillage est appliqué a posteriori sur des probabilités
déjà calculées -- même principe que
core.classification.find_optimal_threshold(), mais sur les zones plutôt
que sur les pixels de vérité terrain).
"""
import sys

import numpy as np

REPO_ROOT = r"C:\Users\HP\mangrove_extraction_plugin"
sys.path.insert(0, REPO_ROOT + r"\scripts")
sys.path.insert(0, REPO_ROOT)

import test_mtdi_features_rf as base  # noqa: E402
from mangrove_extraction.core import validation  # noqa: E402

THRESHOLD_GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)


def main():
    print("Construction des entrées (identique à test_mtdi_features_rf.py)...")
    bands, swir_b11, gt_mask, polygon_ids, zone_ids, height, width = base.build_inputs()

    print("Entraînement Config A (8 features, une seule fois, seuil ignoré ici : "
          "on récupère les probabilités OOF brutes)...")
    features_a, feature_names_a = base._build_features(bands, swir_b11)
    train_a = base.train_evaluate(features_a, feature_names_a, gt_mask, polygon_ids)

    gt_flat = gt_mask.ravel()
    zone_flat = zone_ids.ravel()
    probability = train_a["oof_probability"]

    print(f"\n=== Balayage du seuil de décision ({len(THRESHOLD_GRID)} valeurs, 0.05 à 0.95) ===")
    print(f"{'Seuil':>8s}{'Kappa zone moyen':>20s}{'Zones Kappa=0':>16s}{'Dans les 2 fourchettes':>26s}")

    rows = []
    for threshold in THRESHOLD_GRID:
        predicted = (probability >= threshold).astype(np.uint8)
        zone_eval = validation.evaluate_by_zone(gt_flat, predicted, zone_flat)
        summary = base.summarize_zone_eval(zone_eval)

        in_range_kappa = 0.035 <= summary["kappa_zone_moyen"] <= 0.071
        in_range_zero = 79 <= summary["n_zones_kappa_nul"] <= 82
        both = in_range_kappa and in_range_zero

        rows.append({
            "threshold": float(threshold),
            "kappa_zone_moyen": summary["kappa_zone_moyen"],
            "n_zones_kappa_nul": summary["n_zones_kappa_nul"],
            "n_zones": summary["n_zones"],
            "both_in_range": both,
        })
        marker = "  <-- OUI" if both else ""
        print(f"{threshold:>8.2f}{summary['kappa_zone_moyen']:>20.4f}"
              f"{summary['n_zones_kappa_nul']:>10d}/{summary['n_zones']:<5d}{str(both):>16s}{marker}")

    matches = [r for r in rows if r["both_in_range"]]
    print(f"\nSeuils tombant dans les DEUX fourchettes attendues simultanément (Kappa 0,035-0,071 "
          f"ET zones à Kappa nul 79-82/85) : {len(matches)}")
    for m in matches:
        print(f"  seuil={m['threshold']:.2f} : Kappa zone moyen={m['kappa_zone_moyen']:.4f}, "
              f"zones à Kappa nul={m['n_zones_kappa_nul']}/{m['n_zones']}")

    closest = min(rows, key=lambda r: abs(r["kappa_zone_moyen"] - 0.053))  # milieu de la fourchette 0.035-0.071
    print(f"\nSeuil le plus proche du milieu de la fourchette Kappa attendue (~0.053) : "
          f"{closest['threshold']:.2f} (Kappa zone moyen={closest['kappa_zone_moyen']:.4f}, "
          f"zones à Kappa nul={closest['n_zones_kappa_nul']}/{closest['n_zones']})")

    if matches:
        print("\n=> Le seuil de décision explique (au moins en partie) l'écart observé sur la Config A.")
    else:
        print("\n=> Aucun seuil testé ne reproduit simultanément les deux fourchettes attendues -- "
              "le seuil de décision seul n'explique pas l'écart, à chercher aussi du côté du "
              "sous-ensemble de zones ou d'une autre différence de protocole.")


if __name__ == "__main__":
    main()
