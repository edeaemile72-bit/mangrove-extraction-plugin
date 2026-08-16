# -*- coding: utf-8 -*-
"""
Avant de refaire le test MTDI (Config A vs Config B) au seuil 0.10 (celui
qui reproduit la référence connue sur les 85 zones de faux positifs,
voir scripts/test_mtdi_decision_threshold.py), vérifie l'EFFET DE CE
SEUIL SUR LE RAPPEL DE LA VRAIE MANGROVE, sur la vérité terrain complète
(les 172 polygones de sample_data/ground_truth/Mangrove_AOI.shp, champ
Classe -- pas seulement les 85 zones de faux positifs, qui ne
renseignent QUE sur les faux positifs, pas sur les faux négatifs/la
mangrove manquée ailleurs dans la scène).

Principe : les 85 zones de fp_digitizing_guide.gpkg sont par construction
des zones où le classificateur a produit des FAUX POSITIFS (mangrove
prédite à tort) -- un seuil plus haut y réduit mécaniquement les erreurs
(moins de prédictions positives = moins de faux positifs). Mais un seuil
plus haut réduit aussi les VRAIS positifs ailleurs dans la scène (rappel
de la vraie mangrove en baisse) -- une bonne performance sur les 85 zones
seule ne dit rien de ce compromis. Ce script complète donc le diagnostic
précédent avec la métrique manquante : le rappel (recall) sur les 1103
pixels de vérité terrain Classe=1 (mangrove), toute la scène.

Entraîne la Config A (8 features, production actuelle) UNE SEULE FOIS
(mêmes fonctions que test_mtdi_features_rf.py) pour récupérer les
probabilités hors-échantillon (OOF), puis balaie les mêmes seuils que
test_mtdi_decision_threshold.py -- pas de ré-entraînement par seuil.
"""
import sys

import numpy as np

REPO_ROOT = r"C:\Users\HP\mangrove_extraction_plugin"
sys.path.insert(0, REPO_ROOT + r"\scripts")
sys.path.insert(0, REPO_ROOT)

import test_mtdi_features_rf as base  # noqa: E402
from mangrove_extraction.core import validation  # noqa: E402

THRESHOLD_GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)
HIGHLIGHT_THRESHOLDS = {0.10, 0.20}


def main():
    print("Construction des entrées (identique aux scripts précédents)...")
    bands, swir_b11, gt_mask, polygon_ids, zone_ids, height, width = base.build_inputs()

    print("Entraînement Config A (8 features, une seule fois)...")
    features_a, feature_names_a = base._build_features(bands, swir_b11)
    train_a = base.train_evaluate(features_a, feature_names_a, gt_mask, polygon_ids)

    gt_flat = gt_mask.ravel()
    zone_flat = zone_ids.ravel()
    probability = train_a["oof_probability"]

    mangrove_mask = gt_flat == 1
    non_mangrove_mask = gt_flat == 0
    n_mangrove = int(mangrove_mask.sum())
    n_non_mangrove = int(non_mangrove_mask.sum())
    print(f"  {n_mangrove} pixels vérité terrain Classe=1 (mangrove) sur {n_mangrove + n_non_mangrove} "
          f"pixels de la scène (172 polygones, Mangrove_AOI.shp)")

    print(f"\n=== Rappel de la vraie mangrove (toute la scène) vs Kappa zones (85 zones FP) "
          f"selon le seuil ===")
    print(f"{'Seuil':>8s}{'Rappel mangrove':>18s}{'Mangrove ratée':>18s}{'Précision':>12s}"
          f"{'Kappa zone moyen':>18s}{'Zones Kappa=0':>16s}")

    rows = []
    for threshold in THRESHOLD_GRID:
        predicted = (probability >= threshold).astype(np.uint8)

        true_positive = int(np.sum(predicted[mangrove_mask] == 1))
        false_negative = n_mangrove - true_positive
        recall = true_positive / n_mangrove if n_mangrove else float("nan")

        predicted_positive = int(np.sum(predicted == 1))
        precision = true_positive / predicted_positive if predicted_positive else float("nan")

        zone_eval = validation.evaluate_by_zone(gt_flat, predicted, zone_flat)
        summary = base.summarize_zone_eval(zone_eval)

        rows.append({
            "threshold": float(threshold),
            "recall_mangrove": recall,
            "n_mangrove_missed": false_negative,
            "precision": precision,
            "kappa_zone_moyen": summary["kappa_zone_moyen"],
            "n_zones_kappa_nul": summary["n_zones_kappa_nul"],
            "n_zones": summary["n_zones"],
        })

        marker = "  <--" if round(threshold, 2) in HIGHLIGHT_THRESHOLDS else ""
        print(f"{threshold:>8.2f}{recall:>17.1%} {false_negative:>10d}/{n_mangrove:<5d}"
              f"{precision:>11.1%} {summary['kappa_zone_moyen']:>17.4f}"
              f"{summary['n_zones_kappa_nul']:>10d}/{summary['n_zones']:<5d}{marker}")

    r10 = next(r for r in rows if r["threshold"] == 0.10)
    r20 = next(r for r in rows if r["threshold"] == 0.20)
    print(f"\n=== Comparaison directe seuil=0.10 (reproduit la référence sur les zones) "
          f"vs seuil=0.20 (production actuelle) ===")
    print(f"  Rappel mangrove   : {r10['recall_mangrove']:.1%} (seuil 0.10) vs "
          f"{r20['recall_mangrove']:.1%} (seuil 0.20)  "
          f"-> {r10['n_mangrove_missed'] - r20['n_mangrove_missed']:+d} pixels mangrove ratés "
          f"en plus au seuil 0.10")
    print(f"  Précision         : {r10['precision']:.1%} (seuil 0.10) vs {r20['precision']:.1%} (seuil 0.20)")
    print(f"  Kappa zone moyen  : {r10['kappa_zone_moyen']:.4f} (seuil 0.10) vs "
          f"{r20['kappa_zone_moyen']:.4f} (seuil 0.20)")
    print(f"  Zones à Kappa nul : {r10['n_zones_kappa_nul']}/85 (seuil 0.10) vs "
          f"{r20['n_zones_kappa_nul']}/85 (seuil 0.20)")

    if r10["recall_mangrove"] < r20["recall_mangrove"]:
        print(f"\n=> Le seuil 0.10 (qui reproduit la référence sur les 85 zones) RATE PLUS DE VRAIE "
              f"MANGROVE ({r10['recall_mangrove']:.1%} de rappel) que le seuil 0.20 actuel "
              f"({r20['recall_mangrove']:.1%}). Bon score sur les zones de faux positifs, moins bon "
              f"sur la détection réelle -- compromis à trancher avant de choisir le seuil pour la "
              f"suite du test MTDI.")
    else:
        print("\n=> Le seuil 0.10 n'entraîne pas de perte de rappel mangrove par rapport à 0.20.")


if __name__ == "__main__":
    main()
