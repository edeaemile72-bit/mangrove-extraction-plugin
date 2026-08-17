# -*- coding: utf-8 -*-
"""
Recalcul unifie pour l'article scientifique : les tableaux 4.1 (seuillage
NDVI vs RF) et 4.3 (configs SWIR A/B/C/D) du brouillon de Resultats avaient
ete calcules a des dates differentes, sous des reglages differents
(class_weight="balanced", verite terrain a 176 polygones, avant la
decision du seuillage a posteriori du 2026-08-06). Ce script recalcule
les deux sous UN SEUL protocole coherent, celui de production actuel :

  - Verite terrain courante (172 polygones, post-correction contamination
    eau/fourre littoral).
  - class_weight=None, decision_threshold=0.20 (defaut de production,
    voir core.classification.DEFAULT_DECISION_THRESHOLD).
  - Decoupage deterministe par polygone (core.classification._fold_splits).

Reutilise les memes briques que scripts/test_mtdi_features_rf.py.
"""
import sys

import numpy as np
from sklearn.metrics import cohen_kappa_score

REPO_ROOT = r"C:\Users\HP\mangrove_extraction_plugin"
sys.path.insert(0, REPO_ROOT + r"\scripts")
sys.path.insert(0, REPO_ROOT)

import test_mtdi_features_rf as base  # noqa: E402
from mangrove_extraction.core import ground_truth, validation  # noqa: E402
from mangrove_extraction.core.classification import (  # noqa: E402
    DEFAULT_DECISION_THRESHOLD, find_optimal_threshold,
)

GROUND_TRUTH_PATH = base.GROUND_TRUTH_PATH
CLASS_FIELD = "descriptio"


def rasterize_class_mask(class_name, transform, shape):
    """Masque booleen (H,W) : True la ou descriptio == class_name."""
    import numpy as np
    from pyogrio.raw import read as read_vector
    from rasterio.features import rasterize
    from shapely import wkb
    from shapely.geometry import mapping

    meta, _index, geometry_wkb, field_data = read_vector(GROUND_TRUTH_PATH)
    fields = list(meta["fields"])
    labels = field_data[fields.index(CLASS_FIELD)]
    keep = np.where(labels == class_name)[0]
    geoms = [mapping(wkb.loads(geometry_wkb[i])) for i in keep]
    if not geoms:
        return np.zeros(shape, dtype=bool)
    shapes = [(g, 1) for g in geoms]
    mask = rasterize(shapes=shapes, out_shape=shape, transform=transform, fill=0,
                      dtype="uint8", all_touched=False)
    return mask.astype(bool)


def main():
    print("Construction des entrees (verite terrain courante, 172 polygones)...")
    bands, swir_b11, gt_mask, polygon_ids, zone_ids, height, width = base.build_inputs()
    gt_flat = gt_mask.ravel()

    features_full, feature_names_full = base._build_features(bands, swir_b11)
    # Ordre : B02,B03,B04,B08,NDVI,NDWI,MNDWI,B11 (indices 0..7)
    idx = {name: i for i, name in enumerate(feature_names_full)}

    configs = {
        "A (base, 6 feat.)": ["B02", "B03", "B04", "B08", "NDVI", "NDWI"],
        "B (+MNDWI, 7 feat.)": ["B02", "B03", "B04", "B08", "NDVI", "NDWI", "MNDWI"],
        "C (+MNDWI+B11, 8 feat., production)": ["B02", "B03", "B04", "B08", "NDVI", "NDWI", "MNDWI", "B11"],
        "D (+B11 seul, 7 feat.)": ["B02", "B03", "B04", "B08", "NDVI", "NDWI", "B11"],
    }

    from mangrove_extraction.core import preprocessing
    reference_transform = None
    with __import__("rasterio").open(base.R10_BAND_PATHS["B02"]) as ref:
        reference_transform = ref.transform

    print("Rasterisation du masque Cocoteraie (pour le taux de faux positifs)...")
    cocoteraie_mask = rasterize_class_mask("Cocoteraie", reference_transform, (height, width)).ravel()
    n_cocoteraie_px = int(cocoteraie_mask.sum())
    print(f"  {n_cocoteraie_px} pixels Cocoteraie rasterises")

    print("\n=== Recalcul unifie des 4 configurations (class_weight=None, seuil=0.20, "
          "172 polygones) ===")
    rows = []
    for name, feat_names in configs.items():
        cols = [idx[f] for f in feat_names]
        features = features_full[:, cols]
        train = base.train_evaluate(features, feat_names, gt_mask, polygon_ids,
                                     decision_threshold=DEFAULT_DECISION_THRESHOLD)

        zone_eval = validation.evaluate_by_zone(gt_flat, train["oof_predicted"], zone_ids.ravel())
        summary = base.summarize_zone_eval(zone_eval)

        cocoteraie_fp = int(np.sum((train["oof_predicted"] == 1) & cocoteraie_mask & (gt_flat == 0)))
        cocoteraie_fp_rate = cocoteraie_fp / n_cocoteraie_px if n_cocoteraie_px else float("nan")

        print(f"\n{name} :")
        print(f"  Kappa pixels (GroupKFold) = {train['score_mean']:.4f} +/- {train['score_std']:.4f}")
        print(f"  Kappa zone moyen (85 zones) = {summary['kappa_zone_moyen']:.4f}, "
              f"zones a Kappa nul = {summary['n_zones_kappa_nul']}/{summary['n_zones']}")
        print(f"  Cocoteraie FP = {cocoteraie_fp}/{n_cocoteraie_px} ({cocoteraie_fp_rate:.2%})")

        rows.append({
            "config": name,
            "n_features": len(feat_names),
            "kappa_pixels": train["score_mean"],
            "kappa_pixels_std": train["score_std"],
            "kappa_zone_moyen": summary["kappa_zone_moyen"],
            "n_zones_kappa_nul": summary["n_zones_kappa_nul"],
            "n_zones": summary["n_zones"],
            "cocoteraie_fp": cocoteraie_fp,
            "cocoteraie_fp_rate": cocoteraie_fp_rate,
        })

    print("\n=== Tableau recapitulatif (unifie, class_weight=None, seuil=0.20) ===")
    print(f"{'Config':38s}{'Kappa pixels':>14s}{'Kappa zone':>12s}{'Zones=0':>10s}{'Cocoteraie FP':>15s}")
    for r in rows:
        print(f"{r['config']:38s}{r['kappa_pixels']:>14.4f}{r['kappa_zone_moyen']:>12.4f}"
              f"{r['n_zones_kappa_nul']:>4d}/{r['n_zones']:<5d}"
              f"{r['cocoteraie_fp']:>6d}/{n_cocoteraie_px:<5d}({r['cocoteraie_fp_rate']:.1%})")

    # ---------------------------------------------------- NDVI threshold vs RF (config C)
    print("\n=== Seuillage NDVI (grille) vs RF Config C, meme protocole, verite terrain courante ===")
    ndvi_full = __import__("mangrove_extraction.core.indices", fromlist=["ndvi"]).ndvi(
        bands[3], bands[2]
    ).ravel()
    ndvi_result = find_optimal_threshold(ndvi_full, gt_mask, polygon_ids, k_folds=5, n_thresholds=101)
    print(f"  Seuillage NDVI : meilleur seuil = {ndvi_result['best_threshold']:.4f}, "
          f"Kappa moyen = {ndvi_result['score_mean']:.4f} +/- {ndvi_result['score_std']:.4f}")

    config_c = next(r for r in rows if r["config"].startswith("C "))
    print(f"  RF Config C (seuil=0.20) : Kappa moyen = {config_c['kappa_pixels']:.4f} "
          f"+/- {config_c['kappa_pixels_std']:.4f}")
    print(f"  Ecart RF - seuillage NDVI : {config_c['kappa_pixels'] - ndvi_result['score_mean']:+.4f}")

    import csv
    out_path = REPO_ROOT + r"\experiments\mtdi_exploration\outputs\article_unified_recompute.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nTableau ecrit : {out_path}")


if __name__ == "__main__":
    main()
