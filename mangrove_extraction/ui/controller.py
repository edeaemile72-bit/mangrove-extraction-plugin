"""Pont entre l'interface QGIS et la logique métier de core/.

Module pur Python : aucune dépendance à qgis.core / qgis.gui / qgis.PyQt.
C'est le seul rôle de ce fichier — orchestrer les appels core/ dans le bon
ordre et remonter leur résultat (ou leurs exceptions, non interceptées ici)
à l'appelant. Contrairement à mangrove_extraction/ui/mangrove_dialog.py, qui
concentre tout le code spécifique à QGIS (widgets, sélection de couches,
affichage), ce module reste testable avec pytest exactement comme core/
(voir tests/test_ui_controller.py) : c'est ce qui permet de vérifier le
« pont vers core/ » sans avoir besoin de lancer QGIS.

Comme requirements-dev.txt ne déclare aucune dépendance PyQt/qgis, un import
qgis.* introduit par erreur ici ferait échouer la collecte de
tests/test_ui_controller.py dans cet environnement — un garde-fou gratuit
pour cette règle de séparation.
"""

from datetime import datetime

from ..core.classification import BAND_ORDER, DEFAULT_DECISION_THRESHOLD, predict_raster, supervised_classification
from ..core.ground_truth import check_ground_truth_coverage, rasterize_ground_truth, rasterize_polygon_groups
from ..core.preprocessing import check_alignment, load_bands, resample_swir_bands, save_classification_raster, stack_bands

# Nom de la bande SWIR rééchantillonnée dans le dict retourné par resample_swir_bands().
_SWIR_BAND_NAME = "B11"


def _report_progress(progress_callback, stage_name, fraction):
    if progress_callback is not None:
        progress_callback(stage_name, fraction)


def run_classification_pipeline(
    band_paths,
    swir_b11_path,
    ground_truth_path,
    output_path,
    n_estimators=200,
    k_folds=5,
    decision_threshold=DEFAULT_DECISION_THRESHOLD,
    progress_callback=None,
):
    """Enchaîne le pipeline complet, du chargement des bandes au raster classifié écrit sur disque.

    Args:
        band_paths: dict {"B02": chemin, "B03": chemin, "B04": chemin, "B08": chemin} —
            voir core.preprocessing.load_bands(). Les 4 clés de core.classification.BAND_ORDER
            sont requises.
        swir_b11_path: chemin vers la bande B11 (résolution native 20 m) — voir
            core.preprocessing.resample_swir_bands().
        ground_truth_path: chemin vers le fichier vectoriel de vérité terrain (champ "Classe",
            0/1) — voir core.ground_truth.rasterize_ground_truth().
        output_path: chemin du GeoTIFF de sortie (raster classifié).
        n_estimators: nombre d'arbres du Random Forest (voir supervised_classification()).
        k_folds: nombre de folds de la validation croisée (voir supervised_classification()).
        decision_threshold: seuil appliqué à P(mangrove), transmis à la fois à
            supervised_classification() (métriques hors-échantillon rapportées à
            l'utilisateur) et à predict_raster() (raster de sortie), pour que les deux
            restent cohérents entre eux — voir core.classification.DEFAULT_DECISION_THRESHOLD
            et METHODOLOGY.md pour la justification du réglage par défaut (remplace
            class_weight="balanced" depuis le 2026-08-06).
        progress_callback: callable optionnel (stage_name: str, fraction: float) -> None,
            appelé après chaque étape du pipeline (fraction croissante de 0 à 1). N'a aucune
            dépendance Qt : c'est à l'appelant (mangrove_dialog.py) de le brancher sur une
            barre de progression QGIS s'il le souhaite.

    Returns:
        dict {"output_path": str, "score_mean": float, "score_std": float,
        "decision_threshold": float, "feature_importances": {nom_feature: importance},
        "confusion_matrix": ..., "classification_report": ..., "roc_auc": float,
        "pr_auc": float, "band_names": list[str], "computed_at": str} — les clés hors
        "band_names"/"computed_at" viennent directement de
        core.classification.supervised_classification() (toutes calculées
        hors-échantillon, voir sa docstring). "band_names" et "computed_at" sont des
        métadonnées de traçabilité (voir core.validation.export_metrics_to_excel()),
        construites ici — pas dans core/ — pour que ce dernier reste déterministe et
        testable sans dépendre de l'heure d'exécution.

    Raises:
        Toute exception levée par les fonctions core/ appelées (BandLoadError,
        AlignmentError, GroundTruthError, ClassificationError, RasterWriteError) est
        propagée telle quelle, sans être interceptée ici : l'interprétation et
        l'affichage d'une erreur à l'utilisateur sont la responsabilité de l'appelant
        (mangrove_dialog.py), pas de ce pont.
    """
    _report_progress(progress_callback, "Chargement des bandes R10", 0.0)
    bands = load_bands(band_paths)
    _report_progress(progress_callback, "Chargement des bandes R10", 0.05)

    swir_resampled = resample_swir_bands({_SWIR_BAND_NAME: swir_b11_path}, band_paths[BAND_ORDER[0]])
    swir_b11 = swir_resampled[_SWIR_BAND_NAME]["data"]
    _report_progress(progress_callback, "Rééchantillonnage de B11 (20 → 10 m)", 0.15)

    check_alignment(bands)
    _report_progress(progress_callback, "Vérification de l'alignement des bandes", 0.17)

    band_stack = stack_bands(bands, list(BAND_ORDER))
    _report_progress(progress_callback, "Empilement des bandes", 0.18)

    ground_truth_mask = rasterize_ground_truth(ground_truth_path, band_paths[BAND_ORDER[0]])
    _report_progress(progress_callback, "Rasterisation de la vérité terrain", 0.23)

    polygon_ids = rasterize_polygon_groups(ground_truth_path, band_paths[BAND_ORDER[0]])
    _report_progress(progress_callback, "Rasterisation des identifiants de polygone", 0.28)

    # Un CRS partagé (déjà vérifié par rasterize_ground_truth()/rasterize_polygon_groups())
    # n'empêche pas un recouvrement géométrique nul si la vérité terrain sélectionnée ne
    # correspond pas à la même zone que les bandes — vérifié explicitement ici, avant
    # d'entraîner quoi que ce soit, pour un message d'erreur actionnable plutôt qu'un
    # échec technique plus loin dans le pipeline (voir check_ground_truth_coverage()).
    check_ground_truth_coverage(polygon_ids)

    result = supervised_classification(
        band_stack,
        swir_b11,
        ground_truth_mask,
        polygon_ids,
        k_folds=k_folds,
        n_estimators=n_estimators,
        decision_threshold=decision_threshold,
    )
    _report_progress(progress_callback, "Entraînement du modèle (Random Forest, validation croisée)", 0.83)

    predicted_mask = predict_raster(result["model"], band_stack, swir_b11, decision_threshold=decision_threshold)
    _report_progress(progress_callback, "Prédiction sur la scène complète", 0.93)

    save_classification_raster(predicted_mask, band_paths[BAND_ORDER[0]], output_path)
    _report_progress(progress_callback, "Écriture du raster classifié", 0.98)

    _report_progress(progress_callback, "Terminé", 1.0)

    return {
        "output_path": output_path,
        "score_mean": result["score_mean"],
        "score_std": result["score_std"],
        "decision_threshold": result["decision_threshold"],
        "feature_importances": result["feature_importances"],
        "confusion_matrix": result["confusion_matrix"],
        "classification_report": result["classification_report"],
        "roc_auc": result["roc_auc"],
        "pr_auc": result["pr_auc"],
        "band_names": [*band_paths.keys(), _SWIR_BAND_NAME],
        "computed_at": datetime.now().isoformat(timespec="seconds"),
    }
