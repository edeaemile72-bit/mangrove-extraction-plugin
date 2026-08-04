"""Tests de core.validation sur des cas synthétiques calculés à la main."""

import numpy as np
import pytest

import openpyxl

from mangrove_extraction.core.validation import (
    ValidationExportError,
    classification_report,
    confusion_matrix,
    evaluate_by_zone,
    export_metrics_to_excel,
    probability_metrics,
)


def test_confusion_matrix_matches_hand_computed_case():
    # Vérité : 3 non-mangrove (0,1,2), 4 mangrove (3,4,5,6).
    # Prédiction : index 2 (vrai 0) prédit 1 -> 1 FP ; index 5,6 (vrais 1) prédits 0 -> 2 FN.
    # Calcul à la main : TN=2, FP=1, FN=2, TP=2.
    y_true = np.array([0, 0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 1, 0, 0])

    result = confusion_matrix(y_true, y_pred)

    assert result["labels"] == [0, 1]
    np.testing.assert_array_equal(result["matrix"], np.array([[2, 1], [2, 2]]))


def test_confusion_matrix_returns_2x2_even_when_a_class_is_absent():
    # Aucun pixel mangrove ni prédit ni vrai dans cet échantillon : sans labels=[0,1]
    # explicite, sklearn renverrait une matrice 1x1 au lieu de (2, 2).
    y_true = np.array([0, 0, 0, 0])
    y_pred = np.array([0, 0, 0, 0])

    result = confusion_matrix(y_true, y_pred)

    assert result["matrix"].shape == (2, 2)
    np.testing.assert_array_equal(result["matrix"], np.array([[4, 0], [0, 0]]))


def test_classification_report_matches_hand_computed_case():
    # Même cas que test_confusion_matrix_matches_hand_computed_case (TN=2,FP=1,FN=2,TP=2).
    # Calcul à la main :
    #   accuracy = (TN+TP)/7 = 4/7
    #   precision_0 = TN/(TN+FN) = 2/4 = 0.5 ; recall_0 = TN/(TN+FP) = 2/3 ; f1_0 = 4/7
    #   precision_1 = TP/(TP+FP) = 2/3 ; recall_1 = TP/(TP+FN) = 2/4 = 0.5 ; f1_1 = 4/7
    #   Kappa : po=4/7, marges vraies=3/7,4/7, marges prédites=4/7,3/7 ->
    #   pe=2*(3/7*4/7)=24/49, kappa=(po-pe)/(1-pe)=(28/49-24/49)/(25/49)=4/25=0.16
    y_true = np.array([0, 0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 1, 0, 0])

    result = classification_report(y_true, y_pred)

    assert result["accuracy"] == pytest.approx(4 / 7)
    assert result["cohen_kappa"] == pytest.approx(0.16)

    assert result["per_class"][0]["precision"] == pytest.approx(0.5)
    assert result["per_class"][0]["recall"] == pytest.approx(2 / 3)
    assert result["per_class"][0]["f1"] == pytest.approx(4 / 7)
    assert result["per_class"][0]["support"] == 3

    assert result["per_class"][1]["precision"] == pytest.approx(2 / 3)
    assert result["per_class"][1]["recall"] == pytest.approx(0.5)
    assert result["per_class"][1]["f1"] == pytest.approx(4 / 7)
    assert result["per_class"][1]["support"] == 4


def test_classification_report_perfect_agreement_gives_kappa_one():
    # y_true et y_pred identiques et constants : Kappa mathématiquement indéfini (0/0),
    # traité par convention comme un accord parfait (1.0), pas comme un NaN.
    y_true = np.array([1, 1, 1, 1])
    y_pred = np.array([1, 1, 1, 1])

    result = classification_report(y_true, y_pred)

    assert result["accuracy"] == pytest.approx(1.0)
    assert result["cohen_kappa"] == pytest.approx(1.0)
    assert not np.isnan(result["cohen_kappa"])


def test_probability_metrics_perfect_separation_gives_auc_one():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

    result = probability_metrics(y_true, y_score)

    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["pr_auc"] == pytest.approx(1.0)


def test_probability_metrics_perfectly_reversed_gives_roc_auc_zero():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])

    result = probability_metrics(y_true, y_score)

    assert result["roc_auc"] == pytest.approx(0.0)


def test_probability_metrics_mixed_case_bounded_between_zero_and_one():
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    y_score = np.array([0.2, 0.9, 0.4, 0.3, 0.1, 0.6, 0.7, 0.5])

    result = probability_metrics(y_true, y_score)

    assert 0.0 <= result["roc_auc"] <= 1.0
    assert 0.0 <= result["pr_auc"] <= 1.0


def _find_row(worksheet, label):
    for row in worksheet.iter_rows(values_only=True):
        if row and row[0] == label:
            return row
    raise AssertionError(f"Ligne '{label}' introuvable dans la feuille.")


def _build_sample_result_and_metadata():
    # Même cas que test_classification_report_matches_hand_computed_case (TN=2,FP=1,FN=2,TP=2,
    # accuracy=4/7, kappa=0.16).
    y_true = np.array([0, 0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 1, 0, 0])

    result = {
        "score_mean": 0.16,
        "score_std": 0.02,
        "classification_report": classification_report(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "roc_auc": 0.75,
        "pr_auc": 0.65,
        "feature_importances": {
            "B02": 0.1, "B03": 0.1, "B04": 0.1, "B08": 0.1,
            "NDVI": 0.2, "NDWI": 0.15, "MNDWI": 0.15, "B11": 0.1,
        },
        "band_names": ["B02", "B03", "B04", "B08", "B11"],
        "computed_at": "2026-08-04T10:00:00",
    }
    metadata = {
        "computed_at": result["computed_at"],
        "n_estimators": 50,
        "n_features": len(result["feature_importances"]),
        "band_names": result["band_names"],
    }
    return result, metadata


def test_export_metrics_to_excel_writes_expected_values(tmp_path):
    result, metadata = _build_sample_result_and_metadata()
    output_path = str(tmp_path / "rapport.xlsx")

    returned_path = export_metrics_to_excel(result, metadata, output_path)

    assert returned_path == output_path
    workbook = openpyxl.load_workbook(output_path)
    sheet = workbook["Résumé"]

    assert sheet.cell(row=1, column=1).value == "Rapport de classification — Mangrove Extraction"
    assert _find_row(sheet, "Date/heure du calcul : 2026-08-04T10:00:00")
    assert _find_row(sheet, "Nombre d'arbres (n_estimators) : 50")
    assert _find_row(sheet, "Nombre de features : 8")
    assert _find_row(sheet, "Bandes en entrée : B02, B03, B04, B08, B11")

    assert _find_row(sheet, "Accuracy")[1] == pytest.approx(4 / 7)
    assert _find_row(sheet, "ROC-AUC")[1] == pytest.approx(0.75)
    assert _find_row(sheet, "PR-AUC")[1] == pytest.approx(0.65)
    assert _find_row(sheet, "Précision — Non-mangrove")[1] == pytest.approx(0.5)
    assert _find_row(sheet, "Rappel — Mangrove")[1] == pytest.approx(0.5)
    assert _find_row(sheet, "Support (pixels) — Mangrove")[1] == 4

    non_mangrove_row = _find_row(sheet, "Réf. non-mangrove")
    assert non_mangrove_row[1] == 2  # TN
    assert non_mangrove_row[2] == 1  # FP
    mangrove_row = _find_row(sheet, "Réf. mangrove")
    assert mangrove_row[1] == 2  # FN
    assert mangrove_row[2] == 2  # TP


def test_export_metrics_to_excel_raises_on_missing_key(tmp_path):
    result, metadata = _build_sample_result_and_metadata()
    del result["confusion_matrix"]
    output_path = str(tmp_path / "rapport.xlsx")

    with pytest.raises(ValidationExportError):
        export_metrics_to_excel(result, metadata, output_path)


def test_export_metrics_to_excel_raises_on_unwritable_path(tmp_path):
    result, metadata = _build_sample_result_and_metadata()
    output_path = str(tmp_path / "dossier_inexistant" / "rapport.xlsx")

    with pytest.raises(ValidationExportError):
        export_metrics_to_excel(result, metadata, output_path)


def test_evaluate_by_zone_hand_computed_and_sorted_worst_first():
    # Zone 1 : parfaitement classée (3/3) -> Kappa indéfini -> 1.0 par convention.
    # Zone 2 : 1 erreur sur 4 (TN=1,FP=1,FN=1,TP=1) -> po=pe=0.5 -> Kappa=0.0 (calcul à la main).
    # Zone 0 (fond) : exclue par défaut (include_background=False).
    zone_ids = np.array([1, 1, 1, 2, 2, 2, 2, 0, 0])
    y_true = np.array([1, 1, 1, 0, 0, 1, 1, 0, 1])
    y_pred = np.array([1, 1, 1, 0, 1, 1, 0, 0, 0])

    result = evaluate_by_zone(y_true, y_pred, zone_ids)

    assert set(result["reports"].keys()) == {1, 2}  # zone 0 exclue par défaut

    assert result["reports"][1]["cohen_kappa"] == pytest.approx(1.0)
    assert result["reports"][1]["accuracy"] == pytest.approx(1.0)

    assert result["reports"][2]["cohen_kappa"] == pytest.approx(0.0)
    assert result["reports"][2]["accuracy"] == pytest.approx(0.5)

    kappas = [entry["cohen_kappa"] for entry in result["summary"]]
    assert kappas == sorted(kappas)
    assert result["summary"][0]["zone_id"] == 2  # zone la moins bien classée en premier
    assert result["summary"][0]["n_pixels"] == 4
    assert result["summary"][-1]["zone_id"] == 1


def test_evaluate_by_zone_include_background_true_adds_zone_zero():
    zone_ids = np.array([1, 1, 1, 2, 2, 2, 2, 0, 0])
    y_true = np.array([1, 1, 1, 0, 0, 1, 1, 0, 1])
    y_pred = np.array([1, 1, 1, 0, 1, 1, 0, 0, 0])

    result_default = evaluate_by_zone(y_true, y_pred, zone_ids)
    result_with_bg = evaluate_by_zone(y_true, y_pred, zone_ids, include_background=True)

    assert 0 not in result_default["reports"]
    assert 0 in result_with_bg["reports"]
    assert set(result_with_bg["reports"].keys()) == {0, 1, 2}
