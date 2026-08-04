"""Tests de core.validation sur des cas synthétiques calculés à la main."""

import numpy as np
import pytest

from mangrove_extraction.core.validation import (
    classification_report,
    confusion_matrix,
    evaluate_by_zone,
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
