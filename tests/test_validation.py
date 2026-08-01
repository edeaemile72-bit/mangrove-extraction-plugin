"""Tests de core.validation sur des cas synthétiques calculés à la main."""

import numpy as np

from mangrove_extraction.core.validation import confusion_matrix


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
