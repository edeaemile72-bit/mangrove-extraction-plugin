"""Tests de core.classification sur les données réelles (sample_data/subset/ + sample_data/ground_truth/)."""

from pathlib import Path

import numpy as np
import pytest

from mangrove_extraction.core.band_discovery import RANDOM_STATE, _stable_fold_assignment
from mangrove_extraction.core.classification import (
    BAND_ORDER,
    DEFAULT_DECISION_THRESHOLD,
    ClassificationError,
    compare_classification_methods,
    find_optimal_threshold,
    predict_raster,
    supervised_classification,
    threshold_classification,
)
from mangrove_extraction.core.ground_truth import rasterize_ground_truth, rasterize_polygon_groups
from mangrove_extraction.core.indices import ndvi
from mangrove_extraction.core.preprocessing import load_bands, resample_swir_bands, stack_bands

SUBSET_DIR = Path(__file__).resolve().parent.parent / "sample_data" / "subset"
R20M_DIR = Path(__file__).resolve().parent.parent / "sample_data" / "R20m"
GROUND_TRUTH_DIR = Path(__file__).resolve().parent.parent / "sample_data" / "ground_truth"
PREFIX = "T31NDH_20260527T100551"

BAND_PATHS = {
    "B02": str(SUBSET_DIR / f"{PREFIX}_B02_10m_subset.tif"),
    "B03": str(SUBSET_DIR / f"{PREFIX}_B03_10m_subset.tif"),
    "B04": str(SUBSET_DIR / f"{PREFIX}_B04_10m_subset.tif"),
    "B08": str(SUBSET_DIR / f"{PREFIX}_B08_10m_subset.tif"),
}
SWIR_PATHS = {"B11": str(R20M_DIR / f"{PREFIX}_B11_20m_clip.tif")}
VECTOR_PATH = str(GROUND_TRUTH_DIR / "Mangrove_AOI.shp")

# Random Forest allégé pour des tests rapides (la valeur par défaut de production est 200).
_TEST_N_ESTIMATORS = 30


@pytest.fixture(scope="module")
def bands():
    return load_bands(BAND_PATHS)


@pytest.fixture(scope="module")
def band_stack(bands):
    return stack_bands(bands, list(BAND_ORDER))


@pytest.fixture(scope="module")
def swir_b11():
    return resample_swir_bands(SWIR_PATHS, BAND_PATHS["B02"])["B11"]["data"]


@pytest.fixture(scope="module")
def ndvi_array(bands):
    return ndvi(bands["B08"]["data"], bands["B04"]["data"])


@pytest.fixture(scope="module")
def ground_truth_mask():
    return rasterize_ground_truth(VECTOR_PATH, BAND_PATHS["B02"])


@pytest.fixture(scope="module")
def polygon_ids():
    return rasterize_polygon_groups(VECTOR_PATH, BAND_PATHS["B02"])


def test_threshold_classification_produces_coherent_binary_mask():
    index_array = np.array([-0.5, -0.1, 0.0, 0.1, 0.3, 0.8], dtype=np.float32)

    result = threshold_classification(index_array, threshold=0.1)

    assert result.dtype == np.uint8
    assert result.shape == index_array.shape
    assert set(np.unique(result)) <= {0, 1}
    np.testing.assert_array_equal(result, np.array([0, 0, 0, 1, 1, 1], dtype=np.uint8))


def test_find_optimal_threshold_runs_and_returns_plausible_threshold(ndvi_array, ground_truth_mask, polygon_ids):
    result = find_optimal_threshold(ndvi_array, ground_truth_mask, polygon_ids, k_folds=5, n_thresholds=41)

    assert -1.0 <= result["best_threshold"] <= 1.0
    assert not np.isnan(result["score_mean"])
    assert not np.isnan(result["score_std"])
    assert result["metric"] == "cohen_kappa"
    assert len(result["curve"]) == 41
    assert all(-1.0 <= entry["kappa_mean"] <= 1.0 for entry in result["curve"])
    assert not any(np.isnan(entry["kappa_mean"]) for entry in result["curve"])


def test_no_polygon_split_across_train_and_test_folds(ground_truth_mask, polygon_ids):
    """Reprend la vérification de non-fuite de tests/test_band_discovery.py, appliquée
    au découpage de folds construit par core.classification (_fold_splits), qui doit
    utiliser le même protocole déterministe par polygone que core/band_discovery.py."""
    groups = polygon_ids.ravel()
    fold_assignment = _stable_fold_assignment(groups, k_folds=5, salt=RANDOM_STATE)

    for fold in range(5):
        train_polygons = set(np.unique(groups[fold_assignment != fold])) - {0}
        test_polygons = set(np.unique(groups[fold_assignment == fold])) - {0}
        assert train_polygons.isdisjoint(test_polygons), "un même polygone apparaît en train ET en test"


def test_supervised_classification_returns_model_score_and_importances(
    band_stack, swir_b11, ground_truth_mask, polygon_ids
):
    result = supervised_classification(
        band_stack, swir_b11, ground_truth_mask, polygon_ids, k_folds=5, n_estimators=_TEST_N_ESTIMATORS
    )

    assert hasattr(result["model"], "predict")
    assert not np.isnan(result["score_mean"])
    assert not np.isnan(result["score_std"])
    assert set(result["feature_importances"].keys()) == {
        "B02", "B03", "B04", "B08", "NDVI", "NDWI", "MNDWI", "B11",
    }
    assert abs(sum(result["feature_importances"].values()) - 1.0) < 1e-6


def test_supervised_classification_returns_out_of_sample_validation_metrics(
    band_stack, swir_b11, ground_truth_mask, polygon_ids
):
    result = supervised_classification(
        band_stack, swir_b11, ground_truth_mask, polygon_ids, k_folds=5, n_estimators=_TEST_N_ESTIMATORS
    )

    assert result["confusion_matrix"]["matrix"].shape == (2, 2)
    assert result["confusion_matrix"]["matrix"].sum() == ground_truth_mask.size

    report = result["classification_report"]
    assert set(report["per_class"].keys()) == {0, 1}
    assert 0.0 <= report["accuracy"] <= 1.0
    assert report["per_class"][1]["support"] == int(np.asarray(ground_truth_mask).sum())

    assert 0.0 <= result["roc_auc"] <= 1.0
    assert 0.0 <= result["pr_auc"] <= 1.0


def test_supervised_classification_raises_without_swir_b11(band_stack, ground_truth_mask, polygon_ids):
    with pytest.raises(ClassificationError):
        supervised_classification(
            band_stack, None, ground_truth_mask, polygon_ids, k_folds=5, n_estimators=_TEST_N_ESTIMATORS
        )


def test_predict_raster_returns_full_scene_mask(band_stack, swir_b11, ground_truth_mask, polygon_ids):
    result = supervised_classification(
        band_stack, swir_b11, ground_truth_mask, polygon_ids, k_folds=5, n_estimators=_TEST_N_ESTIMATORS
    )

    predicted = predict_raster(result["model"], band_stack, swir_b11)

    assert predicted.shape == ground_truth_mask.shape
    assert predicted.dtype == np.uint8
    assert set(np.unique(predicted)) <= {0, 1}


def test_predict_raster_raises_on_missing_swir_b11(band_stack, swir_b11, ground_truth_mask, polygon_ids):
    result = supervised_classification(
        band_stack, swir_b11, ground_truth_mask, polygon_ids, k_folds=5, n_estimators=_TEST_N_ESTIMATORS
    )

    with pytest.raises(ClassificationError):
        predict_raster(result["model"], band_stack, None)


def test_supervised_classification_default_class_weight_and_threshold(
    band_stack, swir_b11, ground_truth_mask, polygon_ids
):
    """Verrouille le réglage par défaut décidé le 2026-08-06 (voir METHODOLOGY.md) :
    class_weight=None + decision_threshold=DEFAULT_DECISION_THRESHOLD (0,20), plutôt que
    class_weight="balanced" au seuil implicite 0,5."""
    result = supervised_classification(
        band_stack, swir_b11, ground_truth_mask, polygon_ids, k_folds=5, n_estimators=_TEST_N_ESTIMATORS
    )

    assert result["class_weight"] is None
    assert result["decision_threshold"] == DEFAULT_DECISION_THRESHOLD


def test_supervised_classification_lower_threshold_increases_recall(
    band_stack, swir_b11, ground_truth_mask, polygon_ids
):
    """Un seuil de décision plus bas doit classer au moins autant de pixels en mangrove
    (jamais moins) : propriété de monotonie attendue d'un seuillage sur une probabilité,
    indépendante de la valeur numérique exacte retenue par ailleurs."""
    low = supervised_classification(
        band_stack,
        swir_b11,
        ground_truth_mask,
        polygon_ids,
        k_folds=5,
        n_estimators=_TEST_N_ESTIMATORS,
        decision_threshold=0.10,
    )
    high = supervised_classification(
        band_stack,
        swir_b11,
        ground_truth_mask,
        polygon_ids,
        k_folds=5,
        n_estimators=_TEST_N_ESTIMATORS,
        decision_threshold=0.50,
    )

    low_recall = low["classification_report"]["per_class"][1]["recall"]
    high_recall = high["classification_report"]["per_class"][1]["recall"]
    assert low_recall >= high_recall


def test_predict_raster_decision_threshold_changes_predicted_mangrove_count(
    band_stack, swir_b11, ground_truth_mask, polygon_ids
):
    """predict_raster() doit refléter decision_threshold (pas un seuil implicite figé à
    0,5 via model.predict()) : un seuil plus bas ne peut produire moins de pixels mangrove
    qu'un seuil plus haut, sur la même scène et le même modèle entraîné."""
    result = supervised_classification(
        band_stack, swir_b11, ground_truth_mask, polygon_ids, k_folds=5, n_estimators=_TEST_N_ESTIMATORS
    )

    low_threshold_mask = predict_raster(result["model"], band_stack, swir_b11, decision_threshold=0.10)
    high_threshold_mask = predict_raster(result["model"], band_stack, swir_b11, decision_threshold=0.80)

    assert int(low_threshold_mask.sum()) >= int(high_threshold_mask.sum())


def test_compare_classification_methods_returns_structured_comparison(
    band_stack, swir_b11, ground_truth_mask, polygon_ids
):
    comparison = compare_classification_methods(
        band_stack, swir_b11, ground_truth_mask, polygon_ids, k_folds=5, n_thresholds=21, n_estimators=_TEST_N_ESTIMATORS
    )

    assert not isinstance(comparison, bool)
    for key in ("threshold_method", "random_forest_method"):
        assert key in comparison
        assert "score_mean" in comparison[key]

    assert "score_diff_rf_minus_threshold" in comparison
    assert isinstance(comparison["random_forest_beats_threshold"], (bool, np.bool_))
    assert not np.isnan(comparison["score_diff_rf_minus_threshold"])
