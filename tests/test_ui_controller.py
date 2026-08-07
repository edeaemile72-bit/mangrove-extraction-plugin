"""Tests du pont UI -> core (mangrove_extraction.ui.controller), sur données réelles.

Aucun import qgis.* dans ce fichier ni dans le module testé : ce test vérifie
justement que le pont reste utilisable (et testable) sans QGIS installé.
"""

import json
from pathlib import Path

import pytest
import rasterio

from mangrove_extraction.ui.controller import run_classification_pipeline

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
SWIR_B11_PATH = str(R20M_DIR / f"{PREFIX}_B11_20m_clip.tif")
GROUND_TRUTH_PATH = str(GROUND_TRUTH_DIR / "Mangrove_AOI.shp")

# Random Forest allégé pour des tests rapides (la valeur par défaut de production est 200).
_TEST_N_ESTIMATORS = 30


def test_run_classification_pipeline_produces_valid_geotiff(tmp_path):
    output_path = str(tmp_path / "classification.tif")

    result = run_classification_pipeline(
        BAND_PATHS, SWIR_B11_PATH, GROUND_TRUTH_PATH, output_path, n_estimators=_TEST_N_ESTIMATORS
    )

    assert result["output_path"] == output_path
    with rasterio.open(output_path) as written:
        assert written.count == 1
        data = written.read(1)
        assert set(data.ravel().tolist()) <= {0, 1}

    assert not (result["score_mean"] != result["score_mean"])  # pas NaN
    assert -1.0 <= result["score_mean"] <= 1.0
    assert set(result["feature_importances"].keys()) == {
        "B02", "B03", "B04", "B08", "NDVI", "NDWI", "MNDWI", "B11",
    }

    assert result["confusion_matrix"]["matrix"].shape == (2, 2)
    assert set(result["classification_report"]["per_class"].keys()) == {0, 1}
    assert 0.0 <= result["roc_auc"] <= 1.0
    assert 0.0 <= result["pr_auc"] <= 1.0

    assert result["band_names"] == ["B02", "B03", "B04", "B08", "B11"]
    assert isinstance(result["computed_at"], str) and result["computed_at"]


def test_run_classification_pipeline_decision_threshold_is_reported_and_applied(tmp_path):
    """decision_threshold doit à la fois se retrouver dans le dict de résultat (traçabilité,
    voir results_dialog.py) et affecter réellement le raster écrit — pas juste transmis sans
    effet à supervised_classification()."""
    output_path_low = str(tmp_path / "low.tif")
    output_path_high = str(tmp_path / "high.tif")

    result_low = run_classification_pipeline(
        BAND_PATHS, SWIR_B11_PATH, GROUND_TRUTH_PATH, output_path_low,
        n_estimators=_TEST_N_ESTIMATORS, decision_threshold=0.10,
    )
    result_high = run_classification_pipeline(
        BAND_PATHS, SWIR_B11_PATH, GROUND_TRUTH_PATH, output_path_high,
        n_estimators=_TEST_N_ESTIMATORS, decision_threshold=0.80,
    )

    assert result_low["decision_threshold"] == 0.10
    assert result_high["decision_threshold"] == 0.80

    with rasterio.open(output_path_low) as low, rasterio.open(output_path_high) as high:
        assert int(low.read(1).sum()) >= int(high.read(1).sum())


def test_run_classification_pipeline_reports_increasing_progress(tmp_path):
    output_path = str(tmp_path / "classification.tif")
    calls = []

    run_classification_pipeline(
        BAND_PATHS,
        SWIR_B11_PATH,
        GROUND_TRUTH_PATH,
        output_path,
        n_estimators=_TEST_N_ESTIMATORS,
        progress_callback=lambda stage, fraction: calls.append((stage, fraction)),
    )

    assert len(calls) >= 8
    fractions = [fraction for _stage, fraction in calls]
    assert fractions == sorted(fractions)
    assert fractions[-1] == 1.0
    assert all(isinstance(stage, str) and stage for stage, _fraction in calls)


def test_run_classification_pipeline_propagates_ground_truth_error(tmp_path):
    from mangrove_extraction.core.ground_truth import GroundTruthError

    # Vérité terrain invalide : champ "Classe" absent (même construction que
    # tests/test_ground_truth.py::test_rasterize_ground_truth_missing_class_field_raises).
    geojson_path = tmp_path / "no_classe_field.geojson"
    geojson_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"descriptio": "test"},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [
                                    [408600, 700200],
                                    [408700, 700200],
                                    [408700, 700300],
                                    [408600, 700300],
                                    [408600, 700200],
                                ]
                            ],
                        },
                    }
                ],
            }
        )
    )
    output_path = str(tmp_path / "classification.tif")

    with pytest.raises(GroundTruthError):
        run_classification_pipeline(
            BAND_PATHS, SWIR_B11_PATH, str(geojson_path), output_path, n_estimators=_TEST_N_ESTIMATORS
        )


def test_run_classification_pipeline_propagates_ground_truth_coverage_error(tmp_path):
    """Vérité terrain valide (champ Classe présent) mais géométriquement hors de l'emprise
    des bandes sélectionnées : voir core.ground_truth.check_ground_truth_coverage()."""
    from mangrove_extraction.core.ground_truth import GroundTruthError

    # Emprise du sous-extrait de sample_data/ : X 408550-413590, Y 700140-702800 (EPSG:32631).
    # Ce polygone est à des coordonnées sans rapport (loin de toute zone UTM31N réelle du
    # projet), volontairement choisi hors emprise plutôt que juste à sa marge.
    geojson_path = tmp_path / "out_of_bounds.geojson"
    geojson_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"Classe": 1},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [
                                    [0, 0],
                                    [100, 0],
                                    [100, 100],
                                    [0, 100],
                                    [0, 0],
                                ]
                            ],
                        },
                    }
                ],
            }
        )
    )
    output_path = str(tmp_path / "classification.tif")

    with pytest.raises(GroundTruthError):
        run_classification_pipeline(
            BAND_PATHS, SWIR_B11_PATH, str(geojson_path), output_path, n_estimators=_TEST_N_ESTIMATORS
        )


def test_run_classification_pipeline_propagates_band_load_error(tmp_path):
    from mangrove_extraction.core.preprocessing import BandLoadError

    bad_band_paths = dict(BAND_PATHS)
    bad_band_paths["B02"] = str(SUBSET_DIR / "fichier_inexistant.tif")
    output_path = str(tmp_path / "classification.tif")

    with pytest.raises(BandLoadError):
        run_classification_pipeline(
            bad_band_paths, SWIR_B11_PATH, GROUND_TRUTH_PATH, output_path, n_estimators=_TEST_N_ESTIMATORS
        )
