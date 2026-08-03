"""Tests de core.postprocessing sur la sortie brute du Random Forest (core.classification)
appliquée aux données réelles (sample_data/subset/ + sample_data/ground_truth/)."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from scipy import ndimage

from mangrove_extraction.core.classification import BAND_ORDER, _build_features, supervised_classification
from mangrove_extraction.core.ground_truth import rasterize_ground_truth, rasterize_polygon_groups
from mangrove_extraction.core.postprocessing import (
    DEFAULT_MAX_HOLE_SIZE_PX,
    DEFAULT_MIN_SIZE_PX,
    fill_holes,
    mask_to_vector,
    postprocess_pipeline,
    remove_small_objects,
)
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
_TEST_N_ESTIMATORS = 50


@pytest.fixture(scope="module")
def reference_grid():
    with rasterio.open(BAND_PATHS["B02"]) as src:
        return src.transform, src.crs


@pytest.fixture(scope="module")
def raw_predicted_mask():
    """Masque brut (non nettoyé) issu du Random Forest de core.classification, sur les
    données réelles — c'est cette sortie que core.postprocessing est censé nettoyer."""
    bands = load_bands(BAND_PATHS)
    band_stack = stack_bands(bands, list(BAND_ORDER))
    swir_b11 = resample_swir_bands(SWIR_PATHS, BAND_PATHS["B02"])["B11"]["data"]
    mask = rasterize_ground_truth(VECTOR_PATH, BAND_PATHS["B02"])
    groups = rasterize_polygon_groups(VECTOR_PATH, BAND_PATHS["B02"])

    rf_result = supervised_classification(
        band_stack, swir_b11, mask, groups, k_folds=5, n_estimators=_TEST_N_ESTIMATORS
    )
    features, _ = _build_features(band_stack, swir_b11)
    predicted = rf_result["model"].predict(features)
    return predicted.reshape(mask.shape).astype(np.uint8)


def _count_connected_components(mask):
    _, n = ndimage.label(mask, structure=np.ones((3, 3)))
    return n


def test_remove_small_objects_reduces_connected_components(raw_predicted_mask):
    n_before = _count_connected_components(raw_predicted_mask)
    cleaned = remove_small_objects(raw_predicted_mask, min_size_px=DEFAULT_MIN_SIZE_PX)
    n_after = _count_connected_components(cleaned)

    assert n_after < n_before
    # Ne doit jamais ajouter de mangrove : uniquement retirer des objets.
    assert cleaned.sum() <= raw_predicted_mask.sum()


def test_fill_holes_does_not_shrink_total_area(raw_predicted_mask):
    filled = fill_holes(raw_predicted_mask, max_hole_size_px=DEFAULT_MAX_HOLE_SIZE_PX)

    # fill_holes ne peut par construction que faire croître (ou laisser inchangée)
    # l'aire mangrove : jamais la faire diminuer (non-régression de surface).
    assert filled.sum() >= raw_predicted_mask.sum()

    # Garde-fou : l'aire ajoutée doit rester marginale par rapport à l'image entière
    # (un bug de détection de bord comblerait tout l'arrière-plan, ce qui serait
    # immédiatement visible ici).
    added_fraction = (int(filled.sum()) - int(raw_predicted_mask.sum())) / raw_predicted_mask.size
    assert added_fraction < 0.01


def test_mask_to_vector_produces_valid_geometries_in_correct_crs(raw_predicted_mask, reference_grid):
    transform, crs = reference_grid

    gdf = mask_to_vector(raw_predicted_mask, transform, crs)

    assert isinstance(gdf, gpd.GeoDataFrame)
    assert len(gdf) > 0
    assert gdf.crs is not None and gdf.crs.to_epsg() == 32631
    assert all(geom.is_valid for geom in gdf.geometry)
    assert all(geom.geom_type in ("Polygon", "MultiPolygon") for geom in gdf.geometry)


def test_postprocess_pipeline_runs_end_to_end_and_returns_coherent_result(raw_predicted_mask, reference_grid):
    transform, crs = reference_grid

    gdf = postprocess_pipeline(raw_predicted_mask, transform, crs)

    assert isinstance(gdf, gpd.GeoDataFrame)
    assert gdf.crs is not None and gdf.crs.to_epsg() == 32631
    assert len(gdf) > 0
    assert all(geom.is_valid for geom in gdf.geometry)
    # Le nettoyage (retrait des petits objets) doit réduire ou égaler le nombre de
    # polygones par rapport à une vectorisation directe du masque brut, jamais l'augmenter.
    raw_gdf = mask_to_vector(raw_predicted_mask, transform, crs)
    assert len(gdf) <= len(raw_gdf)
