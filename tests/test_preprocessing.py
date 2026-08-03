"""Tests du module core.preprocessing sur le sous-extrait réel de sample_data/subset/."""

from pathlib import Path

import numpy as np
import pytest
from rasterio.warp import Resampling

import rasterio

from mangrove_extraction.core.preprocessing import (
    AlignmentError,
    BandLoadError,
    RasterWriteError,
    check_alignment,
    load_bands,
    resample_swir_bands,
    save_classification_raster,
    stack_bands,
)

SUBSET_DIR = Path(__file__).resolve().parent.parent / "sample_data" / "subset"
R20M_DIR = Path(__file__).resolve().parent.parent / "sample_data" / "R20m"
PREFIX = "T31NDH_20260527T100551"

BAND_PATHS = {
    "B02": str(SUBSET_DIR / f"{PREFIX}_B02_10m_subset.tif"),
    "B03": str(SUBSET_DIR / f"{PREFIX}_B03_10m_subset.tif"),
    "B04": str(SUBSET_DIR / f"{PREFIX}_B04_10m_subset.tif"),
    "B08": str(SUBSET_DIR / f"{PREFIX}_B08_10m_subset.tif"),
}
REFERENCE_RASTER = BAND_PATHS["B02"]

SWIR_PATHS = {
    "B11": str(R20M_DIR / f"{PREFIX}_B11_20m_clip.tif"),
    "B12": str(R20M_DIR / f"{PREFIX}_B12_20m_clip.tif"),
}


def test_load_bands_loads_all_four_without_error():
    bands = load_bands(BAND_PATHS)

    assert set(bands.keys()) == {"B02", "B03", "B04", "B08"}
    for name, band in bands.items():
        assert isinstance(band["data"], np.ndarray)
        assert band["data"].size > 0
        assert band["width"] > 0
        assert band["height"] > 0
        assert band["crs"] is not None
        assert band["transform"] is not None


def test_check_alignment_true_on_real_dataset():
    bands = load_bands(BAND_PATHS)

    assert check_alignment(bands) is True


def test_stack_bands_produces_expected_shape():
    bands = load_bands(BAND_PATHS)
    order = ["B02", "B03", "B04", "B08"]

    stacked = stack_bands(bands, order)

    height = bands["B02"]["height"]
    width = bands["B02"]["width"]
    assert stacked.shape == (4, height, width)


def test_load_bands_missing_file_raises_explicit_error():
    bad_paths = dict(BAND_PATHS)
    bad_paths["B02"] = str(SUBSET_DIR / "fichier_inexistant.tif")

    with pytest.raises(BandLoadError):
        load_bands(bad_paths)


def test_check_alignment_detects_dimension_mismatch():
    bands = load_bands(BAND_PATHS)
    tampered = dict(bands)
    tampered["B02"] = dict(bands["B02"])
    tampered["B02"]["width"] = bands["B02"]["width"] + 1

    with pytest.raises(AlignmentError):
        check_alignment(tampered)


def test_resample_swir_bands_matches_reference_grid():
    resampled = resample_swir_bands(SWIR_PATHS, REFERENCE_RASTER)

    assert set(resampled.keys()) == {"B11", "B12"}

    r10_bands = load_bands(BAND_PATHS)
    reference = r10_bands["B02"]
    for name, band in resampled.items():
        assert band["width"] == reference["width"]
        assert band["height"] == reference["height"]
        assert band["crs"] == reference["crs"]
        assert band["transform"] == reference["transform"]
        assert band["data"].shape == reference["data"].shape
        assert band["data"].size > 0


def test_resample_swir_bands_combinable_with_r10_bands_via_check_alignment():
    r10_bands = load_bands(BAND_PATHS)
    swir_bands = resample_swir_bands(SWIR_PATHS, REFERENCE_RASTER)

    merged = {**r10_bands, **swir_bands}

    assert check_alignment(merged) is True


def test_resample_swir_bands_missing_file_raises_explicit_error():
    bad_paths = dict(SWIR_PATHS)
    bad_paths["B11"] = str(R20M_DIR / "fichier_inexistant.tif")

    with pytest.raises(BandLoadError):
        resample_swir_bands(bad_paths, REFERENCE_RASTER)


def test_resample_swir_bands_method_choice_affects_result():
    """Justifie empiriquement le choix documenté (RESAMPLING_METHOD = bilinéaire, voir le
    module et METHODOLOGY.md) : vérifie que la méthode de rééchantillonnage a un effet mesurable
    sur le résultat, pour qu'elle ne soit pas un détail d'implémentation sans conséquence."""
    bilinear = resample_swir_bands(SWIR_PATHS, REFERENCE_RASTER, resampling=Resampling.bilinear)
    nearest = resample_swir_bands(SWIR_PATHS, REFERENCE_RASTER, resampling=Resampling.nearest)

    b11_bilinear = bilinear["B11"]["data"].astype(np.float64)
    b11_nearest = nearest["B11"]["data"].astype(np.float64)

    assert not np.array_equal(b11_bilinear, b11_nearest)
    # Le plus proche voisin duplique chaque pixel source en blocs de 2x2 (facteur 20m/10m) :
    # nombre de valeurs uniques nettement plus faible qu'en bilinéaire, qui lisse entre pixels.
    assert len(np.unique(b11_nearest)) < len(np.unique(b11_bilinear))


def test_save_classification_raster_round_trips_on_reference_grid(tmp_path):
    reference = load_bands({"B02": REFERENCE_RASTER})["B02"]
    mask = np.zeros((reference["height"], reference["width"]), dtype=np.uint8)
    mask[0, 0] = 1
    output_path = str(tmp_path / "classification.tif")

    returned_path = save_classification_raster(mask, REFERENCE_RASTER, output_path)

    assert returned_path == output_path
    with rasterio.open(output_path) as written:
        assert written.crs == reference["crs"]
        assert written.transform == reference["transform"]
        assert written.width == reference["width"]
        assert written.height == reference["height"]
        assert written.count == 1
        written_data = written.read(1)
        np.testing.assert_array_equal(written_data, mask)


def test_save_classification_raster_wrong_shape_raises_explicit_error(tmp_path):
    mask = np.zeros((3, 3), dtype=np.uint8)
    output_path = str(tmp_path / "classification.tif")

    with pytest.raises(RasterWriteError):
        save_classification_raster(mask, REFERENCE_RASTER, output_path)


def test_save_classification_raster_unreadable_reference_raises_explicit_error(tmp_path):
    mask = np.zeros((10, 10), dtype=np.uint8)
    output_path = str(tmp_path / "classification.tif")

    with pytest.raises(RasterWriteError):
        save_classification_raster(mask, str(SUBSET_DIR / "fichier_inexistant.tif"), output_path)
