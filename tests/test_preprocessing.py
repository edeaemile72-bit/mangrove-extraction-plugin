"""Tests du module core.preprocessing sur le sous-extrait réel de sample_data/subset/."""

from pathlib import Path

import numpy as np
import pytest

from mangrove_extraction.core.preprocessing import (
    AlignmentError,
    BandLoadError,
    check_alignment,
    load_bands,
    stack_bands,
)

SUBSET_DIR = Path(__file__).resolve().parent.parent / "sample_data" / "subset"
PREFIX = "T31NDH_20260527T100551"

BAND_PATHS = {
    "B02": str(SUBSET_DIR / f"{PREFIX}_B02_10m_subset.tif"),
    "B03": str(SUBSET_DIR / f"{PREFIX}_B03_10m_subset.tif"),
    "B04": str(SUBSET_DIR / f"{PREFIX}_B04_10m_subset.tif"),
    "B08": str(SUBSET_DIR / f"{PREFIX}_B08_10m_subset.tif"),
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
