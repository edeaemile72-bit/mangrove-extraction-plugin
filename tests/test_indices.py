"""Tests des indices de baseline (core.indices) sur le sous-extrait réel de sample_data/subset/."""

from pathlib import Path

import numpy as np
import pytest

from mangrove_extraction.core.indices import (
    MissingBandError,
    cmri,
    mndwi,
    mvi,
    ndvi,
    ndwi,
    ratio_b02_b04,
    ratio_b04_b08,
)
from mangrove_extraction.core.preprocessing import load_bands, resample_swir_bands

SUBSET_DIR = Path(__file__).resolve().parent.parent / "sample_data" / "subset"
R20M_DIR = Path(__file__).resolve().parent.parent / "sample_data" / "R20m"
PREFIX = "T31NDH_20260527T100551"

BAND_PATHS = {
    "B02": str(SUBSET_DIR / f"{PREFIX}_B02_10m_subset.tif"),
    "B03": str(SUBSET_DIR / f"{PREFIX}_B03_10m_subset.tif"),
    "B04": str(SUBSET_DIR / f"{PREFIX}_B04_10m_subset.tif"),
    "B08": str(SUBSET_DIR / f"{PREFIX}_B08_10m_subset.tif"),
}
SWIR_PATHS = {"B11": str(R20M_DIR / f"{PREFIX}_B11_20m_clip.tif")}


@pytest.fixture(scope="module")
def bands():
    return load_bands(BAND_PATHS)


@pytest.fixture(scope="module")
def swir_b11(bands):
    return resample_swir_bands(SWIR_PATHS, BAND_PATHS["B02"])["B11"]["data"]


def test_ndvi_computes_without_error_and_is_bounded(bands):
    result = ndvi(bands["B08"]["data"], bands["B04"]["data"])

    assert result.dtype == np.float32
    assert result.shape == bands["B08"]["data"].shape
    assert np.all(result >= -1.0) and np.all(result <= 1.0)
    assert not np.any(np.isnan(result))


def test_ndwi_computes_without_error_and_is_bounded(bands):
    result = ndwi(bands["B03"]["data"], bands["B08"]["data"])

    assert result.dtype == np.float32
    assert result.shape == bands["B03"]["data"].shape
    assert np.all(result >= -1.0) and np.all(result <= 1.0)
    assert not np.any(np.isnan(result))


def test_ndvi_ndwi_cross_consistency(bands):
    """Les pixels les plus 'eau' selon NDWI doivent avoir un NDVI plus bas que les pixels les moins 'eau'.

    Heuristique statistique (pas de vérité terrain disponible sur ce sous-extrait) :
    on compare le NDVI moyen du décile de pixels au NDWI le plus élevé (eau probable)
    à celui du décile de pixels au NDWI le plus faible (végétation/sol probable).
    """
    ndvi_values = ndvi(bands["B08"]["data"], bands["B04"]["data"])
    ndwi_values = ndwi(bands["B03"]["data"], bands["B08"]["data"])

    water_threshold = np.percentile(ndwi_values, 90)
    nonwater_threshold = np.percentile(ndwi_values, 10)

    water_like_mean_ndvi = ndvi_values[ndwi_values >= water_threshold].mean()
    nonwater_like_mean_ndvi = ndvi_values[ndwi_values <= nonwater_threshold].mean()

    assert water_like_mean_ndvi < nonwater_like_mean_ndvi


def test_mndwi_raises_missing_band_error_without_swir(bands):
    with pytest.raises(MissingBandError):
        mndwi(bands["B03"]["data"])


def test_mvi_raises_missing_band_error_without_swir(bands):
    with pytest.raises(MissingBandError):
        mvi(bands["B08"]["data"], bands["B03"]["data"])


def test_cmri_raises_missing_band_error_without_swir(bands):
    with pytest.raises(MissingBandError):
        cmri(bands["B08"]["data"], bands["B04"]["data"], bands["B03"]["data"])


def test_mndwi_computes_without_error_and_is_bounded_with_real_swir(bands, swir_b11):
    result = mndwi(bands["B03"]["data"], swir_b11)

    assert result.dtype == np.float32
    assert result.shape == bands["B03"]["data"].shape
    assert np.all(result >= -1.0) and np.all(result <= 1.0)
    assert not np.any(np.isnan(result))


def test_mvi_computes_without_error_with_real_swir(bands, swir_b11):
    result = mvi(bands["B08"]["data"], bands["B03"]["data"], swir_b11)

    assert result.dtype == np.float32
    assert result.shape == bands["B08"]["data"].shape
    assert not np.any(np.isnan(result))
    assert not np.any(np.isinf(result))


def test_cmri_computes_without_error_with_real_swir(bands, swir_b11):
    result = cmri(bands["B08"]["data"], bands["B04"]["data"], bands["B03"]["data"], swir_b11)

    assert result.dtype == np.float32
    assert result.shape == bands["B08"]["data"].shape
    assert not np.any(np.isnan(result))


def test_ratio_b04_b08_computes_without_error(bands):
    result = ratio_b04_b08(bands["B04"]["data"], bands["B08"]["data"])

    assert result.dtype == np.float32
    assert result.shape == bands["B04"]["data"].shape
    assert not np.any(np.isnan(result))
    assert not np.any(np.isinf(result))


def test_ratio_b02_b04_computes_without_error(bands):
    result = ratio_b02_b04(bands["B02"]["data"], bands["B04"]["data"])

    assert result.dtype == np.float32
    assert result.shape == bands["B02"]["data"].shape
    assert not np.any(np.isnan(result))
    assert not np.any(np.isinf(result))


def test_ratio_zero_denominator_returns_zero_not_nan():
    numerator = np.array([1.0, 2.0, 0.0], dtype=np.float32)
    denominator = np.array([0.0, 4.0, 0.0], dtype=np.float32)

    result = ratio_b04_b08(numerator, denominator)

    assert result[0] == 0.0
    assert result[2] == 0.0
    assert result[1] == pytest.approx(0.5)
