"""Tests de core.ground_truth sur les polygones réels de sample_data/ground_truth/."""

import json
from pathlib import Path

import numpy as np
import pytest

from mangrove_extraction.core.ground_truth import (
    GroundTruthError,
    rasterize_ground_truth,
    rasterize_polygon_groups,
)
from mangrove_extraction.core.preprocessing import load_bands

SUBSET_DIR = Path(__file__).resolve().parent.parent / "sample_data" / "subset"
PREFIX = "T31NDH_20260527T100551"
REFERENCE_RASTER = str(SUBSET_DIR / f"{PREFIX}_B02_10m_subset.tif")
VECTOR_PATH = str(
    Path(__file__).resolve().parent.parent / "sample_data" / "ground_truth" / "Mangrove_AOI.shp"
)


def test_rasterize_ground_truth_matches_band_shape():
    bands = load_bands({"B02": REFERENCE_RASTER})
    mask = rasterize_ground_truth(VECTOR_PATH, REFERENCE_RASTER)

    assert mask.shape == bands["B02"]["data"].shape
    assert mask.dtype == np.uint8


def test_rasterize_ground_truth_contains_both_classes():
    mask = rasterize_ground_truth(VECTOR_PATH, REFERENCE_RASTER)

    assert set(np.unique(mask)) == {0, 1}
    assert mask.sum() > 0
    assert mask.sum() < mask.size


def test_rasterize_ground_truth_missing_class_field_raises(tmp_path):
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

    with pytest.raises(GroundTruthError):
        rasterize_ground_truth(str(geojson_path), REFERENCE_RASTER)


def test_rasterize_polygon_groups_matches_band_shape_and_polygon_count():
    bands = load_bands({"B02": REFERENCE_RASTER})
    groups = rasterize_polygon_groups(VECTOR_PATH, REFERENCE_RASTER)

    assert groups.shape == bands["B02"]["data"].shape
    assert groups.dtype == np.int32

    unique_groups = set(np.unique(groups)) - {0}
    # 152 polygones dans Mangrove_AOI.shp (91 non-mangrove + 61 mangrove, après
    # enrichissement ciblé sur les classes confondantes — voir METHODOLOGY.md) : au
    # plus 152 identifiants de groupe distincts (certains polygones, très petits ou
    # hors de l'emprise du sous-extrait, peuvent ne couvrir aucun pixel).
    assert 0 < len(unique_groups) <= 152
