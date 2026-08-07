"""Tests de core.ground_truth sur les polygones réels de sample_data/ground_truth/."""

import json
from pathlib import Path

import numpy as np
import pytest
from affine import Affine
from pyogrio.raw import read as read_vector

from shapely.geometry import Point

from mangrove_extraction.core.ground_truth import (
    GroundTruthError,
    check_ground_truth_coverage,
    rasterize_error_zones,
    rasterize_ground_truth,
    rasterize_polygon_groups,
    rasterize_zone_geometries,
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

    # Nombre de polygones lu dynamiquement dans le fichier (plutôt qu'une valeur
    # figée dans le test) : Mangrove_AOI.shp est régulièrement édité dans QGIS au fil
    # des sessions (digitalisation continue de la vérité terrain), un décompte codé en
    # dur casse ce test à chaque édition sans indiquer un vrai problème.
    _, _index, geometry_wkb, _field_data = read_vector(VECTOR_PATH)
    n_polygons_in_file = len(geometry_wkb)

    unique_groups = set(np.unique(groups)) - {0}
    # Au plus un identifiant de groupe par polygone du fichier (certains polygones,
    # très petits ou hors de l'emprise du sous-extrait, peuvent ne couvrir aucun pixel).
    assert 0 < len(unique_groups) <= n_polygons_in_file


def test_check_ground_truth_coverage_passes_on_real_data():
    groups = rasterize_polygon_groups(VECTOR_PATH, REFERENCE_RASTER)
    check_ground_truth_coverage(groups)  # ne doit lever aucune exception


def test_check_ground_truth_coverage_raises_when_no_overlap():
    empty_groups = np.zeros((266, 504), dtype=np.int32)
    with pytest.raises(GroundTruthError):
        check_ground_truth_coverage(empty_groups)


def test_check_ground_truth_coverage_raises_below_threshold_but_not_above():
    groups = np.zeros((10, 10), dtype=np.int32)
    groups[0, :9] = 1  # 9 pixels couverts

    with pytest.raises(GroundTruthError):
        check_ground_truth_coverage(groups, min_pixels=10)

    groups[0, 9] = 1  # 10 pixels couverts : ne doit plus lever
    check_ground_truth_coverage(groups, min_pixels=10)


def _write_synthetic_zones_geojson(path):
    """3 polygones carrés d'exactement 1 pixel, positionnés pour tomber chacun dans
    une cellule distincte d'une grille 4x4 avec le geotransform Affine(1,0,0,0,-1,4)
    (origine (0,4), pixel de 1 unité, nord en haut) : (row=0,col=0), (row=1,col=1),
    (row=3,col=3). Pas de CRS explicite : rasterize_error_zones() ne le vérifie pas
    (voir sa docstring), seule la correspondance géométrie/grille compte ici."""
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "zone_a"},
                "geometry": {"type": "Polygon", "coordinates": [[[0, 3], [1, 3], [1, 4], [0, 4], [0, 3]]]},
            },
            {
                "type": "Feature",
                "properties": {"name": "zone_b"},
                "geometry": {"type": "Polygon", "coordinates": [[[1, 2], [2, 2], [2, 3], [1, 3], [1, 2]]]},
            },
            {
                "type": "Feature",
                "properties": {"name": "zone_c"},
                "geometry": {"type": "Polygon", "coordinates": [[[3, 0], [4, 0], [4, 1], [3, 1], [3, 0]]]},
            },
        ],
    }
    path.write_text(json.dumps(geojson))


def test_rasterize_error_zones_matches_expected_polygon_positions(tmp_path):
    geojson_path = tmp_path / "error_zones.geojson"
    _write_synthetic_zones_geojson(geojson_path)

    geotransform = Affine(1, 0, 0, 0, -1, 4)
    shape = (4, 4)

    zone_ids, id_to_attribute = rasterize_error_zones(str(geojson_path), geotransform, shape)

    assert zone_ids.shape == shape
    assert zone_ids.dtype == np.int32

    expected = np.zeros(shape, dtype=np.int32)
    expected[0, 0] = 1
    expected[1, 1] = 2
    expected[3, 3] = 3
    np.testing.assert_array_equal(zone_ids, expected)

    # Tout le reste de la grille doit rester hors-zone (0).
    assert int((zone_ids == 0).sum()) == shape[0] * shape[1] - 3

    assert id_to_attribute == {1: "zone_a", 2: "zone_b", 3: "zone_c"}


def test_rasterize_error_zones_returns_none_when_no_id_field(tmp_path):
    geojson_path = tmp_path / "error_zones_no_name.geojson"
    geojson_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"unrelated_field": "x"},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[0, 3], [1, 3], [1, 4], [0, 4], [0, 3]]],
                        },
                    }
                ],
            }
        )
    )

    zone_ids, id_to_attribute = rasterize_error_zones(str(geojson_path), Affine(1, 0, 0, 0, -1, 4), (4, 4))

    assert id_to_attribute is None
    assert int(zone_ids.max()) == 1


def test_rasterize_zone_geometries_with_shapely_points_and_custom_ids():
    # Points bufferisés (rayon 0.4, largement sous la taille d'un pixel de 1 unité) au
    # centre des mêmes pixels que le test ci-dessus, mais avec des identifiants non
    # séquentiels (mimant un cluster_id existant, ex. issu d'un clustering antérieur).
    geometries = [Point(0.5, 3.5).buffer(0.4), Point(1.5, 2.5).buffer(0.4), Point(3.5, 0.5).buffer(0.4)]
    zone_ids_in = [42, 7, 100]

    zone_ids = rasterize_zone_geometries(geometries, zone_ids_in, Affine(1, 0, 0, 0, -1, 4), (4, 4))

    expected = np.zeros((4, 4), dtype=np.int32)
    expected[0, 0] = 42
    expected[1, 1] = 7
    expected[3, 3] = 100
    np.testing.assert_array_equal(zone_ids, expected)


def test_rasterize_zone_geometries_rejects_mismatched_lengths():
    geometries = [Point(0.5, 3.5).buffer(0.4)]
    with pytest.raises(GroundTruthError):
        rasterize_zone_geometries(geometries, [1, 2], Affine(1, 0, 0, 0, -1, 4), (4, 4))


def test_rasterize_zone_geometries_rejects_zero_as_zone_id():
    geometries = [Point(0.5, 3.5).buffer(0.4)]
    with pytest.raises(GroundTruthError):
        rasterize_zone_geometries(geometries, [0], Affine(1, 0, 0, 0, -1, 4), (4, 4))
