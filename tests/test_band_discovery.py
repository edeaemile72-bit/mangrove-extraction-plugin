"""Tests de core.band_discovery sur le sous-extrait réel de sample_data/subset/.

Deux familles de tests :

1. Tests "mécaniques" avec un masque de vérité terrain SYNTHÉTIQUE (voir
   `_synthetic_ground_truth_mask()`) : servent uniquement à valider que le module
   fonctionne (pas d'erreur, pas de NaN, structure de sortie correcte), pas à tirer
   une conclusion scientifique. Conservés pour la couverture des cas génériques
   (génération des candidats, erreur si aucun candidat, etc.).

2. Tests avec la VRAIE vérité terrain digitalisée (sample_data/ground_truth/,
   rasterisée via core.ground_truth) et le découpage k-fold PAR POLYGONE
   (déterministe, voir core/band_discovery._cv_evaluate et _stable_fold_assignment)
   : ce sont ces tests qui valident le protocole utilisé pour les résultats
   cités dans METHODOLOGY.md.
"""

from pathlib import Path

import numpy as np
import pytest

from mangrove_extraction.core.band_discovery import (
    RANDOM_STATE,
    BandDiscoveryError,
    _stable_fold_assignment,
    compare_to_baseline,
    find_best_combination,
    generate_candidate_formulas,
)
from mangrove_extraction.core.ground_truth import rasterize_ground_truth, rasterize_polygon_groups
from mangrove_extraction.core.indices import ndvi, ndwi
from mangrove_extraction.core.preprocessing import load_bands

SUBSET_DIR = Path(__file__).resolve().parent.parent / "sample_data" / "subset"
GROUND_TRUTH_DIR = Path(__file__).resolve().parent.parent / "sample_data" / "ground_truth"
PREFIX = "T31NDH_20260527T100551"

BAND_PATHS = {
    "B02": str(SUBSET_DIR / f"{PREFIX}_B02_10m_subset.tif"),
    "B03": str(SUBSET_DIR / f"{PREFIX}_B03_10m_subset.tif"),
    "B04": str(SUBSET_DIR / f"{PREFIX}_B04_10m_subset.tif"),
    "B08": str(SUBSET_DIR / f"{PREFIX}_B08_10m_subset.tif"),
}
VECTOR_PATH = str(GROUND_TRUTH_DIR / "Mangrove_AOI.shp")


def _synthetic_ground_truth_mask(bands):
    """Masque de vérité terrain SYNTHÉTIQUE ET PROVISOIRE (pas de polygones réels).

    Heuristique : pixels de végétation dense (NDVI dans le décile supérieur) situés
    immédiatement au contact de l'eau (NDWI dans le décile supérieur, dilaté d'un
    pixel) — une approximation grossière du fringe de mangrove typique en zone
    côtière, mais sans validation terrain. À remplacer par des polygones digitalisés
    manuellement avant toute conclusion scientifique (voir METHODOLOGY.md).
    """
    ndvi_values = ndvi(bands["B08"]["data"], bands["B04"]["data"])
    ndwi_values = ndwi(bands["B03"]["data"], bands["B08"]["data"])

    vegetation_mask = ndvi_values > np.percentile(ndvi_values, 60)
    water_mask = ndwi_values > np.percentile(ndwi_values, 70)

    water_adjacent = water_mask.copy()
    for shift, axis in [(1, 0), (-1, 0), (1, 1), (-1, 1)]:
        water_adjacent |= np.roll(water_mask, shift, axis=axis)

    mangrove_mask = vegetation_mask & water_adjacent & ~water_mask
    return mangrove_mask.astype(np.uint8)


@pytest.fixture(scope="module")
def bands():
    return load_bands(BAND_PATHS)


@pytest.fixture(scope="module")
def ground_truth_mask(bands):
    mask = _synthetic_ground_truth_mask(bands)
    # Garde-fou : le fixture lui-même doit produire un masque exploitable (2 classes non vides).
    assert mask.sum() > 0
    assert mask.sum() < mask.size
    return mask


def test_generate_candidate_formulas_count_and_no_redundancy(bands):
    candidates = generate_candidate_formulas(bands)

    # 4 bandes disponibles (B02, B03, B04, B08) -> C(4,2) = 6 paires, moins les 2 déjà
    # couvertes par NDVI {B04,B08} et NDWI {B03,B08} (MNDWI {B03,B11} ne s'applique pas,
    # B11 absent du sous-extrait) => 4 candidats attendus.
    assert len(candidates) == 4

    pairs = [frozenset({c["band_x"], c["band_y"]}) for c in candidates]
    assert len(pairs) == len(set(pairs)), "des paires de bandes en double ont été générées"
    assert frozenset({"B04", "B08"}) not in pairs, "NDVI n'aurait pas dû être régénéré"
    assert frozenset({"B03", "B08"}) not in pairs, "NDWI n'aurait pas dû être régénéré"


def test_find_best_combination_runs_and_ranking_is_consistent(bands, ground_truth_mask):
    result = find_best_combination(bands, ground_truth_mask, k_folds=5)

    assert result["n_candidates"] == len(result["ranking"])
    assert result["best"] == result["ranking"][0]

    scores = [entry["score_mean"] for entry in result["ranking"]]
    assert scores == sorted(scores, reverse=True), "le classement n'est pas trié par score décroissant"
    assert not any(np.isnan(s) for s in scores)

    for entry in result["ranking"]:
        assert not np.isnan(entry["score_std"])
        assert not np.isnan(entry["auc_mean"])
        assert 0.0 <= entry["auc_mean"] <= 1.0


def test_compare_to_baseline_returns_structured_comparison(bands, ground_truth_mask):
    best_result = find_best_combination(bands, ground_truth_mask, k_folds=5)
    comparison = compare_to_baseline(best_result, bands, ground_truth_mask)

    assert not isinstance(comparison, bool)
    for key in ("best_combination", "ndvi_baseline", "ndwi_baseline"):
        assert key in comparison
        assert "score_mean" in comparison[key] if key != "best_combination" else True

    assert "improvement_over_ndvi" in comparison
    assert "improvement_over_ndwi" in comparison
    assert isinstance(comparison["best_beats_ndvi"], (bool, np.bool_))
    assert isinstance(comparison["best_beats_ndwi"], (bool, np.bool_))
    assert not np.isnan(comparison["improvement_over_ndvi"])
    assert not np.isnan(comparison["improvement_over_ndwi"])


def test_find_best_combination_raises_when_no_candidates_available():
    single_band = {"B08": load_bands(BAND_PATHS)["B08"]}

    with pytest.raises(BandDiscoveryError):
        find_best_combination(single_band, np.zeros((1, 1), dtype=np.uint8))


# --- Tests avec la vraie vérité terrain et le découpage déterministe par polygone ---


@pytest.fixture(scope="module")
def real_ground_truth_mask():
    return rasterize_ground_truth(VECTOR_PATH, BAND_PATHS["B02"])


@pytest.fixture(scope="module")
def real_ground_truth_groups():
    return rasterize_polygon_groups(VECTOR_PATH, BAND_PATHS["B02"])


def test_stable_fold_assignment_never_splits_a_polygon_across_train_and_test(real_ground_truth_groups):
    """Vérifie la propriété centrale de la correction d'origine (fuite de données) : aucun
    polygone ne doit se retrouver à la fois dans le train et le test d'un même fold."""
    groups = real_ground_truth_groups.ravel()
    fold_assignment = _stable_fold_assignment(groups, k_folds=5, salt=RANDOM_STATE)

    for fold in range(5):
        train_polygons = set(np.unique(groups[fold_assignment != fold])) - {0}
        test_polygons = set(np.unique(groups[fold_assignment == fold])) - {0}
        assert train_polygons.isdisjoint(test_polygons), "un même polygone apparaît en train ET en test"


def test_stable_fold_assignment_unaffected_by_adding_new_polygons(real_ground_truth_groups):
    """Vérifie la propriété qui motive le découpage déterministe (voir METHODOLOGY.md,
    section "Stabilisation du découpage k-fold") : le fold d'un polygone déjà présent ne
    doit JAMAIS changer quand de nouveaux polygones sont ajoutés à la vérité terrain —
    contrairement à GroupKFold, dont la répartition dépendait de l'ensemble des groupes
    présents. Simulé ici en retirant un sous-ensemble de polygones de la vérité terrain
    réelle plutôt qu'en rejouant un historique git."""
    groups_full = real_ground_truth_groups.ravel()
    all_polygon_ids = np.unique(groups_full[groups_full > 0])

    # Sous-ensemble simulant un état "avant digitalisation" : on retire arbitrairement
    # le dernier tiers des polygones (par id, donc par ordre de digitalisation).
    cutoff = all_polygon_ids[: len(all_polygon_ids) * 2 // 3][-1]
    groups_subset = np.where(groups_full <= cutoff, groups_full, 0)

    fold_full = _stable_fold_assignment(groups_full, k_folds=5, salt=RANDOM_STATE)
    fold_subset = _stable_fold_assignment(groups_subset, k_folds=5, salt=RANDOM_STATE)

    common_polygon_ids = np.unique(groups_subset[groups_subset > 0])
    assert len(common_polygon_ids) > 0

    for polygon_id in common_polygon_ids:
        fold_in_full = fold_full[groups_full == polygon_id]
        fold_in_subset = fold_subset[groups_subset == polygon_id]
        assert np.all(fold_in_full == fold_in_full[0]), "un polygone doit être entièrement dans un seul fold"
        assert np.all(fold_in_subset == fold_in_subset[0]), "un polygone doit être entièrement dans un seul fold"
        assert fold_in_full[0] == fold_in_subset[0], (
            f"le fold du polygone {polygon_id} a changé entre les deux états de vérité terrain "
            f"({fold_in_subset[0]} -> {fold_in_full[0]}) alors que ce polygone n'a pas changé"
        )


def test_find_best_combination_with_real_ground_truth_and_polygon_groups(
    bands, real_ground_truth_mask, real_ground_truth_groups
):
    result = find_best_combination(bands, real_ground_truth_mask, k_folds=5, groups=real_ground_truth_groups)

    assert result["grouping"] == "polygon"
    scores = [entry["score_mean"] for entry in result["ranking"]]
    assert scores == sorted(scores, reverse=True)
    assert not any(np.isnan(s) for s in scores)
    assert not any(np.isnan(entry["auc_mean"]) for entry in result["ranking"])


def test_compare_to_baseline_with_real_ground_truth_and_polygon_groups(
    bands, real_ground_truth_mask, real_ground_truth_groups
):
    best_result = find_best_combination(bands, real_ground_truth_mask, k_folds=5, groups=real_ground_truth_groups)
    comparison = compare_to_baseline(best_result, bands, real_ground_truth_mask, groups=real_ground_truth_groups)

    assert comparison["grouping"] == "polygon"
    assert not np.isnan(comparison["improvement_over_ndvi"])
    assert not np.isnan(comparison["improvement_over_ndwi"])
