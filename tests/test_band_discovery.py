"""Tests de core.band_discovery sur le sous-extrait réel de sample_data/subset/.

ATTENTION — vérité terrain SYNTHÉTIQUE ET PROVISOIRE : aucun polygone de mangrove
digitalisé manuellement n'est encore disponible pour sample_data/subset/ (voir
sample_data/README.md et METHODOLOGY.md). Le masque `_synthetic_ground_truth_mask()`
ci-dessous est un heuristique basé sur un seuil NDVI/NDWI + une contrainte spatiale
simple (proximité immédiate de l'eau), utilisé uniquement pour valider que le module
fonctionne mécaniquement (pas d'erreur, pas de NaN, structure de sortie correcte).
Il ne doit PAS être utilisé pour tirer une conclusion scientifique sur la meilleure
combinaison de bandes : ce module devra être ré-exécuté avec une vraie vérité terrain
avant toute conclusion.
"""

from pathlib import Path

import numpy as np
import pytest

from mangrove_extraction.core.band_discovery import (
    BandDiscoveryError,
    compare_to_baseline,
    find_best_combination,
    generate_candidate_formulas,
)
from mangrove_extraction.core.indices import ndvi, ndwi
from mangrove_extraction.core.preprocessing import load_bands

SUBSET_DIR = Path(__file__).resolve().parent.parent / "sample_data" / "subset"
PREFIX = "T31NDH_20260527T100551"

BAND_PATHS = {
    "B02": str(SUBSET_DIR / f"{PREFIX}_B02_10m_subset.tif"),
    "B03": str(SUBSET_DIR / f"{PREFIX}_B03_10m_subset.tif"),
    "B04": str(SUBSET_DIR / f"{PREFIX}_B04_10m_subset.tif"),
    "B08": str(SUBSET_DIR / f"{PREFIX}_B08_10m_subset.tif"),
}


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
