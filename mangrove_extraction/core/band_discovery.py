"""Découverte automatique de la meilleure combinaison de bandes mangrove / non-mangrove.

C'est la brique méthodologique centrale du plugin (voir CLAUDE.md) : plutôt que
d'imposer d'emblée un indice publié (NDVI, NDWI, ... déjà codés comme baseline
dans core/indices.py), ce module recherche systématiquement, parmi les bandes
disponibles, le ratio normalisé (Bx - By) / (Bx + By) le plus discriminant pour
séparer mangrove et non-mangrove, puis compare son pouvoir discriminant à celui
des indices classiques — c'est cette comparaison qui justifie (ou non)
l'intérêt de la découverte automatique par rapport à une baseline publiée.

Module pur Python (numpy + scikit-learn), aucune dépendance à qgis.core / qgis.gui.

IMPORTANT — vérité terrain : ce module attend un masque binaire mangrove/non-mangrove
(`ground_truth_mask`) fourni par l'appelant. Tant qu'aucun polygone de vérité terrain
digitalisé manuellement n'est disponible, tout résultat produit avec un masque
synthétique (voir tests/test_band_discovery.py) est PROVISOIRE et ne doit servir
qu'à valider le fonctionnement mécanique du module — pas à tirer une conclusion
scientifique sur la meilleure combinaison de bandes. Voir METHODOLOGY.md.

IMPORTANT — découpage des folds par polygone : si `groups` (identifiants de polygone,
voir core/ground_truth.rasterize_polygon_groups()) est fourni, la validation croisée
utilise un découpage déterministe par polygone (_stable_fold_assignment()) pour garantir
que tous les pixels d'un même polygone restent dans le même fold (sinon des pixels
voisins fortement autocorrélés se retrouveraient à la fois en entraînement et en test,
surestimant le score) — ET que le fold d'un polygone déjà présent ne change jamais
lorsque de nouveaux polygones sont ajoutés à la vérité terrain (propriété que ne garantit
pas GroupKFold, utilisé jusqu'au 2026-08-03 : voir METHODOLOGY.md, section
"Stabilisation du découpage k-fold"). Sans `groups`, la CV reste StratifiedKFold au
pixel — à réserver aux masques synthétiques/tests mécaniques, jamais à une vraie vérité
terrain polygonale. Voir METHODOLOGY.md.
"""

import hashlib
import itertools

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .indices import ndvi, ndwi

# Graine fixe : find_best_combination() et compare_to_baseline() doivent utiliser
# le même découpage k-fold pour que la comparaison meilleure-combinaison vs baseline
# soit une comparaison appariée (mêmes pixels de test à chaque fold).
RANDOM_STATE = 42

# Paires de bandes déjà couvertes par un indice classique de core/indices.py :
# ne pas les reproposer comme "découverte", elles sont déjà évaluées comme baseline
# par compare_to_baseline().
_KNOWN_INDEX_BAND_PAIRS = {
    frozenset({"B08", "B04"}),  # NDVI
    frozenset({"B03", "B08"}),  # NDWI
    frozenset({"B03", "B11"}),  # MNDWI
}


class BandDiscoveryError(Exception):
    """Erreur lors de la génération ou de l'évaluation d'une combinaison de bandes."""


def _band_array(bands, name):
    if name not in bands:
        raise BandDiscoveryError(f"Bande '{name}' absente de bands.")
    band = bands[name]
    # Accepte aussi bien un dict {"data": ndarray, ...} (sortie de preprocessing.load_bands)
    # qu'un ndarray brut, pour rester utilisable directement avec les deux.
    return band["data"] if isinstance(band, dict) else band


def _compute_formula(formula, bands):
    """Calcule (Bx - By) / (Bx + By) pour une formule candidate (même logique que indices._normalized_difference)."""
    band_x = _band_array(bands, formula["band_x"]).astype(np.float32)
    band_y = _band_array(bands, formula["band_y"]).astype(np.float32)
    numerator = band_x - band_y
    denominator = band_x + band_y

    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.true_divide(numerator, denominator)

    result = np.where(denominator == 0, np.float32(0.0), result)
    return np.clip(result, -1.0, 1.0).astype(np.float32)


def generate_candidate_formulas(bands, max_band_combo=2):
    """Génère les ratios normalisés (Bx - By) / (Bx + By) pour chaque paire de bandes disponible.

    Exclut les paires identiques et celles déjà couvertes par un indice classique
    de core/indices.py (NDVI, NDWI, MNDWI) pour éviter la redondance avec la baseline.

    Args:
        bands: dict {nom_bande: ndarray} ou {nom_bande: {"data": ndarray, ...}} —
            seules les clés (noms de bandes disponibles) sont utilisées ici.
        max_band_combo: taille des combinaisons de bandes. Seule la valeur 2
            (ratios à deux bandes) est implémentée pour l'instant.

    Returns:
        list de dict {"name": str, "band_x": str, "band_y": str}.

    Raises:
        NotImplementedError: si max_band_combo != 2.
    """
    if max_band_combo != 2:
        raise NotImplementedError(
            "Seules les combinaisons de 2 bandes (ratios normalisés (Bx-By)/(Bx+By)) "
            "sont implémentées pour l'instant ; max_band_combo doit valoir 2."
        )

    band_names = sorted(bands.keys())
    candidates = []
    for band_x, band_y in itertools.combinations(band_names, 2):
        if frozenset({band_x, band_y}) in _KNOWN_INDEX_BAND_PAIRS:
            continue
        candidates.append({"name": f"ND_{band_x}_{band_y}", "band_x": band_x, "band_y": band_y})

    return candidates


def evaluate_formula(formula_result, ground_truth_mask):
    """Évalue le pouvoir discriminant d'une formule par rapport à un masque binaire mangrove/non-mangrove.

    Args:
        formula_result: ndarray (même forme spatiale que ground_truth_mask).
        ground_truth_mask: ndarray binaire, mangrove=1, non-mangrove=0.

    Returns:
        dict avec au minimum : "bhattacharyya" (distance de Bhattacharyya entre les
        deux classes, en supposant des distributions gaussiennes), "normalized_mean_diff"
        (écart de moyennes normalisé par l'écart-type poolé), "auc" (aire sous la
        courbe ROC via scikit-learn), et les moyennes/écarts-types par classe.

    Raises:
        BandDiscoveryError: si l'une des deux classes du masque est vide.
    """
    formula_result = np.asarray(formula_result).ravel()
    mask = np.asarray(ground_truth_mask).ravel().astype(bool)

    mangrove_values = formula_result[mask]
    non_mangrove_values = formula_result[~mask]

    if mangrove_values.size == 0 or non_mangrove_values.size == 0:
        raise BandDiscoveryError(
            "ground_truth_mask doit contenir au moins un pixel de chaque classe "
            "(mangrove=1 et non-mangrove=0) pour évaluer une formule."
        )

    mean_m, mean_n = float(mangrove_values.mean()), float(non_mangrove_values.mean())
    var_m, var_n = float(mangrove_values.var()), float(non_mangrove_values.var())
    eps = 1e-9

    normalized_mean_diff = abs(mean_m - mean_n) / (np.sqrt((var_m + var_n) / 2) + eps)

    bhattacharyya = 0.25 * np.log(0.25 * (var_m / (var_n + eps) + var_n / (var_m + eps) + 2)) + 0.25 * (
        (mean_m - mean_n) ** 2 / (var_m + var_n + eps)
    )

    auc = float(roc_auc_score(mask, formula_result))

    return {
        "bhattacharyya": float(bhattacharyya),
        "normalized_mean_diff": float(normalized_mean_diff),
        "auc": auc,
        "mean_mangrove": mean_m,
        "mean_non_mangrove": mean_n,
        "std_mangrove": float(np.sqrt(var_m)),
        "std_non_mangrove": float(np.sqrt(var_n)),
    }


def _stable_hash(key, salt):
    """Hachage déterministe (SHA-256) d'une clé de chaîne, stable entre machines, sessions et
    versions de Python — contrairement à hash() intégré, dont la randomisation par défaut sur
    les chaînes (PYTHONHASHSEED) rendrait un découpage basé dessus irreproductible d'une session
    à l'autre sans fixer explicitement une variable d'environnement.
    """
    digest = hashlib.sha256(f"{salt}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _stable_fold_assignment(groups, k_folds, salt=RANDOM_STATE):
    """Assigne chaque pixel à un fold (0..k_folds-1) de façon déterministe et stable par polygone.

    Contrairement à GroupKFold (utilisé jusqu'au 2026-08-03), le fold d'un polygone déjà présent
    ne change JAMAIS lorsque de nouveaux polygones sont ajoutés à la vérité terrain : l'assignation
    d'un pixel dépend uniquement de l'identité du polygone auquel il appartient (ou, pour les
    pixels hors de tout polygone, de sa position dans la grille aplatie), jamais de l'ensemble des
    groupes présents au moment du calcul. GroupKFold, à l'inverse, recompose sa répartition en
    blocs pour l'ensemble des groupes dès que leur nombre change — un enrichissement incrémental
    de la vérité terrain pouvait donc faire changer le score d'une zone non concernée par l'ajout,
    par le seul effet du réagencement (voir METHODOLOGY.md, section "Stabilisation du découpage
    k-fold", pour le cas concret qui a motivé cette correction : 5 zones de sur-classification
    changeaient de score entre deux états de vérité terrain sans que leur contenu propre n'ait
    changé).

    Les pixels hors de tout polygone (groups == 0, arrière-plan) reçoivent chacun un fold
    déterminé par leur propre position dans le tableau aplati — stable tant que la grille de
    référence (transform, dimensions) ne change pas, ce qui est le cas pour un même sous-extrait
    entre deux sessions.

    Args:
        groups: ndarray d'identifiants de polygone (voir
            core/ground_truth.rasterize_polygon_groups()), aplati ou non.
        k_folds: nombre de folds.
        salt: graine du hachage ; RANDOM_STATE par défaut pour rester comparable aux résultats
            précédents utilisant la même constante.

    Returns:
        np.ndarray (n_pixels,) d'entiers dans [0, k_folds).
    """
    groups = np.asarray(groups).ravel().astype(np.int64)
    fold_assignment = np.empty(groups.shape[0], dtype=np.int64)

    unique_polygon_ids = np.unique(groups[groups > 0])
    fold_by_polygon = {
        int(polygon_id): _stable_hash(f"poly:{polygon_id}", salt) % k_folds
        for polygon_id in unique_polygon_ids
    }
    for polygon_id, fold in fold_by_polygon.items():
        fold_assignment[groups == polygon_id] = fold

    background_indices = np.where(groups == 0)[0]
    for pixel_index in background_indices:
        fold_assignment[pixel_index] = _stable_hash(f"bg:{pixel_index}", salt) % k_folds

    return fold_assignment


def _splits_from_fold_assignment(fold_assignment, k_folds):
    """Convertit un tableau d'assignation de fold (voir _stable_fold_assignment()) en liste de
    (train_idx, test_idx), même forme de sortie que sklearn's Splitter.split()."""
    all_indices = np.arange(fold_assignment.shape[0])
    return [
        (all_indices[fold_assignment != fold], all_indices[fold_assignment == fold])
        for fold in range(k_folds)
    ]


def _cv_evaluate(formula_result, ground_truth_mask, k_folds, groups=None, random_state=RANDOM_STATE):
    """Évalue une formule (déjà calculée) par validation croisée k-fold sur les pixels de vérité terrain.

    Chaque fold fournit une estimation du pouvoir discriminant sur un sous-ensemble
    de pixels tenu à l'écart des autres folds ; la moyenne et l'écart-type inter-fold
    donnent une mesure plus robuste (et moins sujette au surapprentissage sur un jeu de
    vérité terrain unique) qu'un score unique calculé sur l'ensemble des pixels.

    Si `groups` est fourni (identifiants de polygone, voir
    core/ground_truth.rasterize_polygon_groups()), utilise un découpage déterministe par
    polygone (_stable_fold_assignment()) : tous les pixels d'un même polygone restent dans
    le même fold, ce qui évite qu'une même zone spatialement autocorrélée soit à la fois en
    entraînement et en test — et le fold de chaque polygone reste stable d'un appel à
    l'autre, y compris quand la vérité terrain évolue. Sans `groups`, utilise StratifiedKFold
    au pixel (à réserver aux masques synthétiques de test).
    """
    formula_result = np.asarray(formula_result).ravel()
    mask = np.asarray(ground_truth_mask).ravel().astype(int)

    if groups is not None:
        fold_assignment = _stable_fold_assignment(groups, k_folds, salt=random_state)
        splits = _splits_from_fold_assignment(fold_assignment, k_folds)
    else:
        splitter = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=random_state)
        splits = splitter.split(formula_result, mask)

    bhattacharyya_scores = []
    auc_scores = []
    for _, test_idx in splits:
        fold_metrics = evaluate_formula(formula_result[test_idx], mask[test_idx])
        bhattacharyya_scores.append(fold_metrics["bhattacharyya"])
        auc_scores.append(fold_metrics["auc"])

    return {
        "score_mean": float(np.mean(bhattacharyya_scores)),
        "score_std": float(np.std(bhattacharyya_scores)),
        "auc_mean": float(np.mean(auc_scores)),
        "auc_std": float(np.std(auc_scores)),
    }


def find_best_combination(bands, ground_truth_mask, k_folds=5, groups=None):
    """Teste toutes les formules candidates par validation croisée et retourne la plus discriminante.

    Args:
        bands: dict {nom_bande: ndarray} ou {nom_bande: {"data": ndarray, ...}}.
        ground_truth_mask: ndarray binaire, mangrove=1, non-mangrove=0. PROVISOIRE
            tant qu'il s'agit d'un masque synthétique (voir tests/test_band_discovery.py
            et METHODOLOGY.md) : le résultat n'a de valeur que mécanique/technique,
            pas scientifique, jusqu'à l'utilisation d'une vraie vérité terrain.
        k_folds: nombre de folds de la validation croisée.
        groups: identifiants de polygone (même forme que ground_truth_mask, voir
            core/ground_truth.rasterize_polygon_groups()), optionnel. Si fourni,
            la CV utilise un découpage déterministe par polygone (recommandé pour
            toute vraie vérité terrain polygonale, voir _stable_fold_assignment())
            ; sinon, StratifiedKFold au pixel.

    Returns:
        dict {"best": {...}, "ranking": [...] (trié par score_mean décroissant),
        "k_folds": int, "n_candidates": int, "metric": "bhattacharyya",
        "grouping": "polygon" ou "pixel"}.

    Raises:
        BandDiscoveryError: si aucune formule candidate n'est disponible.
    """
    candidates = generate_candidate_formulas(bands)
    if not candidates:
        raise BandDiscoveryError(
            "Aucune formule candidate disponible : bandes insuffisantes ou toutes déjà "
            "couvertes par les indices classiques de core/indices.py."
        )

    ranking = []
    for formula in candidates:
        formula_result = _compute_formula(formula, bands)
        cv_result = _cv_evaluate(formula_result, ground_truth_mask, k_folds, groups=groups)
        ranking.append({**formula, **cv_result})

    ranking.sort(key=lambda entry: entry["score_mean"], reverse=True)

    return {
        "best": ranking[0],
        "ranking": ranking,
        "k_folds": k_folds,
        "n_candidates": len(candidates),
        "metric": "bhattacharyya",
        "grouping": "polygon" if groups is not None else "pixel",
    }


def compare_to_baseline(best_result, bands, ground_truth_mask, groups=None):
    """Compare la meilleure combinaison découverte au NDVI et au NDWI (core/indices.py), même protocole de CV.

    Utilise le même k_folds (et la même graine RANDOM_STATE, donc les mêmes folds)
    que ceux de find_best_combination() pour que la comparaison soit appariée.

    Args:
        best_result: sortie de find_best_combination().
        bands: dict {nom_bande: ndarray} ou {nom_bande: {"data": ndarray, ...}}.
        ground_truth_mask: ndarray binaire, mangrove=1, non-mangrove=0.
        groups: DOIT être le même argument `groups` que celui passé à
            find_best_combination() pour que la comparaison reste appariée
            (mêmes folds des deux côtés).

    Returns:
        dict structuré : scores (moyenne/écart-type) de la meilleure combinaison,
        de NDVI et de NDWI, écarts en points de score, et booléens indicatifs —
        pas seulement un verdict binaire "meilleur ou pas".
    """
    k_folds = best_result["k_folds"]

    ndvi_values = ndvi(_band_array(bands, "B08"), _band_array(bands, "B04"))
    ndwi_values = ndwi(_band_array(bands, "B03"), _band_array(bands, "B08"))

    ndvi_cv = _cv_evaluate(ndvi_values, ground_truth_mask, k_folds, groups=groups)
    ndwi_cv = _cv_evaluate(ndwi_values, ground_truth_mask, k_folds, groups=groups)

    best = best_result["best"]
    best_score = best["score_mean"]

    return {
        "metric": best_result["metric"],
        "k_folds": k_folds,
        "grouping": "polygon" if groups is not None else "pixel",
        "best_combination": {
            "name": best["name"],
            "band_x": best["band_x"],
            "band_y": best["band_y"],
            "score_mean": best_score,
            "score_std": best["score_std"],
        },
        "ndvi_baseline": {"score_mean": ndvi_cv["score_mean"], "score_std": ndvi_cv["score_std"]},
        "ndwi_baseline": {"score_mean": ndwi_cv["score_mean"], "score_std": ndwi_cv["score_std"]},
        "improvement_over_ndvi": best_score - ndvi_cv["score_mean"],
        "improvement_over_ndwi": best_score - ndwi_cv["score_mean"],
        "best_beats_ndvi": best_score > ndvi_cv["score_mean"],
        "best_beats_ndwi": best_score > ndwi_cv["score_mean"],
    }
