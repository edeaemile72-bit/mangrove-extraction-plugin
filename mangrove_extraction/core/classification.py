"""Classification binaire mangrove / non-mangrove : seuillage NDVI et Random Forest.

Suite aux résultats de core/band_discovery.py (NDVI reste devant la meilleure
combinaison découverte et devant NDWI sur la vérité terrain réelle disponible,
voir METHODOLOGY.md), ce module retient le **seuillage NDVI** comme méthode de
classification principale — avec une option pour seuiller une autre formule
d'indice si une session future change cette conclusion — et fournit un Random
Forest supervisé comme point de comparaison objectif, pour documenter si la
complexité supplémentaire d'un modèle appris se justifie ou non sur ce jeu de
données.

Module pur Python (numpy + scikit-learn + rasterio pour les métadonnées),
aucune dépendance à qgis.core / qgis.gui.

IMPORTANT — même protocole de validation croisée que core/band_discovery.py : toute
évaluation par validation croisée ici réutilise le même identifiant de
polygone (`polygon_ids`, voir core/ground_truth.rasterize_polygon_groups()),
la même graine (RANDOM_STATE importée de core.band_discovery) et le même
découpage déterministe par polygone (_stable_fold_assignment(), voir
core/band_discovery.py) que core/band_discovery.py, pour ne pas réintroduire
de fuite de données, pour que les scores restent comparables entre modules,
et pour que le fold d'un polygone reste stable même quand la vérité terrain
évolue (voir METHODOLOGY.md, section "Stabilisation du découpage k-fold").
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import cohen_kappa_score, precision_score, recall_score

from .band_discovery import RANDOM_STATE, _splits_from_fold_assignment, _stable_fold_assignment
from .indices import mndwi, ndvi, ndwi
from .validation import classification_report, confusion_matrix, probability_metrics

# Ordre des bandes attendu dans le tableau 3D `bands` de supervised_classification()
# (voir core/preprocessing.stack_bands(bands, order=BAND_ORDER)).
BAND_ORDER = ("B02", "B03", "B04", "B08")

# Métrique principale de sélection/classement (Kappa de Cohen, cf. CLAUDE.md : robuste
# aux classes très déséquilibrées, contrairement à l'exactitude brute).
_METRIC_NAME = "cohen_kappa"

# Seuil de décision appliqué aux probabilités de sortie du Random Forest (P(mangrove) >=
# ce seuil => mangrove), remplaçant depuis le 2026-08-06 class_weight="balanced" (seuil
# implicite 0,5) comme réglage par défaut.
#
# Décision (2026-08-06) — voir METHODOLOGY.md, section "Seuillage a posteriori vs
# pondération des classes à l'entraînement", pour le détail complet. Un balayage de
# class_weight avait montré que "balanced" gagne sur le Kappa au seuil 0,5 mais a le pire
# PR-AUC des configurations testées, alors que class_weight=None a le meilleur PR-AUC
# (meilleur pouvoir de classement du modèle sous-jacent) mais un rappel insuffisant au
# seuil par défaut de 0,5. Plutôt que de repondérer les classes à l'entraînement, ce qui
# déforme la fonction de coût interne du modèle, ajuster le seuil de décision a posteriori
# sur les probabilités déjà produites par le modèle non pondéré donne un meilleur
# compromis Kappa/rappel sur ce jeu de données et ce protocole.
#
# Vérification de robustesse effectuée avant adoption (pas seulement un balayage global) :
# le seuil optimal par fold pris isolément varie de 0,17 à 0,33 (moyenne 0,248, écart-type
# 0,062 sur 5 folds) — signe que le choix d'un seuil unique sur l'ensemble des probabilités
# hors-échantillon poolées comporte un biais d'optimisme, chaque fold n'ayant que 150 à
# 320 pixels mangrove pour estimer son propre optimum. Une sélection de seuil imbriquée
# (le seuil est choisi sur 4 folds, puis appliqué tel quel au 5ᵉ, jamais vu lors du choix)
# donne une estimation non biaisée du Kappa attendu de 0,4328 (± 0,0401) pour un seuil
# ainsi choisi — les seuils imbriqués retenus par fold (0,17 à 0,25, moyenne ≈ 0,21) restent
# proches de 0,20 et nettement plus stables que l'optimisation isolée par fold, ce qui
# confirme que 0,20 est un choix raisonnable. Le gain réel sur class_weight="balanced"
# (Kappa 0,4133) est donc plus modeste que le chiffre optimiste obtenu en choisissant le
# seuil directement sur les données servant à le rapporter (+0,0305, Kappa 0,4438) : environ
# +0,0195 (0,4328 contre 0,4133), gain qui reste positif et net une fois corrigé du biais.
DEFAULT_DECISION_THRESHOLD = 0.20


class ClassificationError(Exception):
    """Erreur lors de la classification ou de l'évaluation d'une méthode de classification."""


def threshold_classification(index_array, threshold):
    """Classification binaire par seuillage d'un indice (ex. NDVI).

    Args:
        index_array: ndarray (indice déjà calculé, ex. sortie de core.indices.ndvi()).
        threshold: seuil au-delà duquel (inclus) un pixel est classé mangrove.

    Returns:
        np.ndarray uint8 de même forme que index_array : 1 (mangrove) si
        index_array >= threshold, 0 (non-mangrove) sinon.
    """
    index_array = np.asarray(index_array)
    return (index_array >= threshold).astype(np.uint8)


def _fold_splits(ground_truth_mask, polygon_ids, k_folds, random_state=RANDOM_STATE):
    """Découpage déterministe par polygone, identique à celui de core/band_discovery.py
    (_stable_fold_assignment()) : le fold de chaque polygone est stable d'un appel à l'autre,
    y compris quand la vérité terrain évolue (voir METHODOLOGY.md)."""
    mask = np.asarray(ground_truth_mask).ravel().astype(int)
    groups = np.asarray(polygon_ids).ravel()
    fold_assignment = _stable_fold_assignment(groups, k_folds, salt=random_state)
    return mask, groups, _splits_from_fold_assignment(fold_assignment, k_folds)


def _fold_metrics(y_true, y_pred):
    return {
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def find_optimal_threshold(index_array, ground_truth_mask, polygon_ids, k_folds=5, n_thresholds=101):
    """Détermine le seuil d'indice optimal par validation croisée déterministe par polygone.

    Teste une grille de `n_thresholds` seuils candidats (répartis linéairement sur
    l'étendue observée de `index_array`) ; pour chacun, calcule le Kappa de Cohen moyen
    sur les folds de test du même découpage déterministe par polygone que
    core/band_discovery.py (aucun seuil n'est "entraîné" — comme les formules de
    band_discovery.py, un seuillage n'a pas de paramètre appris à partir des données
    d'entraînement, seule la moyenne inter-fold est calculée, exactement comme
    band_discovery._cv_evaluate()).

    Args:
        index_array: ndarray (indice déjà calculé, ex. NDVI).
        ground_truth_mask: ndarray binaire, mangrove=1, non-mangrove=0.
        polygon_ids: ndarray d'identifiants de polygone (voir
            core/ground_truth.rasterize_polygon_groups()), même forme que index_array.
        k_folds: nombre de folds de la validation croisée.
        n_thresholds: taille de la grille de seuils candidats.

    Returns:
        dict {"best_threshold": float, "score_mean": float, "score_std": float,
        "metric": "cohen_kappa", "k_folds": int,
        "curve": [{"threshold", "kappa_mean", "kappa_std", "precision_mean", "recall_mean"}, ...]}
        — `curve` est triée par seuil croissant, pour traçabilité complète.
    """
    index_array = np.asarray(index_array).ravel()
    mask, _groups, fold_splits = _fold_splits(ground_truth_mask, polygon_ids, k_folds)

    candidate_thresholds = np.linspace(index_array.min(), index_array.max(), n_thresholds)

    curve = []
    for threshold in candidate_thresholds:
        predicted = threshold_classification(index_array, threshold)

        kappas, precisions, recalls = [], [], []
        for _train_idx, test_idx in fold_splits:
            fold_metrics = _fold_metrics(mask[test_idx], predicted[test_idx])
            kappas.append(fold_metrics["kappa"])
            precisions.append(fold_metrics["precision"])
            recalls.append(fold_metrics["recall"])

        curve.append(
            {
                "threshold": float(threshold),
                "kappa_mean": float(np.mean(kappas)),
                "kappa_std": float(np.std(kappas)),
                "precision_mean": float(np.mean(precisions)),
                "recall_mean": float(np.mean(recalls)),
            }
        )

    best = max(curve, key=lambda entry: entry["kappa_mean"])

    return {
        "best_threshold": best["threshold"],
        "score_mean": best["kappa_mean"],
        "score_std": best["kappa_std"],
        "metric": _METRIC_NAME,
        "k_folds": k_folds,
        "curve": curve,
    }


def _build_features(bands, swir_b11):
    """Construit la matrice de features (bandes brutes + NDVI + NDWI + MNDWI + B11 brut) à
    partir du stack 3D BAND_ORDER et de la bande SWIR B11 rééchantillonnée sur la même grille.

    Historique — NDWI (2026-08-02) : ajouté aux features par défaut suite à un test
    comparatif (voir METHODOLOGY.md, section "Ajout de NDWI comme feature") : gain net et
    mesuré, confirmé réellement exploité par le Random Forest (2ᵉ feature la plus importante
    du modèle, derrière NDVI).

    B11 brut (2026-08-03, remplacé depuis) : ajouté seul suite à un premier test comparatif à
    quatre configurations (base ; +MNDWI ; +MNDWI+B11 ; +B11 seul) sous le protocole GroupKFold
    alors en place, retenu sur le critère de performance pure de l'époque. Ce protocole s'est
    révélé instable (voir METHODOLOGY.md, section "Stabilisation du découpage k-fold") ; les
    quatre configurations ont été recalculées sous le découpage déterministe qui l'a remplacé.

    MNDWI + B11 combinés (2026-08-04, config actuelle) : sous le protocole stabilisé, le
    classement entre les quatre configurations se redistribue — "+B11 seul" (alors en place)
    devient la plus faible des trois configurations SWIR sur le Kappa global et le Kappa
    moyen par zone, tandis que "+MNDWI+B11" (combiné) passe en tête sur ces deux métriques et
    n'est jamais la pire des quatre sur aucun des trois axes suivis (Kappa global, Kappa zones
    ciblées, cocoteraie) — "+B11 seul" sacrifiait de la performance générale (dernier rang sur
    Kappa global et zones) pour un gain marginal spécifique à la cocoteraie (1 pixel d'écart
    sur 322). Un test d'ablation confirme que ce n'est pas un simple partage arbitraire d'un
    même signal : la config combinée bat systématiquement les deux configs à un seul
    descripteur SWIR sur les deux métriques générales, signe d'une complémentarité réelle
    entre MNDWI et B11 plutôt que d'une pure redondance — voir METHODOLOGY.md, section
    "Intégration du SWIR comme feature du Random Forest", pour le détail chiffré complet et
    l'avertissement sur l'interprétation de leurs importances individuelles (MNDWI est
    arithmétiquement dérivé de B11, donc fortement corrélé : l'importance d'impureté par
    feature ne permet pas de leur attribuer une contribution causale propre).

    Args:
        bands: np.ndarray (4, height, width) dans l'ordre BAND_ORDER (B02, B03, B04, B08).
        swir_b11: np.ndarray (height, width) — bande B11 rééchantillonnée sur la même grille
            que bands (voir core.preprocessing.resample_swir_bands()). Obligatoire : B11 (et
            MNDWI, qui en dérive) font partie des features par défaut, pas d'une option
            silencieusement désactivée en son absence (cf. la même logique que
            MissingBandError dans core/indices.py).
    """
    bands = np.asarray(bands)
    if bands.shape[0] != len(BAND_ORDER):
        raise ClassificationError(
            f"bands doit avoir {len(BAND_ORDER)} bandes dans l'ordre {BAND_ORDER} "
            f"(B02, B03, B04, B08) ; forme reçue : {bands.shape}."
        )
    if swir_b11 is None:
        raise ClassificationError(
            "swir_b11 est requis : B11 fait partie des features par défaut du Random Forest "
            "(voir core.preprocessing.resample_swir_bands() pour l'obtenir sur la grille R10)."
        )
    swir_b11 = np.asarray(swir_b11)
    if swir_b11.shape != bands[0].shape:
        raise ClassificationError(
            f"swir_b11 doit avoir la même forme que les bandes R10 ({bands[0].shape}) ; "
            f"forme reçue : {swir_b11.shape}."
        )

    b02, b03, b04, b08 = (bands[i].ravel() for i in range(4))
    ndvi_values = ndvi(bands[3], bands[2]).ravel()
    ndwi_values = ndwi(bands[1], bands[3]).ravel()
    mndwi_values = mndwi(bands[1], swir_b11).ravel()
    b11_values = swir_b11.astype(np.float32).ravel()

    features = np.column_stack(
        [b02, b03, b04, b08, ndvi_values, ndwi_values, mndwi_values, b11_values]
    ).astype(np.float32)
    feature_names = [*BAND_ORDER, "NDVI", "NDWI", "MNDWI", "B11"]
    return features, feature_names


def supervised_classification(
    bands,
    swir_b11,
    ground_truth_mask,
    polygon_ids,
    method="random_forest",
    k_folds=5,
    n_estimators=200,
    class_weight=None,
    decision_threshold=DEFAULT_DECISION_THRESHOLD,
):
    """Classification supervisée (Random Forest) : features = bandes brutes (BAND_ORDER) + NDVI + NDWI + MNDWI + B11.

    Même protocole déterministe par polygone que core/band_discovery.py, mais avec un
    modèle réellement entraîné à chaque fold (contrairement au seuillage, sans
    paramètre appris) : pour chaque fold, le modèle est entraîné sur les pixels
    d'entraînement puis évalué sur les pixels de test tenus à l'écart.

    `class_weight=None` et `decision_threshold=DEFAULT_DECISION_THRESHOLD` (0,20) sont le
    réglage par défaut depuis le 2026-08-06 : plutôt que de compenser le fort déséquilibre
    de classes (≈0,8 % de pixels mangrove) en repondérant les classes à l'entraînement
    (`class_weight="balanced"`, réglage par défaut jusqu'alors), la classe minoritaire est
    compensée en abaissant a posteriori le seuil de décision appliqué aux probabilités
    produites par un modèle non pondéré — voir DEFAULT_DECISION_THRESHOLD ci-dessus et
    METHODOLOGY.md pour la comparaison chiffrée et la vérification de robustesse par fold
    qui justifient ce choix. `class_weight="balanced"` reste utilisable en passant
    explicitement ce paramètre, pour comparaison ou compatibilité avec du code existant.

    Args:
        bands: np.ndarray (4, height, width) dans l'ordre BAND_ORDER (B02, B03, B04, B08) —
            voir core/preprocessing.stack_bands(bands, order=BAND_ORDER).
        swir_b11: np.ndarray (height, width) — bande B11 rééchantillonnée sur la même grille
            que bands, voir core.preprocessing.resample_swir_bands(). Requis, voir
            _build_features().
        ground_truth_mask: ndarray binaire (height, width), mangrove=1, non-mangrove=0.
        polygon_ids: ndarray (height, width) d'identifiants de polygone (voir
            core/ground_truth.rasterize_polygon_groups()).
        method: seule la valeur "random_forest" est implémentée pour l'instant.
        k_folds: nombre de folds de la validation croisée.
        n_estimators: nombre d'arbres du Random Forest (identique pour les folds et le
            modèle final).
        class_weight: paramètre `class_weight` de RandomForestClassifier (voir
            scikit-learn). `None` par défaut (voir ci-dessus) ; `"balanced"` ou un dict
            explicite ({0: poids, 1: poids}) restent acceptés.
        decision_threshold: seuil appliqué à P(mangrove) pour décider de la classe prédite
            (mangrove si P(mangrove) >= decision_threshold), pour les métriques par fold ET
            la matrice de confusion / le rapport hors-échantillon agrégés. N'affecte pas
            les probabilités elles-mêmes (roc_auc/pr_auc, qui en sont indépendants).

    Returns:
        dict {"model": RandomForestClassifier entraîné sur l'ensemble des pixels,
        "score_mean": float, "score_std": float, "metric": "cohen_kappa", "k_folds": int,
        "class_weight": la valeur reçue, "decision_threshold": la valeur reçue,
        "feature_importances": {nom_feature: importance},
        "confusion_matrix": voir core.validation.confusion_matrix(),
        "classification_report": voir core.validation.classification_report(),
        "roc_auc": float, "pr_auc": float — voir core.validation.probability_metrics()}.
        Les quatre clés de métriques hors-échantillon sont calculées sur les
        prédictions/probabilités agrégées sur l'ensemble des folds (chaque pixel évalué par
        le modèle du fold qui ne l'a pas vu à l'entraînement), pas sur le modèle final
        réévalué sur ses propres données d'entraînement — cohérent avec le reste du
        protocole du projet (voir METHODOLOGY.md).

    Raises:
        ClassificationError: si `bands` n'a pas la forme attendue (4, height, width), ou si
            `swir_b11` est absent ou de forme incompatible.
        NotImplementedError: si method != "random_forest".
    """
    if method != "random_forest":
        raise NotImplementedError(
            f"Seule method='random_forest' est implémentée pour l'instant (reçu : '{method}')."
        )

    features, feature_names = _build_features(bands, swir_b11)
    mask, _groups, fold_splits = _fold_splits(ground_truth_mask, polygon_ids, k_folds)

    kappas, precisions, recalls = [], [], []
    oof_predicted = np.empty(mask.shape[0], dtype=np.uint8)
    oof_probability = np.empty(mask.shape[0], dtype=np.float64)
    for train_idx, test_idx in fold_splits:
        fold_model = RandomForestClassifier(
            n_estimators=n_estimators, class_weight=class_weight, random_state=RANDOM_STATE, n_jobs=-1
        )
        fold_model.fit(features[train_idx], mask[train_idx])
        mangrove_column = list(fold_model.classes_).index(1)
        probability = fold_model.predict_proba(features[test_idx])[:, mangrove_column]
        predicted = (probability >= decision_threshold).astype(np.uint8)

        oof_predicted[test_idx] = predicted
        oof_probability[test_idx] = probability

        fold_metrics = _fold_metrics(mask[test_idx], predicted)
        kappas.append(fold_metrics["kappa"])
        precisions.append(fold_metrics["precision"])
        recalls.append(fold_metrics["recall"])

    final_model = RandomForestClassifier(
        n_estimators=n_estimators, class_weight=class_weight, random_state=RANDOM_STATE, n_jobs=-1
    )
    final_model.fit(features, mask)

    oof_auc = probability_metrics(mask, oof_probability)

    return {
        "model": final_model,
        "score_mean": float(np.mean(kappas)),
        "score_std": float(np.std(kappas)),
        "metric": _METRIC_NAME,
        "k_folds": k_folds,
        "class_weight": class_weight,
        "decision_threshold": decision_threshold,
        "feature_importances": dict(zip(feature_names, final_model.feature_importances_.astype(float).tolist())),
        "confusion_matrix": confusion_matrix(mask, oof_predicted),
        "classification_report": classification_report(mask, oof_predicted),
        "roc_auc": oof_auc["roc_auc"],
        "pr_auc": oof_auc["pr_auc"],
    }


def predict_raster(model, bands, swir_b11, decision_threshold=DEFAULT_DECISION_THRESHOLD):
    """Applique un modèle déjà entraîné à une scène complète (pas seulement aux pixels de
    vérité terrain), en reconstruisant exactement la même matrice de features que celle
    utilisée pour l'entraîner.

    Destiné à être appelé avec le modèle final retourné par supervised_classification()
    (result["model"], déjà entraîné sur l'ensemble des pixels de vérité terrain), pour
    produire un raster classifié sur toute l'emprise — c'est le pont utilisé par la couche
    UI (voir mangrove_extraction/ui/controller.py) pour obtenir un résultat affichable dans
    QGIS, sans dupliquer la construction des features ni toucher à _build_features() depuis
    l'extérieur de ce module.

    Décide via P(mangrove) >= decision_threshold plutôt que model.predict() (qui applique
    toujours un seuil implicite de 0,5, indépendant du seuil éventuellement utilisé par
    supervised_classification() pour rapporter ses métriques) : decision_threshold doit
    donc être la même valeur que celle passée à supervised_classification() pour que le
    raster produit soit cohérent avec les métriques déjà rapportées à l'utilisateur — voir
    DEFAULT_DECISION_THRESHOLD.

    Args:
        model: un estimateur scikit-learn déjà entraîné (typiquement
            supervised_classification(...)["model"]), exposant predict_proba().
        bands: np.ndarray (4, height, width) dans l'ordre BAND_ORDER — voir _build_features().
        swir_b11: np.ndarray (height, width) — voir _build_features(). Requis.
        decision_threshold: seuil appliqué à P(mangrove) — voir DEFAULT_DECISION_THRESHOLD
            et supervised_classification().

    Returns:
        np.ndarray uint8 (height, width) : 1 (mangrove) / 0 (non-mangrove).

    Raises:
        ClassificationError: mêmes validations de forme que _build_features() (bands
            n'a pas 4 bandes, swir_b11 absent ou de forme incompatible).
    """
    features, _feature_names = _build_features(bands, swir_b11)
    height, width = bands.shape[1], bands.shape[2]
    mangrove_column = list(model.classes_).index(1)
    probability = model.predict_proba(features)[:, mangrove_column]
    return (probability >= decision_threshold).astype(np.uint8).reshape(height, width)


def compare_classification_methods(
    bands,
    swir_b11,
    ground_truth_mask,
    polygon_ids,
    k_folds=5,
    n_thresholds=101,
    n_estimators=200,
    class_weight=None,
    decision_threshold=DEFAULT_DECISION_THRESHOLD,
):
    """Compare le seuillage NDVI optimal au Random Forest, sur le même protocole de validation croisée.

    Args:
        bands: np.ndarray (4, height, width) dans l'ordre BAND_ORDER — voir
            supervised_classification(). Le NDVI utilisé pour le seuillage est
            recalculé à partir de bands[2] (B04) et bands[3] (B08).
        swir_b11: np.ndarray (height, width) — voir supervised_classification(). Le
            seuillage NDVI (méthode de repli) n'en a pas besoin ; seul le Random Forest
            l'utilise, via _build_features().
        ground_truth_mask: ndarray binaire (height, width), mangrove=1, non-mangrove=0.
        polygon_ids: ndarray (height, width) d'identifiants de polygone.
        k_folds: nombre de folds de la validation croisée (identique pour les deux méthodes).
        n_thresholds: taille de la grille de seuils testée par find_optimal_threshold().
        class_weight: transmis tel quel à supervised_classification() (voir sa docstring).
        decision_threshold: transmis tel quel à supervised_classification() (voir sa
            docstring et DEFAULT_DECISION_THRESHOLD) ; n'affecte pas le seuillage NDVI
            (méthode indépendante, son propre seuil optimal est recherché séparément).

    Returns:
        dict structuré : résultats du seuillage NDVI, du Random Forest, écart de score
        et méthode la plus performante sur ce jeu de données — pas un simple verdict
        binaire. La lecture méthodologique de ce résultat (la complexité du Random
        Forest est-elle justifiée ?) est documentée dans METHODOLOGY.md, pas encodée
        ici comme un jugement automatique.
    """
    bands = np.asarray(bands)
    ndvi_values = ndvi(bands[3], bands[2])

    threshold_result = find_optimal_threshold(
        ndvi_values, ground_truth_mask, polygon_ids, k_folds=k_folds, n_thresholds=n_thresholds
    )
    rf_result = supervised_classification(
        bands,
        swir_b11,
        ground_truth_mask,
        polygon_ids,
        k_folds=k_folds,
        n_estimators=n_estimators,
        class_weight=class_weight,
        decision_threshold=decision_threshold,
    )

    score_diff = rf_result["score_mean"] - threshold_result["score_mean"]

    return {
        "metric": _METRIC_NAME,
        "k_folds": k_folds,
        "threshold_method": {
            "name": "ndvi_threshold",
            "best_threshold": threshold_result["best_threshold"],
            "score_mean": threshold_result["score_mean"],
            "score_std": threshold_result["score_std"],
        },
        "random_forest_method": {
            "name": "random_forest",
            "score_mean": rf_result["score_mean"],
            "score_std": rf_result["score_std"],
            "feature_importances": rf_result["feature_importances"],
        },
        "score_diff_rf_minus_threshold": float(score_diff),
        "random_forest_beats_threshold": bool(score_diff > 0),
    }
