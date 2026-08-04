"""Validation quantitative des sorties de classification (matrice de confusion, ...).

CLAUDE.md prévoit explicitement la matrice de confusion, l'indice Kappa et la
précision/rappel par classe comme sortie native du plugin (« à intégrer comme
sortie du plugin, pas comme étape manuelle externe »), pas comme un calcul ad hoc
réservé aux sessions de développement. Ce module rassemble ces calculs de
validation à un seul endroit testable, plutôt que de les redupliquer dans des
scripts de diagnostic jetables (comme cela a été fait ponctuellement lors du
diagnostic de sur-classification de core/classification.py) — et pourra être
appelé aussi bien depuis des tests que, plus tard, depuis l'interface QGIS pour
afficher un rapport de validation à l'utilisateur final.

Module pur Python (numpy + scikit-learn + openpyxl pour l'export .xlsx), aucune
dépendance à qgis.core / qgis.gui, testable avec pytest sans lancer QGIS.
"""

import numpy as np
import openpyxl
from sklearn.metrics import average_precision_score as _sk_average_precision_score
from sklearn.metrics import cohen_kappa_score as _sk_cohen_kappa_score
from sklearn.metrics import confusion_matrix as _sk_confusion_matrix
from sklearn.metrics import roc_auc_score as _sk_roc_auc_score

# Convention de classes utilisée dans tout core/ depuis core/ground_truth.py :
# 0 = non-mangrove, 1 = mangrove.
_LABELS = [0, 1]


class ValidationExportError(Exception):
    """Erreur lors de l'export d'un rapport de validation (ex. échec d'écriture .xlsx)."""


def confusion_matrix(y_true, y_pred):
    """Matrice de confusion entre étiquettes vraies et prédites, avec labels explicites.

    Fine enveloppe autour de sklearn.metrics.confusion_matrix : la valeur ajoutée
    n'est pas le calcul (déjà correct dans scikit-learn) mais de fixer l'ordre des
    labels de façon déterministe (0=non-mangrove, 1=mangrove) plutôt que de laisser
    sklearn les déduire de l'ordre d'apparition dans y_true/y_pred. Sans ce
    paramètre explicite, un fold de validation croisée ne contenant par hasard
    aucun vrai positif produirait une matrice 1x1 (une seule classe observée) au
    lieu d'une matrice 2x2 avec une ligne ou colonne à zéro — cassant tout code
    appelant qui suppose une forme (2, 2) fixe.

    Args:
        y_true: ndarray 1D d'étiquettes vraies (0 ou 1).
        y_pred: ndarray 1D d'étiquettes prédites (0 ou 1), même longueur que y_true.

    Returns:
        dict {"matrix": ndarray (2, 2) — lignes = vérité, colonnes = prédiction,
        dans l'ordre de "labels" ; "labels": [0, 1]}.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    matrix = _sk_confusion_matrix(y_true, y_pred, labels=_LABELS)

    return {"matrix": matrix, "labels": list(_LABELS)}


def classification_report(y_true, y_pred):
    """Rapport de validation complet : exactitude globale, Kappa, précision/rappel/F1 par classe.

    Réutilise confusion_matrix() ci-dessus comme unique source de vérité : l'exactitude
    et les métriques par classe sont dérivées arithmétiquement de la même matrice
    (comptages diagonaux/marginaux), pas recalculées indépendamment via un second appel
    scikit-learn — ce qui garantit que ce rapport et une matrice de confusion affichée
    séparément ne peuvent jamais se contredire (ex. par une gestion différente de la
    division par zéro entre deux fonctions sklearn distinctes).

    Le Kappa de Cohen (pas l'exactitude brute) reste la métrique de référence du projet
    (cf. core/classification.py, CLAUDE.md) car robuste au fort déséquilibre de classes
    de ce jeu de données ; il est calculé séparément via cohen_kappa_score car il ne se
    déduit pas arithmétiquement de la seule matrice de confusion 2x2 de la même façon
    (il dépend des marges, mais la formule elle-même n'est pas une simple lecture de la
    matrice comme le sont précision/rappel/F1).

    Args:
        y_true: ndarray 1D d'étiquettes vraies (0 ou 1).
        y_pred: ndarray 1D d'étiquettes prédites (0 ou 1), même longueur que y_true.

    Returns:
        dict {"accuracy": float, "cohen_kappa": float,
        "per_class": {0: {"precision", "recall", "f1", "support"}, 1: {...}}}.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    matrix = confusion_matrix(y_true, y_pred)["matrix"]
    total = matrix.sum()
    accuracy = float(np.trace(matrix) / total) if total else 0.0

    # Une seule classe présente dans y_true ET y_pred (ex. un polygone homogène évalué
    # isolément par evaluate_by_zone()) rend le Kappa mathématiquement indéfini (0/0) :
    # replace_undefined_by=1.0 traite ce cas dégénéré comme un accord parfait plutôt que
    # de propager un NaN qui casserait tout tri/agrégation en aval.
    cohen_kappa = float(
        _sk_cohen_kappa_score(y_true, y_pred, labels=_LABELS, replace_undefined_by=1.0)
    )

    per_class = {}
    for i, label in enumerate(_LABELS):
        true_positive = matrix[i, i]
        false_positive = matrix[:, i].sum() - true_positive
        false_negative = matrix[i, :].sum() - true_positive
        support = matrix[i, :].sum()

        precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
        recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        per_class[label] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(support),
        }

    return {"accuracy": accuracy, "cohen_kappa": cohen_kappa, "per_class": per_class}


def probability_metrics(y_true, y_score):
    """Aire sous la courbe ROC et aire sous la courbe précision-rappel, à partir de scores
    continus (probabilité prédite de la classe mangrove), pas de prédictions binaires.

    Les deux sont rapportées plutôt qu'une seule, pour une raison propre à ce jeu de
    données : la prévalence de la classe mangrove y est extrême (≈0,8 % des pixels,
    voir METHODOLOGY.md). Le ROC-AUC reste optimiste dans ce régime — le taux de faux
    positifs qu'il utilise en abscisse est dominé par l'immense population de vrais
    négatifs, donc un grand nombre de faux positifs en valeur absolue ne fait bouger ce
    taux que très peu. Le PR-AUC (aire sous précision/rappel), qui ne fait intervenir que
    des quantités relatives à la classe positive (précision, rappel), reste sensible à ce
    même volume de faux positifs et donne donc une image plus fidèle de la difficulté
    réelle de détecter la mangrove sur ce jeu de données — c'est la métrique à privilégier
    ici, le ROC-AUC restant rapporté à titre de repère plus familier/comparable à d'autres
    études.

    Args:
        y_true: ndarray 1D d'étiquettes vraies (0 ou 1).
        y_score: ndarray 1D de scores continus (ex. probabilité de la classe 1 prédite par
            un classifieur, `model.predict_proba(...)[:, 1]`), même longueur que y_true.

    Returns:
        dict {"roc_auc": float, "pr_auc": float}.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    return {
        "roc_auc": float(_sk_roc_auc_score(y_true, y_score)),
        "pr_auc": float(_sk_average_precision_score(y_true, y_score)),
    }


def evaluate_by_zone(y_true, y_pred, zone_ids, include_background=False):
    """Calcule classification_report() séparément pour chaque zone de zone_ids.

    Permet de repérer si l'erreur du classificateur est diffuse ou concentrée dans
    quelques zones spécifiques (ex. un polygone particulier systématiquement mal
    classé) plutôt que de se contenter d'un score global qui moyenne tout — c'est
    exactement ce qui a permis, lors du diagnostic de sur-classification de
    core/classification.py, de localiser les faux positifs à haute confiance au lieu
    de se limiter à un Kappa agrégé.

    Args:
        y_true, y_pred: voir classification_report().
        zone_ids: ndarray 1D de même longueur que y_true, identifiant de zone par
            pixel (ex. core.ground_truth.rasterize_polygon_groups(), ou tout autre
            raster de zones défini par l'appelant).
        include_background: si False (défaut), ignore zone_ids == 0 (convention
            "hors de toute zone/polygone" de rasterize_polygon_groups()) — à mettre
            à True explicitement pour évaluer aussi l'arrière-plan comme une zone.

    ATTENTION — Kappa dégénéré sur des zones homogènes : si zone_ids correspond à des
    polygones individuels de vérité terrain, chaque zone est par construction
    monoclasse (un seul polygone = une seule valeur de Classe). Le Kappa de Cohen y est
    alors soit exactement 0 (dès qu'une seule erreur survient — propriété mathématique
    du Kappa quand y_true n'a aucune variance, pas un signe d'échec total) soit 1
    (accord parfait, voir classification_report()) : il ne distingue pas "un peu faux"
    de "très faux" sur ce type de zone. Utiliser plutôt "accuracy" (proportion de
    pixels corrects dans la zone) pour départager des zones homogènes entre elles ;
    le Kappa par zone reste pertinent pour des zones couvrant les deux classes.

    Returns:
        dict {"reports": {zone_id: classification_report(...)}, "summary": [...]} —
        summary est une liste de {"zone_id", "cohen_kappa", "accuracy", "n_pixels"}
        triée par cohen_kappa croissant (zones les moins bien classées en premier).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    zone_ids = np.asarray(zone_ids)

    unique_zones = np.unique(zone_ids)
    if not include_background:
        unique_zones = unique_zones[unique_zones != 0]

    reports = {}
    summary = []
    for zone in unique_zones:
        zone_mask = zone_ids == zone
        report = classification_report(y_true[zone_mask], y_pred[zone_mask])

        zone_key = int(zone)
        reports[zone_key] = report
        summary.append(
            {
                "zone_id": zone_key,
                "cohen_kappa": report["cohen_kappa"],
                "accuracy": report["accuracy"],
                "n_pixels": int(zone_mask.sum()),
            }
        )

    summary.sort(key=lambda entry: entry["cohen_kappa"])

    return {"reports": reports, "summary": summary}


_CLASS_LABELS_FR = {0: "Non-mangrove", 1: "Mangrove"}


def export_metrics_to_excel(result, metadata, output_path):
    """Écrit un rapport de classification (métriques scalaires + matrice de confusion)
    dans un classeur .xlsx à une seule feuille.

    Args:
        result: dict contenant au moins les clés produites par
            core.classification.supervised_classification() : "score_mean", "score_std"
            (Kappa, moyenne/écart-type inter-fold), "classification_report" (voir
            classification_report() ci-dessus), "confusion_matrix" (voir confusion_matrix()
            ci-dessus), "roc_auc", "pr_auc" (voir probability_metrics() ci-dessus).
        metadata: dict {"computed_at": str, "n_estimators": int, "n_features": int,
            "band_names": list[str]} — informations de traçabilité, non recalculées ici :
            l'horodatage n'est délibérément pas généré par cette fonction (elle resterait
            sinon non déterministe, donc plus difficile à tester ligne à ligne) — c'est à
            l'appelant de le fournir au moment qui a du sens pour lui (ex. fin du pipeline
            de classification, pas fin de l'export).
        output_path: chemin du fichier .xlsx à créer (écrasé s'il existe déjà).

    Returns:
        output_path (str).

    Raises:
        ValidationExportError: échec d'écriture (répertoire invalide, permissions, disque
            plein) ou clé requise absente de `result`/`metadata`.
    """
    try:
        report = result["classification_report"]
        matrix = result["confusion_matrix"]["matrix"]

        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "Résumé"

        rows = [
            ("Rapport de classification — Mangrove Extraction",),
            (f"Date/heure du calcul : {metadata['computed_at']}",),
            (f"Nombre d'arbres (n_estimators) : {metadata['n_estimators']}",),
            (f"Nombre de features : {metadata['n_features']}",),
            (f"Bandes en entrée : {', '.join(metadata['band_names'])}",),
            (),
            ("Métrique", "Valeur"),
            ("Kappa (moyenne ± écart-type, validation croisée)", f"{result['score_mean']:.4f} ± {result['score_std']:.4f}"),
            ("Accuracy", report["accuracy"]),
            ("ROC-AUC", result["roc_auc"]),
            ("PR-AUC", result["pr_auc"]),
        ]
        for class_id in (0, 1):
            class_metrics = report["per_class"][class_id]
            label = _CLASS_LABELS_FR[class_id]
            rows.extend(
                [
                    (f"Précision — {label}", class_metrics["precision"]),
                    (f"Rappel — {label}", class_metrics["recall"]),
                    (f"F1 — {label}", class_metrics["f1"]),
                    (f"Support (pixels) — {label}", class_metrics["support"]),
                ]
            )
        rows.append(())
        rows.append(("Matrice de confusion (lignes = classe réelle, colonnes = classe prédite)",))
        rows.append(("", "Prédit non-mangrove", "Prédit mangrove"))
        rows.append(("Réf. non-mangrove", int(matrix[0, 0]), int(matrix[0, 1])))
        rows.append(("Réf. mangrove", int(matrix[1, 0]), int(matrix[1, 1])))

        for row in rows:
            sheet.append(row)

        workbook.save(output_path)
    except KeyError as exc:
        raise ValidationExportError(f"Clé attendue absente de result/metadata : {exc}") from exc
    except OSError as exc:
        raise ValidationExportError(f"Échec d'écriture du fichier '{output_path}' ({exc})") from exc

    return output_path
