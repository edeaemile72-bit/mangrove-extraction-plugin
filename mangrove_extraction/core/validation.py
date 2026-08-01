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

Module pur Python (numpy + scikit-learn uniquement), aucune dépendance à
qgis.core / qgis.gui, testable avec pytest sans lancer QGIS.
"""

import numpy as np
from sklearn.metrics import confusion_matrix as _sk_confusion_matrix

# Convention de classes utilisée dans tout core/ depuis core/ground_truth.py :
# 0 = non-mangrove, 1 = mangrove.
_LABELS = [0, 1]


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
