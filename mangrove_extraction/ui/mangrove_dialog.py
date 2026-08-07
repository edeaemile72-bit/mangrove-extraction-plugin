"""Dialogue QGIS de classification mangrove.

Toute la logique spécifique à QGIS (widgets, sélection de couches du projet,
rendu du raster de sortie, boîtes de dialogue d'erreur) vit dans ce fichier et
nulle part ailleurs — aucune décision scientifique n'y est prise, tout le
calcul est délégué à mangrove_extraction.ui.controller.run_classification_pipeline()
(lui-même un pur pont vers mangrove_extraction.core, sans dépendance QGIS).
Voir METHODOLOGY.md, section "Interface QGIS", pour la justification des
choix d'interface (traitement synchrone avec progression par étapes plutôt
que QThread, sélection parmi les couches déjà chargées plutôt qu'un
navigateur de fichiers, champ "Classe" non configurable dans cette version).
"""

import os
import tempfile
import uuid

from qgis.PyQt.QtCore import QCoreApplication
from qgis.PyQt.QtGui import QColor
from qgis.PyQt.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QMessageBox,
    QProgressBar,
    QSpinBox,
    QVBoxLayout,
)
from qgis.core import QgsMapLayerProxyModel, QgsPalettedRasterRenderer, QgsProject, QgsRasterLayer
from qgis.gui import QgsMapLayerComboBox

from ..core.classification import DEFAULT_DECISION_THRESHOLD, ClassificationError
from ..core.ground_truth import GroundTruthError
from ..core.preprocessing import AlignmentError, BandLoadError, RasterWriteError
from .controller import run_classification_pipeline
from .results_dialog import ClassificationResultsDialog

# Bandes requises par la configuration actuelle du classifieur (config C, 8 features :
# B02/B03/B04/B08 + NDVI/NDWI/MNDWI/B11 — voir core.classification._build_features()).
_R10_BANDS = ("B02", "B03", "B04", "B08")

# Nombre d'arbres du Random Forest, mêmes bornes que ce qui a de sens pour
# core.classification.supervised_classification() (défaut de production = 200).
_N_ESTIMATORS_DEFAULT = 200
_N_ESTIMATORS_MIN = 10
_N_ESTIMATORS_MAX = 1000
_N_ESTIMATORS_STEP = 10

# Seuil de décision (P(mangrove) >= seuil), exposé dans l'interface plutôt que figé dans le
# code : la valeur par défaut (voir core.classification.DEFAULT_DECISION_THRESHOLD, décision
# du 2026-08-06, METHODOLOGY.md) reflète un arbitrage précision/rappel particulier, que
# l'utilisateur doit pouvoir déplacer selon son propre usage (ex. rappel maximal pour une
# première prospection de terrain, précision plus élevée pour une cartographie publiée).
_DECISION_THRESHOLD_MIN = 0.05
_DECISION_THRESHOLD_MAX = 0.95
_DECISION_THRESHOLD_STEP = 0.05


class _InputSelectionError(Exception):
    """Une couche requise n'est pas sélectionnée, ou ne correspond pas à un fichier local."""


def _split_layer_source(layer):
    """Sépare le chemin de fichier d'un éventuel suffixe de couche (ex. GeoPackage
    multi-couches : "chemin.gpkg|layername=xxx"). Retourne (chemin, suffixe_ou_None)."""
    source = layer.source()
    if "|" in source:
        path, _, suffix = source.partition("|")
        return path, suffix
    return source, None


class MangroveDialog(QDialog):
    """Dialogue principal : sélection des bandes/vérité terrain, lancement de la
    classification, affichage du résultat."""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.setWindowTitle("Mangrove Extraction — Classification")
        self._band_combos = {}
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        bands_group = QGroupBox("Bandes Sentinel-2")
        bands_form = QFormLayout()
        for band_name in _R10_BANDS:
            combo = QgsMapLayerComboBox()
            combo.setFilters(QgsMapLayerProxyModel.RasterLayer)
            self._band_combos[band_name] = combo
            bands_form.addRow(band_name, combo)
        b11_combo = QgsMapLayerComboBox()
        b11_combo.setFilters(QgsMapLayerProxyModel.RasterLayer)
        self._band_combos["B11"] = b11_combo
        bands_form.addRow("B11 (SWIR, 20 m — rééchantillonné automatiquement)", b11_combo)
        bands_group.setLayout(bands_form)
        bands_note = QLabel("Les couches doivent déjà être chargées dans le projet QGIS.")
        bands_note.setWordWrap(True)
        bands_group_layout = QVBoxLayout()
        bands_group_layout.addWidget(bands_group)
        bands_group_layout.addWidget(bands_note)
        layout.addLayout(bands_group_layout)

        gt_group = QGroupBox("Vérité terrain")
        gt_form = QFormLayout()
        self._ground_truth_combo = QgsMapLayerComboBox()
        self._ground_truth_combo.setFilters(QgsMapLayerProxyModel.PolygonLayer)
        gt_form.addRow("Couche de polygones", self._ground_truth_combo)
        gt_group.setLayout(gt_form)
        gt_note = QLabel(
            "Le champ « Classe » (0/1, sans valeur nulle) est requis dans la couche. Cette couche doit "
            "aussi correspondre à la même zone géographique que les bandes sélectionnées ci-dessus : le "
            "modèle est ré-entraîné à chaque exécution (rien n'est préchargé), une vérité terrain sans "
            "recouvrement avec l'emprise des bandes est donc rejetée avant tout calcul."
        )
        gt_note.setWordWrap(True)
        gt_group_layout = QVBoxLayout()
        gt_group_layout.addWidget(gt_group)
        gt_group_layout.addWidget(gt_note)
        layout.addLayout(gt_group_layout)

        params_group = QGroupBox("Paramètres (optionnel)")
        params_form = QFormLayout()
        self._n_estimators_spin = QSpinBox()
        self._n_estimators_spin.setRange(_N_ESTIMATORS_MIN, _N_ESTIMATORS_MAX)
        self._n_estimators_spin.setSingleStep(_N_ESTIMATORS_STEP)
        self._n_estimators_spin.setValue(_N_ESTIMATORS_DEFAULT)
        params_form.addRow("Nombre d'arbres (n_estimators)", self._n_estimators_spin)

        self._decision_threshold_spin = QDoubleSpinBox()
        self._decision_threshold_spin.setRange(_DECISION_THRESHOLD_MIN, _DECISION_THRESHOLD_MAX)
        self._decision_threshold_spin.setSingleStep(_DECISION_THRESHOLD_STEP)
        self._decision_threshold_spin.setDecimals(2)
        self._decision_threshold_spin.setValue(DEFAULT_DECISION_THRESHOLD)
        params_form.addRow("Seuil de décision (P(mangrove) ≥ seuil)", self._decision_threshold_spin)
        threshold_note = QLabel(
            f"Défaut {DEFAULT_DECISION_THRESHOLD:.2f} (voir METHODOLOGY.md) : abaisser augmente le rappel "
            "mangrove au prix de plus de faux positifs, l'augmenter fait l'inverse."
        )
        threshold_note.setWordWrap(True)
        params_form.addRow("", threshold_note)

        params_group.setLayout(params_form)
        layout.addWidget(params_group)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        layout.addWidget(self._progress_bar)

        self._status_label = QLabel("")
        layout.addWidget(self._status_label)

        self._button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._button_box.button(QDialogButtonBox.Ok).setText("Lancer la classification")
        self._button_box.accepted.connect(self._on_run_clicked)
        self._button_box.rejected.connect(self.reject)
        layout.addWidget(self._button_box)

    def _selected_path(self, combo, label):
        layer = combo.currentLayer()
        if layer is None:
            raise _InputSelectionError(f"Sélectionnez une couche pour « {label} ».")
        path, suffix = _split_layer_source(layer)
        if not os.path.isfile(path):
            raise _InputSelectionError(
                f"La couche sélectionnée pour « {label} » ne correspond pas à un fichier "
                "local sur disque (ex. couche distante) — sélectionnez une couche chargée "
                "depuis un fichier."
            )
        return path, suffix

    def _update_progress(self, stage_name, fraction):
        # Un seul appel (l'entraînement du modèle) domine largement la durée totale et n'a
        # pas de hook de progression interne dans core.classification.supervised_classification()
        # (changer sa signature juste pour l'UI serait hors périmètre de cette version) : la
        # barre passe en mode indéterminé pour cette étape précise, plutôt que de rester figée
        # sur une valeur qui ne progresse pas.
        if stage_name == "Entraînement du modèle (Random Forest, validation croisée)":
            self._progress_bar.setRange(0, 0)
        else:
            self._progress_bar.setRange(0, 100)
            self._progress_bar.setValue(int(fraction * 100))
        self._status_label.setText(stage_name)
        QCoreApplication.processEvents()

    def _on_run_clicked(self):
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._status_label.setText("")
        self._button_box.button(QDialogButtonBox.Ok).setEnabled(False)

        try:
            band_paths = {}
            for band_name in _R10_BANDS:
                path, _suffix = self._selected_path(self._band_combos[band_name], band_name)
                band_paths[band_name] = path
            swir_b11_path, _suffix = self._selected_path(self._band_combos["B11"], "B11")
            ground_truth_path, gt_suffix = self._selected_path(self._ground_truth_combo, "vérité terrain")
            if gt_suffix:
                QMessageBox.warning(
                    self,
                    "Mangrove Extraction",
                    "La couche de vérité terrain provient d'un fichier multi-couches "
                    f"(« {gt_suffix} »). Seule la couche par défaut du fichier sera utilisée — "
                    "sélectionner une couche précise dans un GeoPackage n'est pas pris en charge "
                    "dans cette version.",
                )

            n_estimators = self._n_estimators_spin.value()
            decision_threshold = self._decision_threshold_spin.value()
            output_path = os.path.join(
                tempfile.gettempdir(), f"mangrove_classification_{uuid.uuid4().hex}.tif"
            )

            result = run_classification_pipeline(
                band_paths,
                swir_b11_path,
                ground_truth_path,
                output_path,
                n_estimators=n_estimators,
                decision_threshold=decision_threshold,
                progress_callback=self._update_progress,
            )
        except _InputSelectionError as exc:
            QMessageBox.critical(self, "Mangrove Extraction", str(exc))
            return
        except (BandLoadError, AlignmentError, GroundTruthError, ClassificationError, RasterWriteError) as exc:
            QMessageBox.critical(self, "Mangrove Extraction", str(exc))
            return
        except Exception as exc:  # noqa: BLE001 — dernier repli, ne doit jamais faire planter QGIS
            QMessageBox.critical(self, "Mangrove Extraction", f"Erreur inattendue : {exc}")
            return
        finally:
            self._button_box.button(QDialogButtonBox.Ok).setEnabled(True)

        self._load_result_layer(result["output_path"])
        n_estimators = self._n_estimators_spin.value()

        # self.accept() ferme ce dialogue (et met fin à sa propre boucle modale) *avant*
        # d'ouvrir le dialogue de résultats, plutôt que d'imbriquer un second exec_() dans le
        # gestionnaire de clic d'un dialogue déjà modal. Fait suite à un plantage natif de
        # QGIS reproduit sur ce bouton (voir METHODOLOGY.md) : réduire la profondeur
        # d'imbrication des boucles modales est une des deux corrections apportées, l'autre
        # étant sur le QFileDialog du bouton d'export (voir results_dialog.py).
        self.accept()

        results_dialog = ClassificationResultsDialog(
            result, n_estimators, layer_added=True, parent=self.iface.mainWindow()
        )
        results_dialog.exec_()

    def _load_result_layer(self, output_path):
        layer = QgsRasterLayer(output_path, "Classification mangrove")
        classes = [
            QgsPalettedRasterRenderer.Class(0, QColor(0, 0, 0, 0), "Non-mangrove"),
            QgsPalettedRasterRenderer.Class(1, QColor(34, 139, 34, 255), "Mangrove"),
        ]
        renderer = QgsPalettedRasterRenderer(layer.dataProvider(), 1, classes)
        layer.setRenderer(renderer)
        QgsProject.instance().addMapLayer(layer)
        self.iface.mapCanvas().refresh()
