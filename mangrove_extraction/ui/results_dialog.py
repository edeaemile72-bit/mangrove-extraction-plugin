"""Dialogue de résultats affiché à la fin d'une classification.

Pure présentation : ce module ne calcule aucune métrique, il se contente de mettre en
forme le dict déjà produit par mangrove_extraction.ui.controller.run_classification_pipeline()
(lui-même un pont vers core.classification.supervised_classification() /
core.validation.classification_report() / confusion_matrix() / probability_metrics()).

Structure retenue (voir METHODOLOGY.md, section "Interface QGIS — enrichissement du
dialogue de résultats") : un résumé condensé toujours visible (Kappa, accuracy, ROC-AUC,
PR-AUC) plutôt qu'un empilement de tout le détail, puis deux onglets pour le détail
(métriques par classe, matrice de confusion) — évite qu'une simple boîte de confirmation
devienne surchargée, sans nécessiter un clic supplémentaire pour voir l'essentiel.
"""

from qgis.PyQt.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QLabel,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..core.validation import ValidationExportError, export_metrics_to_excel

# Ordre des classes utilisé dans core.validation (0 = non-mangrove, 1 = mangrove).
_CLASS_LABELS = ("Non-mangrove", "Mangrove")


def _read_only_table(rows, columns):
    table = QTableWidget(rows, columns)
    table.setEditTriggers(QTableWidget.NoEditTriggers)
    return table


class ClassificationResultsDialog(QDialog):
    """Affiche le résultat d'un run de classification : résumé + onglets de détail."""

    def __init__(self, result, n_estimators, layer_added=True, parent=None):
        super().__init__(parent)
        self._result = result
        self._n_estimators = n_estimators
        self.setWindowTitle("Mangrove Extraction — Résultats de la classification")
        self._build_ui(result, n_estimators, layer_added)

    def _build_ui(self, result, n_estimators, layer_added):
        layout = QVBoxLayout(self)

        report = result["classification_report"]
        summary = QLabel(
            f"<b>Kappa</b> = {result['score_mean']:.3f} (± {result['score_std']:.3f}, "
            f"{n_estimators} arbres, seuil = {result['decision_threshold']:.2f})"
            f" &nbsp;|&nbsp; <b>Accuracy</b> = {report['accuracy']:.3f}"
            f" &nbsp;|&nbsp; <b>ROC-AUC</b> = {result['roc_auc']:.3f}"
            f" &nbsp;|&nbsp; <b>PR-AUC</b> = {result['pr_auc']:.3f}"
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)

        if layer_added:
            layout.addWidget(QLabel("La couche classifiée a été ajoutée au projet."))

        tabs = QTabWidget()
        tabs.addTab(self._build_per_class_tab(report), "Métriques par classe")
        tabs.addTab(self._build_confusion_tab(result["confusion_matrix"]), "Matrice de confusion")
        layout.addWidget(tabs)

        auc_note = QLabel(
            "Le PR-AUC (aire sous la courbe précision/rappel) est la métrique à privilégier ici : "
            "la mangrove représente moins de 1 % des pixels, un régime où le ROC-AUC reste "
            "optimiste (le taux de faux positifs qu'il utilise en abscisse est dominé par "
            "l'immense population de vrais négatifs). Le ROC-AUC reste affiché comme repère plus "
            "familier/comparable à d'autres études."
        )
        auc_note.setWordWrap(True)
        layout.addWidget(auc_note)

        button_box = QDialogButtonBox(QDialogButtonBox.Close)
        export_button = button_box.addButton("Exporter en Excel...", QDialogButtonBox.ActionRole)
        export_button.clicked.connect(self._on_export_clicked)
        button_box.rejected.connect(self.reject)
        button_box.button(QDialogButtonBox.Close).clicked.connect(self.accept)
        layout.addWidget(button_box)

    def _on_export_clicked(self):
        # DontUseNativeDialog : évite la boîte de dialogue native Windows (intégration COM),
        # source documentée de plantages natifs de QGIS sur Windows lorsqu'un QFileDialog est
        # ouvert depuis certains contextes (dialogues modaux imbriqués notamment) — voir
        # METHODOLOGY.md pour le plantage précis que ce choix corrige.
        path, _filter = QFileDialog.getSaveFileName(
            self,
            "Exporter le rapport de classification",
            "rapport_classification.xlsx",
            "Classeur Excel (*.xlsx)",
            options=QFileDialog.DontUseNativeDialog,
        )
        if not path:
            return
        if not path.lower().endswith(".xlsx"):
            path += ".xlsx"

        metadata = {
            "computed_at": self._result["computed_at"],
            "n_estimators": self._n_estimators,
            "n_features": len(self._result["feature_importances"]),
            "band_names": self._result["band_names"],
        }

        try:
            export_metrics_to_excel(self._result, metadata, path)
        except ValidationExportError as exc:
            QMessageBox.critical(self, "Mangrove Extraction", str(exc))
            return

        QMessageBox.information(self, "Mangrove Extraction", f"Rapport exporté : {path}")

    def _build_per_class_tab(self, report):
        table = _read_only_table(2, 4)
        table.setHorizontalHeaderLabels(["Précision", "Rappel", "F1", "Support"])
        table.setVerticalHeaderLabels(list(_CLASS_LABELS))
        for row, class_id in enumerate((0, 1)):
            metrics = report["per_class"][class_id]
            table.setItem(row, 0, QTableWidgetItem(f"{metrics['precision']:.3f}"))
            table.setItem(row, 1, QTableWidgetItem(f"{metrics['recall']:.3f}"))
            table.setItem(row, 2, QTableWidgetItem(f"{metrics['f1']:.3f}"))
            table.setItem(row, 3, QTableWidgetItem(str(metrics["support"])))
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)

        widget = QWidget()
        widget_layout = QVBoxLayout(widget)
        widget_layout.addWidget(table)
        return widget

    def _build_confusion_tab(self, confusion):
        matrix = confusion["matrix"]
        table = _read_only_table(2, 2)
        table.setHorizontalHeaderLabels(["Prédit non-mangrove", "Prédit mangrove"])
        table.setVerticalHeaderLabels(["Réf. non-mangrove", "Réf. mangrove"])
        for i in range(2):
            for j in range(2):
                table.setItem(i, j, QTableWidgetItem(str(int(matrix[i, j]))))
        table.resizeColumnsToContents()

        legend = QLabel(
            f"TN (vrai négatif) = {int(matrix[0, 0])} · FP (faux positif) = {int(matrix[0, 1])} · "
            f"FN (faux négatif) = {int(matrix[1, 0])} · TP (vrai positif) = {int(matrix[1, 1])}"
        )
        legend.setWordWrap(True)

        widget = QWidget()
        widget_layout = QVBoxLayout(widget)
        widget_layout.addWidget(table)
        widget_layout.addWidget(legend)
        return widget
