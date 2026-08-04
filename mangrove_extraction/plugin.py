import os

from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction

# icon.svg est chargé depuis le dossier du plugin (pas un chemin en dur) pour rester valide
# quel que soit l'emplacement d'installation (dossier profil QGIS, symlink de développement...).
_ICON_PATH = os.path.join(os.path.dirname(__file__), "icon.svg")


class MangroveExtraction:
    def __init__(self, iface):
        self.iface = iface
        self.actions = []
        self.menu = "&Mangrove Extraction"
        self.toolbar = None

    def initGui(self):
        icon = QIcon(_ICON_PATH)

        action = QAction(icon, "Mangrove Extraction", self.iface.mainWindow())
        action.setToolTip("Extraction de mangroves par télédétection Sentinel-2")
        action.triggered.connect(self.run)

        # Menu Extensions (à côté des autres entrées de plugin), pas le menu Raster.
        self.iface.addPluginToMenu(self.menu, action)

        # Barre d'outils dédiée (pas la barre d'outils générique des plugins), pour que
        # l'icône reste visible même si l'utilisateur masque d'autres barres d'outils.
        self.toolbar = self.iface.addToolBar("Mangrove Extraction")
        self.toolbar.setObjectName("MangroveExtractionToolbar")
        self.toolbar.addAction(action)

        self.actions.append(action)

    def unload(self):
        for action in self.actions:
            self.iface.removePluginMenu(self.menu, action)
        if self.toolbar is not None:
            self.iface.mainWindow().removeToolBar(self.toolbar)
            self.toolbar = None

    def run(self):
        # Import local (pas en tête de fichier) : ne pas payer le coût de construction du
        # dialogue (widgets QGIS) tant que le menu n'a pas été cliqué.
        from .ui.mangrove_dialog import MangroveDialog

        dialog = MangroveDialog(self.iface, self.iface.mainWindow())
        dialog.exec_()
