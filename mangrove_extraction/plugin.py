from qgis.PyQt.QtWidgets import QAction


class MangroveExtraction:
    def __init__(self, iface):
        self.iface = iface
        self.actions = []
        self.menu = "&Mangrove Extraction"

    def initGui(self):
        action = QAction("Mangrove Extraction", self.iface.mainWindow())
        action.triggered.connect(self.run)
        self.iface.addPluginToRasterMenu(self.menu, action)
        self.actions.append(action)

    def unload(self):
        for action in self.actions:
            self.iface.removePluginRasterMenu(self.menu, action)

    def run(self):
        # Import local (pas en tête de fichier) : ne pas payer le coût de construction du
        # dialogue (widgets QGIS) tant que le menu n'a pas été cliqué.
        from .ui.mangrove_dialog import MangroveDialog

        dialog = MangroveDialog(self.iface, self.iface.mainWindow())
        dialog.exec_()
