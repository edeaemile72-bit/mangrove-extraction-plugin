from qgis.PyQt.QtWidgets import QAction, QMessageBox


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
        QMessageBox.information(self.iface.mainWindow(), "Mangrove Extraction", "Plugin chargé")
