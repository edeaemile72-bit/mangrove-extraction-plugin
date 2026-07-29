def classFactory(iface):
    from .plugin import MangroveExtraction
    return MangroveExtraction(iface)
